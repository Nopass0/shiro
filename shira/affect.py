"""Local expressive response policy. Predicts delivery, never an action.

The learned heads take the existing router embedding and/or a masked text turn.
Only numeric state and fixed categories survive. Tick, sounds and feedback are silent.
"""

from __future__ import annotations

import json
import math
import os
import re
import threading
import time
import zlib
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from .ambience import Ambience
from .language import QUOTES, clean
from .memory import sensitive
from .plan_tokens import Goal

TURNS = ("neutral", "warm", "play", "support", "repair", "explore")
NUANCES = ("other", "praise", "encourage", "victory", "calling", "waiting", "challenge")
BINS = 8192
STYLES = ("neutral", "bright", "calm")
PERSONAS = ("auto", "serious", "playful")
ACTIVITIES = ("task", "game", "puzzle", "chat")
# Lexical scores are flatter than joint scores, even after calibration.
LEXICAL_CONFIDENCE = 0.50


def masked(text):
    """Match router.normalized(). Do not condition delivery on a quoted slot."""
    return clean(QUOTES.sub(" объект ", text))


def lexical(text):
    """Word and subword presence. Never retain a user's tokens in a cache."""
    ids = set()
    for word in text[:512].split():
        token = "^" + word + "$"
        ids.add(zlib.crc32(token.encode()) % BINS)
        for n in (3, 4):
            for i in range(len(token) - n + 1):
                ids.add(zlib.crc32(token[i : i + n].encode()) % BINS)
    return np.fromiter(sorted(ids), dtype=np.intp)


def angular(x, center):
    centered = x - center
    return centered / np.maximum(
        np.linalg.norm(centered, axis=-1, keepdims=True), 1.0e-6
    )


class _Heads:
    """Two quantized linear heads. The semantic encoder belongs to Router."""

    def __init__(self, data, prefix, n):
        self.center = data[prefix + "center"]
        self.sem = data[prefix + "sem"] * data[prefix + "sem_scale"]
        self.lex = data[prefix + "lex"] * data[prefix + "lex_scale"]
        self.bias = data[prefix + "bias"]
        self.mix = data[prefix + "mix"]
        for array, shape in (
            (self.center, (312,)),
            (self.sem, (312, n)),
            (self.lex, (BINS, n)),
            (self.bias, (2, n)),
            (self.mix, (3,)),
        ):
            if np.shape(array) != shape or not np.isfinite(array).all():
                raise ValueError("invalid affect model")

    def predict(self, text, vector=None, *, ids=None):
        if ids is None:
            ids = lexical(text)
        logits = self.bias[1]
        if len(ids):
            logits = logits + self.lex[ids].sum(0) / math.sqrt(len(ids))
        if vector is None:
            logits = self.mix[2] * logits
        else:
            vec = np.asarray(vector, dtype=np.float32)
            if (
                vec.shape != (312,)
                or not np.isfinite(vec).all()
                or np.abs(vec).max() > 2
            ):
                raise ValueError("invalid semantic vector")
            semantic = angular(vec, self.center) @ self.sem + self.bias[0]
            logits = self.mix[0] * semantic + self.mix[1] * logits
        p = np.exp(logits - logits.max())
        return p / p.sum()


class TurnModel(_Heads):
    """Coarse and fine predictions reuse the same embedding and word bins."""

    def __init__(self, models):
        with np.load(Path(models) / "affect.npz", allow_pickle=False) as data:
            super().__init__(data, "", len(TURNS))
            self.nuance = (
                _Heads(data, "nuance_", len(NUANCES))
                if "nuance_center" in data
                else None
            )
            self.discounts = tuple(map(float, data["discounts"]))
        if len(self.discounts) != 2 or any(not 0.0 <= x <= 1.0 for x in self.discounts):
            raise ValueError("invalid sound discounts")


# State axes: valence, energy, focus, care, alertness, desired elaboration.
# The dynamic model is intentionally transparent. The classifier is learned.
REST = np.array([0.00, 0.32, 0.22, 0.00, 0.00, 0.00])
START = np.array([0.00, 0.50, 0.36, 0.00, 0.00, 0.00])
TAU = np.array([95.0, 55.0, 38.0, 48.0, 9.0, 30.0])
TURN_GAIN = np.array([0.68, 0.63, 0.84, 0.68, 0.00, 0.94])
PROFILES = np.array(
    [
        [0.02, 0.52, 0.63, 0.00, 0.00, 0.00],  # neutral
        [0.84, 0.82, 0.54, 0.00, 0.00, -0.68],  # warm
        [0.88, 0.88, 0.57, 0.00, 0.00, 0.00],  # play
        [-0.32, 0.30, 0.72, 1.00, 0.00, -0.64],  # support
        [-0.40, 0.47, 0.96, 0.80, 0.00, -0.84],  # repair
        [0.14, 0.64, 0.94, 0.00, 0.00, 0.90],  # explore
    ]
)
TASK = np.array([0.00, 0.56, 0.92, 0.00, 0.00, -0.82])
NUANCE_PROFILES = {
    "praise": np.array([0.79, 0.63, 0.50, 0.04, 0.00, -0.72]),
    "encourage": np.array([0.13, 0.46, 0.80, 0.84, 0.00, -0.60]),
    "victory": np.array([0.98, 0.98, 0.60, 0.00, 0.00, -0.75]),
    "calling": np.array([0.21, 0.64, 0.92, 0.02, 0.00, -0.84]),
    "waiting": np.array([-0.16, 0.41, 0.91, 0.71, 0.00, -0.81]),
    "challenge": np.array([0.52, 0.82, 0.96, 0.00, 0.00, -0.54]),
}
OUTCOMES = {
    "success": (0.64, [0.55, 0.67, 0.66, 0.00, 0.00, -0.84]),
    "failure": (0.78, [-0.32, 0.46, 0.94, 0.86, 0.00, -0.88]),
    "blocked": (0.78, [-0.10, 0.42, 0.92, 0.88, 0.00, -0.86]),
    "pending": (0.58, [0.00, 0.54, 0.96, 0.00, 0.00, -0.88]),
    "cancelled": (0.85, [0.00, 0.30, 0.88, 0.62, 0.00, -1.00]),
}
SOUNDS = {
    "alert": (0.90, [-0.16, 0.83, 0.98, 0.30, 1.00, -0.78]),
    "care": (0.68, [-0.12, 0.43, 0.83, 0.88, 0.08, -0.50]),
    "orient": (0.47, [0.00, 0.75, 0.89, 0.00, 0.74, -0.20]),
    "click": (0.30, [0.02, 0.60, 0.91, 0.00, 0.05, -0.12]),
    "signal": (0.48, [0.01, 0.75, 0.97, 0.00, 0.20, -0.20]),
    "soft": (0.25, [0.14, 0.32, 0.34, 0.00, 0.00, 0.00]),
    "lively": (0.23, [0.42, 0.80, 0.60, 0.00, 0.00, 0.00]),
    "other": (0.20, [0.00, 0.67, 0.82, 0.00, 0.18, 0.00]),
}

# High-consequence ambiguity: conservatively decline playful delivery, never
# infer a diagnosis. These are delivery guards, independent of action routing.
GENTLE = re.compile(
    r"\b(?:мне (?:(?:очень|так|крайне) )?(?:плохо|страшно|больно|тяжело|грустно|тревожно)"
    r"|(?<!не )(?:грущу|пугает|обидно)\b|не до (?:шуток|смеха)"
    r"|не смешно|не хочу смеяться|не смейся|умер(?:ла|ли)?\b|горе\b|соболезну|опасност"
    r"|несчастье|пожар|трагеди|утрат|потер[яе]л\w* близкого|боюсь|паник|авари"
    r"|в больниц|задыхаюсь|я в беде|взрыв|угрожа|срочн|sos\b)"
)
COMPLAINT = re.compile(
    r"\b(?:(?<!не )сломал(?:а|и|ось|ся|ись)?|не сработал(?:о|а|и)?|не (?:помогл[аио]|работает))\b"
)
# Match only unquoted direct addresses. A discussion of an insult, a command
# payload or criticism of a result should not be treated as a personal slight.
HARSH = re.compile(
    r"(?:эй )?(?:широ )?(?:"
    r"(?:какая же ты|ты(?: же| такая| просто| совсем)?|широ)"
    r" (?:тупая|глупая|дура|идиотка|бестолковая|бесполезная|бездарная)"
    r"|ты меня (?:бесишь|достала|раздражаешь)"
    r"|(?:я )?ненавижу тебя)(?: широ)?"
)
FRUSTRATION = re.compile(
    r"^(?:широ )?(?:ну )?(?:(?:опять|снова|в который раз) "
    r"(?:(?:это|все|ничего|у нас) )?(?:не (?:сработало|получилось|работает)|"
    r"(?:та же )?ошибка|сломалось)|сколько можно повторять)$"
)
URGENT = re.compile(
    r"\b(?:пожар|задыхаюсь|взрыв|угрожа|в опасности|я в беде|срочн|sos\b)"
)
PUZZLE = re.compile(r"\b(?:головоломк|пазл|мозаик|ребус)")
HALT = re.compile(
    r"^(?:широ )?(?:стоп|стой|замолчи|прекрати|остановись|подожди|хватит|stop)\b"
)
BRIEF = re.compile(
    r"\b(?:по)?короче\b|\b(?:кратко|вкратце|кратче|сжато|в двух словах|без подробностей|пократче)\b"
)
DETAILED = re.compile(
    r"\b(?:подробно|подробнее|поподробнее|развернуто|пошагово|по шагам|в деталях|с примерами)\b"
)
NO_CUE = re.compile(
    r"\b(?:не|ни|нет|но|хватит|зря|перестань|ошиб\w*|прекрати|объект|тише|потише|тихо|без|молчи|груст\w*|однако)\b"
)
CUES = {
    "warm": (
        "ack",
        re.compile(
            r"^(?:широ )?(?:(?:спасибо|благодарю)(?: (?:тебе|тебя|широ|за помощь|за работу|большое|огромное))*|(?:ура )?(?:все )?получилось|класс|молодец|ура)$"
        ),
    ),
    "play": (
        "chuckle",
        re.compile(
            r"^(?:широ )?(?:ахаха[ха]*|ха ха(?: ха)*|хаха[ха]*|хихи|пошути|(?:рассмеши|развесели) (?:нас|меня)|(?:расскажи|придумай) (?:анекдот|шутку))(?: пожалуйста)?$"
        ),
    ),
    "explore": (
        "hmm",
        re.compile(
            r"\b(?:давай подумаем|что думаешь|как ты считаешь|есть идеи|поразмышляем|порассуждаем)\b"
        ),
    ),
}

# User controls: tone (-1 calm, 0 auto, 1 warm, 2 neutral), detail, quiet,
# then three aggregate integer ratings in STYLES order.
DEFAULTS = (0, 0, 0, 0, 0, 0)
LIMITS = ((-1, 2), (-1, 1), (0, 1), (-3, 3), (-3, 3), (-3, 3))
SETTINGS = {
    "warmer": (0, 1),
    "calmer": (0, -1),
    "neutral": (0, 2),
    "shorter": (1, -1),
    "longer": (1, 1),
    "quieter": (2, 1),
}


def load_preferences(path, *, defaults=DEFAULTS, limits=LIMITS):
    if path is None:
        return defaults
    try:
        with path.open("rb") as stream:
            raw = stream.read(513)
            if len(raw) > 512:
                return defaults
            data = json.loads(raw)
        values = data["values"]
        if (
            type(data["version"]) is int
            and data["version"] == 1
            and isinstance(values, list)
            and len(values) == len(limits)
            and all(
                type(x) is int and lo <= x <= hi for x, (lo, hi) in zip(values, limits)
            )
        ):
            return tuple(values)
    except (OSError, ValueError, TypeError, KeyError, RecursionError):
        pass
    return defaults


def save_preferences(path, values):
    if path is None:
        return
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    # Atomic replacement also works on Windows after closing the temporary file.
    tmp = None
    try:
        with NamedTemporaryFile(
            mode="w", encoding="utf8", dir=path.parent, delete=False
        ) as f:
            tmp = Path(f.name)
            json.dump({"version": 1, "values": values}, f)
        os.replace(tmp, path)
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)


@dataclass(frozen=True)
class _Turn:
    target: np.ndarray
    stop: bool = False
    length: str | None = None
    cue: str = "none"
    kind: str = "neutral"


# Relative timbre and emphasis, a display label and a closed vocabulary of
# stylistic instructions for free chat. Never form instructions from user data.
DELIVERY = {
    "neutral": (0.00, 0.22, "ровно", "Ответь естественно, без лишних вступлений."),
    "warm": (0.54, 0.61, "тепло", "Говори тепло и по-дружески."),
    "play": (0.69, 0.86, "с улыбкой", "Ответь с лёгким юмором, без насмешки."),
    "support": (-0.50, 0.55, "бережно", "Выразись бережно, без шуток и оценок."),
    "repair": (-0.55, 0.52, "внимательно", "Ответь прямо, без шуток и оправданий."),
    "hurt": (
        -0.72,
        0.48,
        "с лёгкой обидой",
        "Ответь сдержанно, без упрёков, обидных слов и давления.",
    ),
    "frustrated": (
        -0.43,
        0.77,
        "с досадой",
        "Передай лёгкую досаду из-за трудности, без обвинений и сарказма.",
    ),
    "explore": (0.14, 0.51, "с интересом", "Рассуждай живо и последовательно."),
    "praise": (
        0.38,
        0.78,
        "смущённо",
        "Ответь тепло, чуть смущённо и без самовосхваления.",
    ),
    "encourage": (-0.18, 0.68, "ободряюще", "Подбодри мягко, без пафоса и обещаний."),
    "victory": (0.96, 0.98, "ликуя", "Передай радость от успеха коротко и искренне."),
    "calling": (0.14, 0.42, "внимательно", "Ответь коротко и приветливо."),
    "again": (
        0.19,
        0.65,
        "с готовностью",
        "Ответь сразу по сути, без нового приветствия.",
    ),
    "waiting": (-0.38, 0.54, "терпеливо", "Скажи главное сразу, спокойно и кратко."),
    "challenge": (0.57, 0.73, "с азартом", "Говори с лёгким азартом, без хвастовства."),
    "task": (-0.02, 0.31, "собранно", "Говори кратко и точно."),
    "game": (0.39, 0.64, "с азартом", "Говори живо и кратко."),
    "puzzle": (0.22, 0.56, "с любопытством", "Говори с интересом, без спешки."),
    "pending": (-0.11, 0.39, "сосредоточенно", "Выразись ясно и сдержанно."),
    "success": (0.47, 0.60, "довольно", "Ответь лаконично и тепло."),
    "relief": (0.56, 0.75, "с облегчением", "Передай облегчение без преувеличений."),
    "failure": (-0.66, 0.65, "осторожно", "Говори сдержанно и точно, без шуток."),
    "blocked": (-0.46, 0.47, "осмотрительно", "Выразись спокойно, без давления."),
    "cancelled": (-0.68, 0.26, "сдержанно", "Отвечай предельно кратко и спокойно."),
    "alert": (-0.80, 0.68, "настороженно", "Говори спокойно и чётко, без шуток."),
    "click": (0.03, 0.33, "прислушиваясь", "Говори ненавязчиво."),
    "signal": (0.10, 0.51, "насторожившись", "Ответь ясно и кратко."),
}
PLAYFUL = {
    "praise": "Ответь с застенчивой улыбкой и лёгкой самоиронией.",
    "victory": "Передай восторг живо, с озорной ноткой.",
    "play": "Говори задорно и чуть кокетливо, без колкостей.",
    "challenge": "Говори с озорным азартом, будто принимаешь дружеский вызов.",
    "calling": "Откликнись коротко и с озорной улыбкой.",
    "again": "Откликнись живо и коротко, без упрёков.",
    "neutral": "Говори игриво, с улыбкой и лёгкой самоиронией.",
}


def bounded(x, low=0.0, high=1.0):
    return min(high, max(low, float(x)))


class _Expression:
    """Short-lived context. No strings except fixed categories, no action API."""

    def __init__(self):
        self.kind = "neutral"
        self.activity = "chat"
        self.started = self.pending = None
        self.call = self.error = self.failure = -math.inf
        self.signal = None

    def observe(self, t, turn, activity, outcome, event, elapsed_ms):
        if event and event.kind in ("click", "signal") and event.novelty >= 0.22:
            self.signal = (event.kind, t, event.novelty)
        if turn is None and outcome is None and activity is None:
            return
        if self.pending is not None and t - self.pending >= 120 and activity is None:
            self.activity = "chat"
            self.pending = None
        self.signal = None
        if turn is not None:
            self.activity = activity or "chat"
            self.kind = turn.kind
            if self.kind == "calling":
                self.kind = "again" if t - self.call <= 12.0 else "calling"
                self.call = t
            elif self.kind == "task":
                self.kind = self.activity if self.activity != "chat" else "task"
            if not outcome or outcome == "pending":
                self.pending = None
        elif activity is not None:
            self.activity = activity
            if not outcome:
                self.kind = activity if activity != "chat" else "neutral"
        self.started = t
        elapsed = (elapsed_ms or 0.0) / 1000
        if self.activity != "chat" and not outcome:
            self.pending = (
                t - elapsed if self.pending is None else min(self.pending, t - elapsed)
            )
        if outcome == "pending":
            if self.pending is None:
                self.pending = t
            self.pending = min(self.pending, t - elapsed)
            self.kind = (
                self.activity if self.activity in ("game", "puzzle") else "pending"
            )
        elif outcome:
            if self.pending is not None:
                elapsed = max(elapsed, t - self.pending)
            self.pending = None
            self.kind = outcome
            if outcome == "failure" and t - self.failure <= 45:
                self.kind = "frustrated"
            self.failure = t if outcome == "failure" else -math.inf
            if outcome in ("failure", "blocked"):
                self.error = t
            elif outcome == "success":
                if turn and turn.target[3] >= 0.5:
                    self.kind = turn.kind
                elif self.activity in ("game", "puzzle"):
                    self.kind = "victory"
                elif elapsed >= 5.0 or t - self.error < 15:
                    self.kind = "relief"
            # A subsequent action must establish its own context.
            self.activity = "chat"

    def render(self, t, state, persona, style, interrupted, warning, quiet):
        val, energy, focus, care, alert, _ = state
        age = 0.0 if self.started is None else t - self.started
        weight = math.exp(-age / 14.0)
        kind = self.kind if age <= 35 else "neutral"
        if self.pending is not None:
            waited = t - self.pending
            if 3 <= waited < 120 and kind not in ("support", "repair", "encourage"):
                kind = "waiting"
                weight = bounded((waited - 3) / 5)
        if (
            self.signal
            and t - self.signal[1] < 1.6
            and kind in ("neutral", "pending", "task", "game", "puzzle")
        ):
            kind, when, novelty = self.signal
            weight = novelty * math.exp(-(t - when) / 1.5)
        guarded = interrupted or warning or care >= 0.27 or kind == "waiting"
        if interrupted:
            kind, weight = "cancelled", 1.0
        elif warning:
            kind, weight = "alert", 1.0
        elif guarded and kind not in (
            "failure",
            "blocked",
            "support",
            "repair",
            "hurt",
            "frustrated",
            "relief",
            "waiting",
            "encourage",
        ):
            kind = "support"
        target, emphasis, intent, instruction = DELIVERY[kind]
        tone = 0.52 * val + 0.37 * (energy - 0.5) - 0.32 * care - 0.31 * alert
        tone += {"neutral": 0.0, "bright": 0.20, "calm": -0.18}[style]
        strength = 0.17 + 0.35 * abs(val) + 0.25 * abs(energy - 0.5) + 0.24 * care
        tone += 0.67 * weight * (target - tone)
        strength += 0.83 * weight * (emphasis - strength)
        delivery = "calm" if guarded else style
        if guarded or style == "calm":
            tone = min(-0.14, tone)
            if not guarded:
                instruction = "Говори спокойно и мягко."
        elif persona == "serious":
            tone = bounded(0.4 * tone, -0.24, 0.14)
            strength *= 0.53
            instruction = "Ответь по существу, без шуток и восклицаний."
            intent = "сдержанно"
        elif persona == "playful":
            delivery = "playful"
            tone = max(0.38, tone + 0.28)
            strength = 0.47 + 0.55 * strength
            instruction = PLAYFUL.get(kind, PLAYFUL["neutral"])
            if kind in ("neutral", "warm"):
                intent = "озорно"
        elif style == "neutral":
            tone = bounded(tone, -0.34, 0.34)
        if quiet:
            strength *= 0.60
        tone = bounded(tone, -1.0, 1.0)
        caution = math.exp(-(t - self.error) / 15) if math.isfinite(self.error) else 0.0
        gesture = (
            104
            - 24 * tone
            - 21 * (energy - 0.5)
            + 16 * focus
            + 22 * care
            + 26 * caution
        )
        check = 31 - 13 * tone + 7 * focus + 15 * (care + alert) + 32 * caution
        return {
            "tone": round(tone, 4),
            "strength": round(bounded(strength), 4),
            "gesture_ms": round(bounded(gesture, 76, 180)),
            "check_ms": round(bounded(check, 16, 90)),
            "instruction": instruction,
            "delivery": delivery,
            "intent": intent,
        }


class Affect:
    """One instance per conversation owner, with an optional settings file."""

    def __init__(self, models: Path, *, path: Path | None = None, clock=time.monotonic):
        self.model = (
            TurnModel(models) if (Path(models) / "affect.npz").is_file() else None
        )
        self.path = Path(path) if path is not None else None
        self._clock = clock
        self._lock = threading.Lock()
        self._prefs = load_preferences(self.path)
        self.reset()

    def reset(self):
        """Forget the session, preserving explicit preferences."""
        with self._lock:
            self._history = []
            self._last = None
            self._last_style = None
            self._persona = "auto"
            self._hush_until = self._caution_until = self._cue_until = -math.inf
            self._state = START.copy()
            self._expression = _Expression()
            self._novelty = 0.0
            self._scene = Ambience(self.model.discounts) if self.model else Ambience()
            return self._view(-math.inf)

    def _advance(self, now):
        t = float(self._clock() if now is None else now)
        if not math.isfinite(t):
            raise ValueError("invalid time")
        if self._last is not None:
            t = max(self._last, t)
            dt = t - self._last
            if dt:
                self._state = REST + (self._state - REST) * np.exp(-dt / TAU)
                self._novelty *= math.exp(-dt / 2.0)
        self._last = t
        return t

    def tick(self, now=None):
        """Return a silent view. Time integration does not depend on tick cadence."""
        with self._lock:
            return self._view(self._advance(now))

    snapshot = tick

    def feedback(self, value, *, now=None):
        """Update explicit preferences. Undo restores an exact in-session copy."""
        with self._lock:
            t = self._advance(now)
            if value in PERSONAS:
                self._persona = value
                return self._view(t)
            prefs = list(self._prefs)
            if value in SETTINGS:
                i, prefs_value = SETTINGS[value]
                prefs[i] = prefs_value
            elif value in ("like", "dislike"):
                if self._last_style is None:
                    return self._view(t)
                i = 3 + STYLES.index(self._last_style)
                prefs[i] = min(3, max(-3, prefs[i] + (1 if value == "like" else -1)))
            elif value == "undo":
                if not self._history:
                    return self._view(t)
                prefs = self._history[-1]
            elif value == "reset":
                prefs = DEFAULTS
            else:
                raise ValueError("unknown delivery preference")
            new = tuple(prefs)
            if new != self._prefs or value == "reset":
                save_preferences(self.path, new)
                if value == "undo":
                    self._history.pop()
                elif value == "reset":
                    self._history.clear()
                else:
                    self._history = self._history[-15:] + [self._prefs]
                self._prefs = new
            return self._view(t)

    def _view(self, t):
        val, energy, focus, care, alert, detail = self._state
        tone, verbosity, quiet, *ratings = self._prefs
        interrupted = t < self._hush_until
        warning = t < self._caution_until or alert >= 0.20
        guarded = interrupted or warning or care >= 0.27
        if guarded:
            style = "calm"
        elif self._persona == "serious":
            style = "neutral"
        elif self._persona == "playful":
            style = "bright"
        elif tone:
            style = {-1: "calm", 1: "bright", 2: "neutral"}[tone]
        else:
            scores = [
                0.0,
                1.45 * val + 0.75 * (energy - 0.50) - 0.45,
                1.4 * care + alert + 0.36 - energy,
            ]
            style = STYLES[max(range(3), key=lambda i: scores[i] + 0.58 * ratings[i])]
        if warning:
            mood = "настороженно"
        elif interrupted or care >= 0.27:
            mood = "бережно"
        elif val >= 0.28 and energy >= 0.49:
            mood = "радостно"
        elif focus >= 0.68:
            mood = "сосредоточенно"
        elif energy <= 0.38:
            mood = "спокойно"
        else:
            mood = "ровно"
        if interrupted or warning:
            length = "short"
        elif verbosity:
            length = "long" if verbosity > 0 else "short"
        elif self._persona == "serious" and detail < 0.52:
            length = "short"
        else:
            length = (
                "long" if detail >= 0.52 else ("short" if detail <= -0.48 else "normal")
            )
        rate = 1.0 + 0.15 * (energy - 0.50) - 0.04 * care - 0.06 * alert - 0.025 * quiet
        if guarded:
            rate = min(0.99, rate)
        else:
            rate += {"auto": 0.0, "serious": -0.015, "playful": 0.025}[self._persona]
        return {
            "style": style,
            "mood": mood,
            "persona": self._persona,
            "valence": round(float(val), 4),
            "energy": round(float(energy), 4),
            "focus": round(float(focus), 4),
            "novelty": round(float(self._novelty), 4),
            "rate": round(float(min(1.05, max(0.95, rate))), 4),
            "length": length,
            "cue": "none",
            "can_undo": bool(self._history),
            "expression": self._expression.render(
                t, self._state, self._persona, style, interrupted, warning, quiet
            ),
        }

    def _turn(self, text, intent, vector, activity):
        goal = getattr(intent, "goal", Goal.CHAT)
        if goal in (Goal.STOP, Goal.WAIT):
            return _Turn(PROFILES[4], stop=True, kind="cancelled")
        if sensitive(text):
            return _Turn(PROFILES[4], kind="repair")
        s = masked(text)
        if HALT.match(s):
            return _Turn(PROFILES[4], stop=True, kind="cancelled")
        if URGENT.search(s):
            return _Turn(PROFILES[3], kind="alert")
        if GENTLE.search(s):
            return _Turn(PROFILES[3], kind="support")
        if goal == Goal.CHAT and activity == "chat":
            if HARSH.fullmatch(s):
                return _Turn(PROFILES[4], kind="hurt")
            if FRUSTRATION.fullmatch(s):
                return _Turn(PROFILES[4], kind="frustrated")
        if COMPLAINT.search(s):
            return _Turn(PROFILES[4], kind="repair")
        if goal != Goal.CHAT or activity != "chat":
            return _Turn(TASK, kind="task")
        if self.model is None or not s:
            return _Turn(PROFILES[0])
        if vector is None:
            vector = getattr(intent, "vector", None)
        ids = lexical(s)
        p = self.model.predict(s, vector, ids=ids)
        confidence = float(p.max())
        # Ambiguous turns settle towards a neutral delivery.
        blend = min(1.0, max(0.0, (confidence - 0.35) / 0.40))
        target = PROFILES[0] + blend * (p @ PROFILES - PROFILES[0])
        label = TURNS[int(p.argmax())]
        kind = label if confidence >= 0.68 else "neutral"
        if self.model.nuance and "объект" not in s:
            fine = self.model.nuance.predict(s, vector, ids=ids)
            name = NUANCES[int(fine.argmax())]
            score = float(fine.max())
            positive = name in ("victory", "praise", "challenge")
            restrained = name == "encourage" and label == "support"
            threshold = LEXICAL_CONFIDENCE if vector is None else 0.68
            if (
                name != "other"
                and score >= (0.48 if restrained else threshold)
                and not (positive and (p[3] + p[4] >= 0.35 or NO_CUE.search(s)))
                and not (name == "calling" and p[3] + p[4] >= 0.40)
            ):
                kind = name
                target += (0.83 * score) * (NUANCE_PROFILES[kind] - target)
        length = None
        if BRIEF.search(s):
            target[-1], length = -1.0, "short"
        elif DETAILED.search(s):
            target[-1], length = 1.0, "long"
        if (
            confidence >= 0.90
            and label in CUES
            and kind not in ("encourage", "calling", "waiting", "challenge")
            and len(s) <= 96
            and not NO_CUE.search(s)
        ):
            cue, pattern = CUES[label]
            if pattern.search(s):
                return _Turn(target, length=length, cue=cue, kind=kind)
        return _Turn(target, length=length, kind=kind)

    def ingest(
        self,
        text="",
        intent=None,
        *,
        vector=None,
        sound=None,
        outcome=None,
        interrupted=False,
        activity=None,
        elapsed_ms=None,
        now=None,
    ):
        """Consume a completed turn or an event, never a partial transcript.

        activity labels context only. elapsed_ms is optional wall time for an
        ongoing or finished action. Neither field grants authority to act.
        """
        if not isinstance(text, str) or len(text) > 4096:
            raise ValueError("invalid turn")
        if isinstance(outcome, bool):
            outcome = "success" if outcome else "failure"
        if outcome is not None and outcome not in OUTCOMES:
            raise ValueError("unknown outcome")
        if activity is not None and (
            not isinstance(activity, str) or activity not in ACTIVITIES
        ):
            raise ValueError("unknown activity")
        if elapsed_ms is not None:
            if (
                isinstance(elapsed_ms, bool)
                or not isinstance(elapsed_ms, (float, int, np.floating, np.integer))
                or not 0 <= elapsed_ms <= 1.0e12
            ):
                raise ValueError("invalid elapsed time")
            elapsed_ms = float(elapsed_ms)
        turn = None
        if text.strip() or intent is not None:
            infer_activity = activity is None
            if infer_activity:
                goal = getattr(intent, "goal", Goal.CHAT)
                if goal in (Goal.CHESS, Goal.PLAY):
                    activity = "game"
                elif goal != Goal.CHAT:
                    activity = "task"
                else:
                    activity = "chat"
            turn = self._turn(text, intent, vector, activity)
            if infer_activity and turn.kind == "challenge":
                activity = "puzzle" if PUZZLE.search(masked(text)) else "game"
        with self._lock:
            t = self._advance(now)
            event = self._scene.observe(sound, t) if sound is not None else None
            if event:
                self._novelty = event.novelty
                if event.kind == "alert":
                    self._caution_until = t + 10.0
                gain, target = SOUNDS[event.kind]
                change = gain * event.strength * (target - self._state)
                # Background audio cannot prematurely dismiss a serious turn.
                change[3:5] = np.maximum(0.0, change[3:5])
                self._state += change
            if turn is not None:
                interrupted = interrupted or turn.stop
                if turn.kind == "alert":
                    self._caution_until = t + 10.0
                change = TURN_GAIN * (turn.target - self._state)
                if change[3] < 0.0:
                    change[3] *= 0.55
                self._state += change
            if interrupted:
                outcome = "cancelled"
            self._expression.observe(t, turn, activity, outcome, event, elapsed_ms)
            if outcome:
                gain, target = OUTCOMES[outcome]
                if outcome == "success" and self._expression.kind == "victory":
                    gain, target = 0.82, NUANCE_PROFILES["victory"]
                change = gain * (target - self._state)
                if turn and turn.target[3] >= 0.5:
                    change[3] = max(0.0, change[3])
                change[4] = 0.0
                self._state += change
                if outcome == "cancelled":
                    self._hush_until = t + 10.0
            if (event or turn or outcome) and (
                t < self._caution_until
                or self._state[3] >= 0.27
                or self._state[4] >= 0.20
            ):
                self._cue_until = max(self._cue_until, t + 30.0)
            result = self._view(t)
            if (turn is not None or outcome) and outcome != "cancelled":
                self._last_style = result["style"]
            if turn and not outcome:
                if (
                    turn.length
                    and t >= max(self._hush_until, self._caution_until)
                    and self._state[4] < 0.20
                ):
                    result["length"] = turn.length
                if (
                    turn.cue != "none"
                    and sound is None
                    and t >= self._cue_until
                    and self._persona != "serious"
                    and not self._prefs[2]
                    and result["style"] != "calm"
                    and self._state[3] < 0.12
                    and self._state[4] < 0.10
                    and (turn.cue == "hmm" or result["style"] == "bright")
                ):
                    result["cue"] = turn.cue
                    self._cue_until = t + 75.0
            return result
