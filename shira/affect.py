"""Local expressive response policy. Predicts delivery, never an action.

The learned heads take the existing router embedding and/or a masked text turn.
Only bounded numeric state survives the call. Tick, sounds and feedback are silent.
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
BINS = 8192
STYLES = ("neutral", "bright", "calm")
PERSONAS = ("auto", "serious", "playful")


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


class TurnModel:
    """Two quantized linear heads. The semantic encoder belongs to Router."""

    def __init__(self, models):
        with np.load(Path(models) / "affect.npz", allow_pickle=False) as data:
            self.center = data["center"]
            self.sem = data["sem"] * data["sem_scale"]
            self.lex = data["lex"] * data["lex_scale"]
            self.bias = data["bias"]
            self.mix = data["mix"]
            self.discounts = tuple(map(float, data["discounts"]))
        for array, shape in (
            (self.center, (312,)),
            (self.sem, (312, len(TURNS))),
            (self.lex, (BINS, len(TURNS))),
            (self.bias, (2, len(TURNS))),
            (self.mix, (3,)),
            (self.discounts, (2,)),
        ):
            if np.shape(array) != shape or not np.isfinite(array).all():
                raise ValueError("invalid affect model")
        if any(not 0.0 <= x <= 1.0 for x in self.discounts):
            raise ValueError("invalid sound discounts")

    def predict(self, text, vector=None):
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


def load_preferences(path):
    if path is None:
        return DEFAULTS
    try:
        with path.open("rb") as stream:
            data = json.loads(stream.read(512))
        values = data["values"]
        if (
            data["version"] == 1
            and isinstance(values, list)
            and len(values) == len(LIMITS)
            and all(
                type(x) is int and lo <= x <= hi for x, (lo, hi) in zip(values, LIMITS)
            )
        ):
            return tuple(values)
    except (OSError, ValueError, TypeError, KeyError, RecursionError):
        pass
    return DEFAULTS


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
        }

    def _turn(self, text, intent, vector):
        goal = getattr(intent, "goal", Goal.CHAT)
        if goal in (Goal.STOP, Goal.WAIT):
            return _Turn(PROFILES[4], stop=True)
        if sensitive(text):
            return _Turn(PROFILES[4])
        s = masked(text)
        if HALT.match(s):
            return _Turn(PROFILES[4], stop=True)
        if GENTLE.search(s):
            return _Turn(PROFILES[3])
        if COMPLAINT.search(s):
            return _Turn(PROFILES[4])
        if goal != Goal.CHAT:
            return _Turn(TASK)
        if self.model is None or not s:
            return _Turn(PROFILES[0])
        if vector is None:
            vector = getattr(intent, "vector", None)
        p = self.model.predict(s, vector)
        confidence = float(p.max())
        # Ambiguous turns settle towards a neutral delivery.
        blend = min(1.0, max(0.0, (confidence - 0.35) / 0.40))
        target = PROFILES[0] + blend * (p @ PROFILES - PROFILES[0])
        length = None
        if BRIEF.search(s):
            target[-1], length = -1.0, "short"
        elif DETAILED.search(s):
            target[-1], length = 1.0, "long"
        label = TURNS[int(p.argmax())]
        if (
            confidence >= 0.90
            and label in CUES
            and len(s) <= 96
            and not NO_CUE.search(s)
        ):
            cue, pattern = CUES[label]
            if pattern.search(s):
                return _Turn(target, length=length, cue=cue)
        return _Turn(target, length=length)

    def ingest(
        self,
        text="",
        intent=None,
        *,
        vector=None,
        sound=None,
        outcome=None,
        interrupted=False,
        now=None,
    ):
        """Consume one final turn/event. outcome is bool or an OUTCOMES key."""
        if not isinstance(text, str) or len(text) > 4096:
            raise ValueError("invalid turn")
        if isinstance(outcome, bool):
            outcome = "success" if outcome else "failure"
        if outcome is not None and outcome not in OUTCOMES:
            raise ValueError("unknown outcome")
        turn = (
            self._turn(text, intent, vector)
            if text.strip() or intent is not None
            else None
        )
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
                change = TURN_GAIN * (turn.target - self._state)
                if change[3] < 0.0:
                    change[3] *= 0.55
                self._state += change
            if interrupted:
                outcome = "cancelled"
            if outcome:
                gain, target = OUTCOMES[outcome]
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
