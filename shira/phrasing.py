"""In-process, bounded message composition. No filesystem, calendar or send API."""

from __future__ import annotations

from dataclasses import dataclass
import re

import numpy as np


# A frame has no strings from the correspondence, only enumerated choices.
EVENTS = ("meeting", "call", "lesson", "interview", "demo", "session")
PAPERS = (
    "report",
    "file",
    "document",
    "budget",
    "slides",
    "contract",
    "invoice",
    "photo",
)
SUBJECTS = ("none",) + EVENTS + PAPERS
NOUNS = {  # nominative, genitive, dative, accusative, prepositional, agreement
    "meeting": "встреча встречи встрече встречу встрече f",
    "call": "звонок звонка звонку звонок звонке m",
    "lesson": "занятие занятия занятию занятие занятии n",
    "interview": "собеседование собеседования собеседованию собеседование собеседовании n",
    "demo": "показ показа показу показ показе m",
    "session": "консультация консультации консультации консультацию консультации f",
    "report": "отчёт отчёта отчёту отчёт отчёте m",
    "file": "файл файла файлу файл файле m",
    "document": "документ документа документу документ документе m",
    "budget": "смета сметы смете смету смете f",
    "slides": "презентация презентации презентации презентацию презентации f",
    "contract": "договор договора договору договор договоре m",
    "invoice": "счёт счёта счёту счёт счёте m",
    "photo": "фотография фотографии фотографии фотографию фотографии f",
}
ACTS = (
    "other",
    "late",
    "propose",
    "postpone",
    "moved",
    "confirm",
    "decline",
    "cancel",
    "request",
    "ready",
    "received",
    "remind",
    "away",
    "callback",
    "thank",
    "acknowledge",
)
DAYS = (
    "",
    "сегодня",
    "завтра",
    "послезавтра",
    "понедельник",
    "вторник",
    "среду",
    "четверг",
    "пятницу",
    "субботу",
    "воскресенье",
)
STYLE = ("formal", "brief", "hello", "sorry", "thanks", "check")
PAD = "_"
MASK = "*"
LENGTH = 37
WIDTH = 64
CASES = ("$nom", "$acc", "$prep")
AGREEMENT = {
    "$moved": ("перенесён", "перенесена", "перенесено"),
    "$ready": ("готов", "готова", "готово"),
    "$received": ("получен", "получена", "получено"),
}
VARIABLES = ("$delay", "$day", "$time", *CASES, *AGREEMENT)
# Form and presentation do not affect semantic identity.
SIZES = (len(ACTS), len(SUBJECTS), 3, 2, 2, 4, 4) + (2,) * len(STYLE)
FIELDS = sum(SIZES)
WEIGHTS = "phrasing.npz"


@dataclass(frozen=True)
class Message:
    act: int
    topic: int
    day: int = 0
    clock: int = -1
    delay: int = 0
    formal: bool = True
    brief: bool = False
    hello: bool = True
    sorry: bool = False
    thanks: bool = False
    check: bool = False

    def codes(self):
        return (
            self.act,
            self.topic,
            int(bool(self.day)) + int(self.day >= 4),
            int(self.clock >= 0),
            int(bool(self.delay)),
            "xmfn".index(NOUNS.get(SUBJECTS[self.topic], "x")[-1]),
            min(self.topic, 3),
            *(int(getattr(self, name)) for name in STYLE),
        )

    def valid(self):
        if not (
            1 <= self.act < len(ACTS)
            and 0 <= self.topic < len(SUBJECTS)
            and 0 <= self.day < len(DAYS)
            and -1 <= self.clock < 1440
            and 0 <= self.delay <= 180
        ):
            return False
        a, s = ACTS[self.act], SUBJECTS[self.topic]
        if a in ("request", "ready", "received", "thank"):
            return s in PAPERS and not self.day and self.clock < 0 and not self.delay
        if a in (
            "propose",
            "postpone",
            "moved",
            "confirm",
            "decline",
            "cancel",
            "remind",
        ):
            return s in EVENTS and not self.delay
        if s != "none":
            return False
        if a == "late":
            return not self.day and self.clock < 0
        if a in ("callback", "away"):
            return not (self.delay and (self.day or self.clock >= 0))
        return not self.day and not self.delay and self.clock < 0

    def slots(self):
        out = {}
        if self.day:
            out["$day"] = DAYS[self.day]
        if self.delay:
            n = self.delay
            form = (
                "минут"
                if n % 100 in (11, 12, 13, 14)
                else {1: "минуту", 2: "минуты", 3: "минуты", 4: "минуты"}.get(
                    n % 10, "минут"
                )
            )
            out["$delay"] = f"{n} {form}"
        if self.clock >= 0:
            out["$time"] = f"{self.clock // 60:02d}:{self.clock % 60:02d}"
        return out

    def vector(self, share=False):
        bits = list(self.codes())
        if share:
            # Copy heads carry the exact name and articles. Expose only
            # distinctions which change the surrounding syntax.
            bits[1] = bits[5] = 0
            if ACTS[self.act] not in ("propose", "decline"):
                bits[6] = 0
        return tuple(np.cumsum((0,) + SIZES[:-1]) + np.asarray(bits))


def surface(plan, words):
    """Render model words, substituting only whole typed items, exactly once."""
    values = plan.slots()
    tokens = [w for w in words if w != PAD]
    if not tokens or tokens[-1] not in ".!?" or len(tokens) > LENGTH:
        return None
    topic = SUBJECTS[plan.topic]
    cases = [w for w in tokens if w in CASES]
    if cases:
        if len(cases) != 1 or topic not in NOUNS:
            return None
        nom, _, _, acc, prep, _ = NOUNS[topic].split()
        values[cases[0]] = {CASES[0]: nom, CASES[1]: acc, CASES[2]: prep}[cases[0]]
    agree = [w for w in tokens if w in AGREEMENT]
    if agree:
        if len(agree) != 1 or not cases or agree[0] != "$" + ACTS[plan.act]:
            return None
        gender = "mfn".index(NOUNS[topic][-1])
        values[agree[0]] = AGREEMENT[agree[0]][gender]
    if sorted(w for w in tokens if w.startswith("$")) != sorted(values):
        return None
    cap = True
    text = ""
    for w in tokens:
        if w in (".", "!", "?", ","):
            if cap or text.endswith(","):
                return None
            text += w
            cap = w != ","
        else:
            if w == "$day" and plan.day == 5 and text.endswith(" в"):
                text += "о"
            word = values.get(w, w)
            if w not in VARIABLES and not re.fullmatch(r"[а-яё]+(?:-[а-яё]+)?", word):
                return None
            text += (" " if text else "") + (
                word[:1].upper() + word[1:] if cap else word
            )
            cap = False
    return text


def checked(weights, name, shape):
    v = weights[name]
    if v.dtype != np.float32 or v.shape != shape or not np.isfinite(v).all():
        raise ValueError("invalid composition layer")
    return np.ascontiguousarray(v)


class Writer:
    """Shared weights predict the masked positions together, without an LM cache."""

    def __init__(self, w):
        words = tuple(w["vocab"].tolist())
        size = len(words)
        if not (
            20 < size <= 256
            and len(set(words)) == size
            and words[:2] == (PAD, MASK)
            and all(
                isinstance(x, str)
                and (x in VARIABLES or re.fullmatch(r"[а-яё-]{1,30}|[.!,?]", x))
                for x in words[2:]
            )
        ):
            raise ValueError("unsupported output words")
        self.shared = "$moved" in words
        self.words = words
        for name, shape in dict(
            base=(FIELDS, WIDTH),
            gain=(LENGTH, WIDTH),
            bias=(LENGTH, WIDTH),
            context=(size, 16),
            wnd=(48, WIDTH),
            ff=(WIDTH, WIDTH),
            ffb=(WIDTH,),
            head=(WIDTH, size),
            headb=(size,),
        ).items():
            setattr(self, name, checked(w, name, shape))
        self.initial = self.around(np.ones(LENGTH, dtype=np.intp))

    def around(self, idx):
        v = self.context[idx]
        ctx = np.empty((LENGTH, 48), dtype=np.float32)
        ctx[:, :16] = 0
        ctx[1:, :16] = v[:-1]
        ctx[:, 16:32] = v
        ctx[:-1, 32:] = v[1:]
        ctx[-1, 32:] = 0
        return ctx @ self.wnd

    def decode(self, plan, steps=1):
        if not plan.valid() or steps not in (1, 2, 3):
            raise ValueError("unsupported message")
        h = self.gain * self.base[list(plan.vector(self.shared))].sum(0) + self.bias
        latent = self.initial
        for k in range(1, steps + 1):
            z = h + latent
            y = (
                np.maximum(0, z + np.maximum(z, 0) @ self.ff + self.ffb) @ self.head
                + self.headb
            )
            result = y.argmax(1)
            y -= y.max(1, keepdims=True)
            conf = 1 / np.exp(y).sum(1)
            if k != steps:
                count = (LENGTH + 1) * k // 3
                threshold = np.partition(conf, -count)[-count]
                latent = self.around(np.where(conf >= threshold, result, 1))
        return tuple(self.words[i] for i in result), float(conf.min())
