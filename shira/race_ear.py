"""Bounded phrase likelihoods for an active, isolated slalom.

Only the Russian T-One alphabet. No external commands, automatic game starts
or general transcript rewriting. Output is a suggestion for one game turn.
"""

from functools import lru_cache

import numpy as np

from .race_prefix import marginal

ALPHABET = "абвгдеёжзийклмнопрстуфхцчшщъыьэюя "
BLANK = 34
# Literal phrases accepted by the fast Rust parser. Position names intent,
# not a button. Their only effect is in the simulated race.
PHRASES = (
    (
        "какой цвет",
        "какой сейчас цвет",
        "куда бежишь",
        "какого цвета ворота",
        "какие ворота",
        "куда сейчас",
        "какие сейчас ворота",
    ),
    (
        "сколько осталось",
        "сколько еще",
        "сколько еще ворот",
        "сколько ворот осталось",
        "далеко еще",
        "сколько осталось ворот",
    ),
    ("сколько прыжков", "сколько раз прыгнула"),
    ("как успехи",),
    (
        "смени цвет",
        "поменяй цвет",
        "другой цвет",
        "смени ворота",
        "другие ворота",
        "поменяй ворота",
    ),
    ("теперь бирюзовые", "дальше бирюзовые", "выбери бирюзовые"),
    ("теперь янтарные", "дальше янтарные", "выбери янтарные"),
    ("чередуй цвета", "по очереди", "чередуй ворота", "меняй цвета", "чередуй цвет"),
    ("оставь этот цвет", "оставь цвет", "один цвет"),
)
NAMES = tuple(p for group in PHRASES for p in group)
LABELS = tuple(i for i, group in enumerate(PHRASES) for _ in group)


# Competing ordinary words with overlapping consonants. Only the top
# in-game hypothesis competes with them. They cannot be returned as actions.
OTHER = tuple(
    sorted(
        {
            s.replace("цвет", word)
            for s in NAMES
            if "цвет" in s
            for word in ("свет", "ответ", "совет", "билет", "счет")
        }
        | {s.replace("цвета", "цветы") for s in NAMES if "цвета" in s}
        | {
            "куда спешишь",
            "сколько шагов",
            "сколько очков",
            "сколько очков осталось",
            "чередой цвета",
            "какой сейчас ответ",
            "чередуя цвета",
            "по очереди да",
            "какой отец",
            "другой ответ",
            "другой свет",
            "можно еще",
            "куда идешь",
            "как у всех",
            "как у всех дела",
        }
    )
)


def intent(s):
    return LABELS[NAMES.index(s)] if s in NAMES else -1


@lru_cache(maxsize=2)
def graph(names):
    """Padded CTC chains. Skip a blank only between distinct characters."""
    n = len(names)
    longest = max(map(len, names))
    target = np.full((n, longest * 2 + 1), BLANK, dtype=np.int64)
    for i, name in enumerate(names):
        target[i, 1 : 2 * len(name) : 2] = [ALPHABET.index(c) for c in name]
    hop = np.zeros_like(target, bool)
    hop[:, 2:] = (target[:, 2:] != BLANK) & (target[:, 2:] != target[:, :-2])
    ends = 2 * np.array(list(map(len, names)))
    return target, hop, np.arange(n), ends


def ctc(logp, names=NAMES):
    """Exact sum over paths that collapse to each given letter sequence."""
    target, hop, ids, ends = graph(names)
    a = np.full(target.shape, -np.inf, dtype=np.float32)
    a[:, 0] = 0.0
    for row in logp:
        b = a.copy()
        b[:, 1:] = np.logaddexp(b[:, 1:], a[:, :-1])
        np.logaddexp(b[:, 2:], a[:, :-2], out=b[:, 2:], where=hop[:, 2:])
        a = b + row[target]
    return np.logaddexp(a[ids, ends], a[ids, ends - 1])


def edits(x, y):
    last = list(range(len(y) + 1))
    for i, a in enumerate(x):
        d = [i + 1]
        for j, b in enumerate(y):
            d.append(min(last[j + 1] + 1, d[-1] + 1, last[j] + int(a != b)))
        last = d
    return last[-1]


def trim_outer_spaces(logp):
    # Collapse whitespace at either end of the greedy path by absorbing it
    # into the blank score. Keep separator evidence between words.
    seq = logp.argmax(axis=1)
    letters = np.flatnonzero(seq < 33)
    if not len(letters):
        return None
    y = logp.copy()
    for part in (y[: letters[0]], y[letters[-1] + 1 :]):
        part[:, 34] = np.logaddexp(part[:, 34], part[:, 33])
        part[:, 33] = -np.inf
    return y


def evidence(raw, logp, *, shared=True):
    """Rank by likelihood and expose evidence for calibration, never execute."""
    if not (
        4 <= len(raw) <= 32
        and raw.strip()
        and 10 <= len(logp) <= 125
        and logp.shape[1:] == (35,)
    ):
        return None
    if not np.isfinite(logp).all() or any(
        w in {"не", "нет", "стой", "стоп", "пауза", "нельзя", "отмена"}
        for w in raw.split()
    ):
        return None
    y = trim_outer_spaces(logp)
    if y is None:
        return None
    all_scores = marginal(y, NAMES + OTHER, ALPHABET) if shared else None
    if all_scores is None:
        scores, rivals = ctc(y), ctc(y, OTHER)
    else:
        scores, rivals = all_scores[: len(NAMES)], all_scores[len(NAMES) :]
    best = int(scores.argmax())
    score = float(scores[best])
    if not np.isfinite(score):
        return None
    text = NAMES[best]
    category = LABELS[best]
    runner = max(
        float(v) for v, cls in zip(scores, LABELS, strict=True) if cls != category
    )
    align = float(np.max(y, axis=1).sum())
    x = raw.replace(" ", "")
    z = text.replace(" ", "")
    error = edits(x, z)
    lead = edits(raw.split()[0], text.split()[0])
    last = edits(raw.split()[-1], text.split()[-1])
    alt = float(rivals.max())
    margin = np.clip(score - alt, -40.0, 40.0)
    return (
        category,
        text,
        np.array(
            [
                min(40.0, max(-10.0, align - score)),
                min(40.0, score - runner),
                error,
                error / max(len(x), len(z)),
                lead,
                last,
                abs(len(x) - len(z)),
                int(x[0] == z[0]),
                int(x[-1] == z[-1]),
                len(z),
                len(x),
                int(category >= 4),
                -score / len(z),
                -align / len(z),
                margin,
                int(x == z),
            ],
            dtype=np.float32,
        ),
    )


class RaceEar:
    """Small calibrated rejection head. This is not a wake word detector."""

    shape = ((16,), (16,), (12, 16), (12,), (12,), (1,), (2,))

    def __init__(self, path, *, queries=None):
        self.queries = queries
        with np.load(path, allow_pickle=False) as d:
            self.arrays = tuple(
                d[k] for k in ("center", "scale", "w", "b", "read", "bias", "threshold")
            )
        if (
            tuple(v.shape for v in self.arrays) != self.shape
            or not all(
                v.dtype == np.float32 and np.isfinite(v).all() for v in self.arrays
            )
            or np.any(self.arrays[1] <= 0)
            or np.any(self.arrays[-1] < 0)
        ):
            raise ValueError("invalid race classifier")

    def score(self, features):
        center, scale, w, b, read, bias, _ = self.arrays
        x = np.clip((features - center) / scale, -5.0, 5.0)
        return float(np.tanh(w @ x + b) @ read + bias[0])

    def suggest(self, raw, logp):
        if intent(raw) != -1:
            return None
        result = evidence(raw, logp)
        if result is None:
            return None
        idx, text, z = result
        if idx < 4 and self.queries is not None:
            value = self.queries.accept(text, z, logp)
            if value is None:
                return None
            return {"class": idx, "text": text, "score": round(value, 4)}
        # Never reinterpret a negative phrase or resolve a close decision
        # with a guessed mouse action. The client accepts only its own intents.
        if z[1] < 2 or z[3] > 0.40 or z[14] < 0.5 or z[0] > 24 or z[2] > 5:
            return None
        cutoff = self.arrays[-1][int(idx >= 4)]
        value = self.score(z)
        if not np.isfinite(value) or value < cutoff:
            return None
        return {"class": idx, "text": text, "score": round(value, 4)}
