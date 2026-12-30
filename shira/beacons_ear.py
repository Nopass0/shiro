"""One CTC decision for the visible moving-beacons exercise.

The epoch is set by Rust before a new utterance. Output numbers are scoped
to that exercise and are never a replacement for the transcript. No wake,
launch, pause release or desktop command is encoded here.
"""

import numpy as np

from .race_ear import ALPHABET, edits, trim_outer_spaces
from .race_gate import uncertain_prefix
from .race_prefix import marginal

# Separate epoch and class namespaces from those of the slalom.
MODE = 1 << 52
BASE = 100
TARGETS = (
    "бирюзовое кольцо",
    "бирюзовый плюс",
    "желтое кольцо",
    "желтый плюс",
    "алое кольцо",
    "алый плюс",
    "красное кольцо",
    "красный плюс",
)
VERBS = ("выбери", "теперь", "дальше")
QUESTIONS = (
    ("какая цель", "что ты ищешь", "куда бежишь", "какой сейчас цвет"),
    ("сколько осталось", "сколько уже собрала", "как успехи", "сколько собрала"),
    ("сколько прыжков", "сколько раз прыгнула"),
)
LABELS = {
    f"{verb} {name}": BASE + (i if i < 6 else i - 2)
    for verb in VERBS
    for i, name in enumerate(TARGETS)
}
LABELS.update({q: BASE + 8 + k for k, group in enumerate(QUESTIONS) for q in group})


def _bank():
    # Match complete alternatives. An object by itself is not an instruction.
    foils = list(TARGETS)
    for name in TARGETS:
        color, shape = name.split()
        for intro in ("это", "не выбирай", "мне нравится", "не надо"):
            foils.append(f"{intro} {name}")
        for verb in VERBS:
            foils.extend((f"{verb} не {name}", f"{verb} {color}"))
            near = (
                ("груз", "круг", "плед", "цвет", "минус", "блюз", "флюс")
                if shape == "плюс"
                else ("лицо", "пальто", "солнце", "яйцо")
            )
            foils.extend(f"{verb} {color} {word}" for word in near)
    return (*LABELS, *foils)


# A fallback can only stop this simulation. It must not generate a global
# stop or activate any other mode. Direct STOP remains upstream of us.
_SHORT = (
    "пауза",
    "стой",
    "стоп",
    "поза",
    "стойка",
    "паста",
    "пазл",
    "паутина",
    "стою",
    "позже",
    "стоя",
    "стул",
)


_BANK = _bank()
_CLASSES = np.array([LABELS.get(n, -1) for n in _BANK], dtype=np.int32)
_FORBIDDEN = frozenset(
    [
        "не",
        "ни",
        "нет",
        "без",
        "стоп",
        "стой",
        "хватит",
        "отмена",
        "отмени",
        "нельзя",
        "пауза",
        "никогда",
    ]
)


def vote(raw, blocks):
    """Score one complete, non-conflicting 300 ms-block tape or abstain."""
    if (
        not raw
        or not raw.strip()
        or not 3 <= len(raw) <= 36
        or any(w in _FORBIDDEN for w in raw.split())
        or not blocks
        or len(blocks) > 12
        or any(part.shape != (10, 35) for part in blocks)
    ):
        return None
    logp = np.concatenate(blocks)
    if not np.isfinite(logp).all():
        return None
    y = trim_outer_spaces(logp)
    if y is None:
        return None
    if len(raw) < 7:
        short = marginal(y, _SHORT, ALPHABET)
        if short is not None:
            pos = int(short.argmax())
            if (
                pos < 3
                and short[pos] - np.max(short[3:]) >= 1.25
                and np.max(y, axis=1).sum() - short[pos] <= 6
                and edits(_SHORT[pos], raw) <= 1
            ):
                return 111
        return None
    scores = marginal(y, _BANK, ALPHABET)
    if scores is None:
        return None
    best = int(scores[: len(LABELS)].argmax())
    label = int(_CLASSES[best])
    name = _BANK[best]
    score = float(scores[best])
    if not np.isfinite(score) or score < 3.0 + scores[_CLASSES != label].max():
        return None
    # A winning *relative* likelihood among arbitrary alternatives alone
    # cannot license a goal. Require an absolute fit to the unconstrained
    # path, recognizable letters and no stronger negated/inflected prefix.
    # «Выберем» can collapse to «выбери м…» across the word boundary.
    # Permit acoustic spelling repairs only behind the less ambiguous cues.
    if name.startswith("выбери ") and raw != name:
        return None
    letters = name.replace(" ", "")
    if (
        np.max(y, axis=1).sum() - score > min(22.0, 1.25 * len(letters))
        or edits(raw.replace(" ", ""), letters) > 0.35 * len(letters)
        or (label < BASE + 8 and uncertain_prefix(raw, name, logp))
    ):
        return None
    return label
