"""Quiet-frame selection on the *source* clock of the cl15 denoiser.

Spaces in the training alignment can carry adjacent frication, aspiration and
even vowels. A long predicted space alone is insufficient evidence for a cut.
A matched punctuation head must agree with the acoustic prior. Keep a guard
on both sides of a quiet run, and never remove any part of a letter.
"""

from __future__ import annotations

import numpy as np

from .mel_boundaries import _CLAUSE, _JOIN, gaps

_CONNECTIVE = _CLAUSE | {"и", "или", "да", "а", "ни"}
_PREPOSITION = frozenset(
    [
        "у",
        "в",
        "во",
        "к",
        "на",
        "под",
        "за",
        "по",
        "с",
        "со",
        "об",
        "от",
        "из",
        "для",
        "при",
    ]
)
_VOWEL = "аеёиоуыэюя"


def quiet_rows(plain, spans, prior, rate, boundaries, *, joins=False):
    """Map Vocos rows to the original 10.67 ms mel rows, or None for identity."""
    n = int(spans.sum())
    if n < 49 or len(spans) != len(plain):
        return None
    level = None
    keep = None
    for gap in gaps(plain):
        i = gap.offset
        if (
            i < 4
            or i + 3 >= len(plain)
            or not 10 <= spans[i] <= 39
            or gap.right in _CONNECTIVE
        ):
            continue
        # The narrower mode only touches a very long silence *before*
        # a preposition. After a single consonant the alignment often puts
        # that preposition's entire sound into the following space.
        phrase = (
            joins == "phrase"
            and 12 <= spans[i] <= 28
            and len(gap.left) >= 4
            and gap.left[-1] in _VOWEL + "ь"
            and (gap.right in _PREPOSITION or gap.right[0] not in _VOWEL)
        )
        if (
            joins
            and not phrase
            and (
                not 14 <= spans[i] <= 34
                or len(gap.left) < 3
                or gap.right not in _PREPOSITION
            )
        ):
            continue
        evidence = float(boundaries.logit(gap))
        if evidence > (-0.55 if phrase else -1.0 if joins else 0.24):
            continue
        # Preserve a larger rest where a semantic boundary is plausible.
        t = min(1.0, max(0.0, (evidence + 1.35) / 1.5))
        joint = gap.left in _JOIN or gap.right in _PREPOSITION
        reserve = 3 + (1 if joint else 6) * (t * t * (3 - 2 * t))
        if gap.left[-1] in _VOWEL and gap.right[0] in _VOWEL:
            reserve += 1.5
        width = int(spans[i])
        want = min(width - round(reserve * rate / 1.09), round(0.8 * width))
        if phrase:
            want = min(width - 4, 11)
        elif joins:
            want = min(want, width - 5, 11)
        if want < 3:
            continue
        if level is None:
            mel = prior.reshape(-1, 100)[:n]
            # Prior is half log amplitude plus one. Its constant offset
            # cancels in the ratio to the 90th percentile of this utterance.
            energy = np.exp(np.clip(mel * 4, -40, 24)).sum(1)
            level = 10 * np.log10(energy)
            level -= np.percentile(level, 90)
        start = int(spans[:i].sum())
        safe = level[start : start + width] < (-40 if phrase else -37 if joins else -33)
        safe[0] = safe[-1] = False
        edges = np.diff(safe.astype(np.int8))
        left = np.flatnonzero(edges > 0) + 1
        if not len(left):
            continue
        lengths = np.flatnonzero(edges < 0) + 1 - left
        best = int(np.argmax(lengths))
        length = int(lengths[best])
        count = min(want, length - 2)
        if count < (8 if joins else 3):
            continue
        k = start + int(left[best]) + (length - count) // 2
        if keep is None:
            keep = np.ones(n, dtype=bool)
        keep[k : k + count] = False
    return None if keep is None else np.flatnonzero(keep)


def frame_count(args):
    """Number of output mels including optional gesture or quiet-space edits."""
    if len(args) > 5:
        return len(args[5])
    return args[0] + (args[4].shift if len(args) > 4 else 0)
