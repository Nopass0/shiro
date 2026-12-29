"""Small optional specialist for the existing YAMNet path.

The scores for the two rejection classes are never emitted as observations.
Alarm and confident open-vocabulary predictions remain authoritative.
"""

from __future__ import annotations

import hashlib

import numpy as np

from .policy import softmax

CODES = (13, 23, 42, 43, 44, 45, 69, 283, 20, 400, 94, 341, 333, 292, 288)
# The detector may be undecided between a sound and its parent. In particular
# "vehicle" alone is insufficient evidence to promote something to helicopter.
HUMAN = (13, 14, 15, 16, 17, 18, 23, 33, 34, 36, 37, 39, 40, 41, 42, 43, 44, 45, 53, 54)
MATCH = (
    (13, 14, 15, 16, 17, 18),
    (23, 33, 36, 39, 40),
    (42, 43),
    (42, 43, 34),
    (42, 43, 44, 45),
    (36, 39, 41, 44, 45),
    (69, 70, 71, 72, 73, 75),
    (283, 284, 285),
    (19, 20, 21),
    (400, 401, 402),
    (94, 96),
    (341,),
    (333,),
    (292, 293),
    (288, 289),
)
COMPATIBLE = (
    HUMAN,
    HUMAN,
    HUMAN,
    HUMAN,
    HUMAN,
    HUMAN,
    (67, 68),
    (277, 282, 287, 288, 289),
    (19, 20, 21, 22, 67),
    (398, 389, 485, 486),
    (67, 81, 93, 106, 107, 108),
    (294, 300, 337, 338, 398),
    (294, 329, 337, 338),
    (283, 284, 293, 484, 493),
    (277, 282, 283, 284, 287),
)
# Do not silently promote a chime, open sound or conversation to a nearby
# target. Some vocalisations do get a moderately high speech posterior.
NEVER = frozenset(
    (302, 304, 317, 318, 319, 349, 350, 382, 383, 384, 385, 389, 390, 391, 393, 394)
)
SHARED = frozenset((494, 500, 501, 502, 503, 504, 505, 506, 507, 508, 520))
KEY = "vocal-events.npz"
PIN = "fbad24e2e1af46b8d4f4e7221326221d612627ed4bc5de126d444fd33585f9a5"
# Row vector [posterior, compatible evidence, margin over runner-up, speech ceiling].
DEFAULTS = np.array([[0.59, 0.027, 0.10, 0.73], [0.79, 0.028, 0.22, 0.32]], "f")


class Tags:
    def __init__(self, w):
        self.w = w
        self.rule = np.asarray(w.get("gate", DEFAULTS), dtype="f")
        if self.rule.shape != (2, 4) or np.any((self.rule < 0) | (self.rule > 1)):
            raise ValueError("sound gate shape")
        shapes = {"weight": (17, 1545), "bias": (17,)}
        if "project_weight" in w:
            nh = len(w["project_weight"])
            if not 1 <= nh <= 128:
                raise ValueError("sound projection shape")
            shapes.update(
                project_weight=(nh, 1545), project_bias=(nh,), weight=(17, nh)
            )
        for k, s in shapes.items():
            if k not in w or w[k].shape != s:
                raise ValueError("sound specialist shape")
        if any(
            a.dtype != np.dtype("<f4") or not np.isfinite(a).all() for a in w.values()
        ):
            raise ValueError("sound specialist format")

    @classmethod
    def optional(cls, folder):
        path = folder / KEY
        if not path.is_file():
            return None
        if (
            path.stat().st_size > 2_000_000
            or hashlib.sha256(path.read_bytes()).hexdigest() != PIN
        ):
            raise ValueError("sound specialist checksum")
        with np.load(path, allow_pickle=False) as z:
            return cls(dict(z))

    def posterior(self, x):
        w = self.w
        if "project_weight" in w:
            x = np.tanh(x @ w["project_weight"].T + w["project_bias"])
        return softmax(x @ w["weight"].T + w["bias"])

    @staticmethod
    def proposal(y, scores, base):
        old, old_p, _ = base
        k = int(scores.argmax())
        if old in NEVER or k >= len(CODES) or old_p >= 0.97 and old in MATCH[k]:
            return None
        peak = float(scores[k])
        if peak < 0.25 or not np.isfinite(peak):
            return None
        voice = k < 6
        speech = float(y[:6].max())
        direct = max(float(y[i]) for i in MATCH[k])
        compatible = max(float(y[i]) for i in COMPATIBLE[k])
        if y[494] > 0.97 and direct < 0.035:
            return None
        if (
            old not in MATCH[k]
            and old not in COMPATIBLE[k]
            and old not in SHARED
            and old not in (0, 1, 2, 3, 4, 5, 12, 63, 65)
            and old_p >= 0.26
        ):
            return None
        # If only a parent is audible, require some support for a specific
        # sound, especially for transport and animals.
        support = max(direct, compatible * (0.62 if voice else 0.10))
        if not voice and direct < 0.003 and old not in MATCH[k]:
            return None
        gap = peak - float(np.partition(scores, -2)[-2])
        return k, peak, support, gap, speech

    @staticmethod
    def accept(row, rule):
        k, p, evidence, gap, speech = row
        minimum, support, margin, ceiling = rule[int(k >= 6)]
        return (
            p >= minimum and evidence >= support and gap >= margin and speech <= ceiling
        )

    def resolve(self, y, x, base):
        return self.refine(base, self.proposal(y, self.posterior(x), base))

    def refine(self, base, row):
        if row is not None and self.accept(row, self.rule):
            k, score, *_ = row
            if CODES[k] != base[0] or score > base[1]:
                return CODES[k], score, "specialist"
        return base


# Only the specified six classes are recalibrated. Classify the whole family
# of laughter together while preserving more specific observed labels.
VOCAL = {v: k for k, v in enumerate(CODES[:6])}
VOCAL.update(dict.fromkeys(range(14, 19), 0))


def combine(current, pooled, speech, gate):
    """Use no look-ahead. All evidence covers the current frame or its past."""
    a, post, proposal, old = current
    b, smooth, confirmed, _ = pooled
    k, score, basis = a
    if k not in speech and score < 0.35 and b[1] > score and b[0] not in speech:
        k, score, basis = b
    if k in NEVER or k in speech:
        return k, score, basis
    j = VOCAL.get(k)
    if j is not None:
        focus = int(post.argmax())
        joint = int(smooth.argmax())
        if j != focus and VOCAL.get(b[0]) != j and float(post[j]) < 0.25:
            score = min(score, 0.17)
            basis = "uncertain"
        elif j != joint:
            score = min(score, 0.19)
            basis = "uncertain"
    if (
        score < 0.9
        and confirmed is not None
        and confirmed[0] < 6
        and confirmed[0] != j
        and confirmed[1] >= 0.68
        and proposal is not None
        and proposal[0] == confirmed[0]
        and proposal[1] >= 0.32
        and Tags.accept(confirmed, gate)
        and old[0] not in NEVER
    ):
        return CODES[confirmed[0]], confirmed[1], "specialist"
    return k, score, basis
