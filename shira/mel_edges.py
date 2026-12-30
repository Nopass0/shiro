"""Bounded first/last voiced contour readout for the frozen cl15 graph.

Fit by bench.voice_edges_fit. A side is 0 at the start or 1 at the end.
Each observation spans two 256-sample frames, about 21 ms at 24 kHz.
"""

from __future__ import annotations

import numpy as np

from .mel_cadence import attack, confidence
from .mel_links import E, F, curve, project, ramp

WEIGHTS = np.asarray(
    [
        [
            [0.04353, 0.49971],
            [-0.05412, -0.17707],
            [-0.19304, -0.32529],
            [-0.03613, 0.15327],
            [0.00073, 0.05659],
            [-0.0253, 0.00963],
            [0.0368, -0.20113],
            [-0.0426, 0.03039],
            [0.26621, 0.33824],
            [-0.01833, 0.30996],
            [-0.89363, -0.26367],
            [-0.07667, -1.5618],
            [-0.10027, -0.24355],
            [0.30666, 0.17881],
            [0.1621, 0.41871],
            [-0.14436, -0.44783],
            [-0.09435, 0.04685],
            [0.14106, 0.34899],
            [-0.26936, 0.04737],
            [-0.04623, -0.41428],
            [-0.09875, -0.02916],
            [-0.75548, -0.32051],
            [-0.04779, -1.35944],
            [-0.51172, -0.07593],
            [0.05635, -0.13194],
            [-0.00029, 0.00678],
            [-0.00314, 0.26729],
            [-0.32258, -0.1392],
            [-0.04499, 0.17904],
            [0.08975, -0.08169],
            [-0.02652, -0.34063],
            [0.05658, 0.15408],
            [0.23251, -0.41816],
            [-0.44212, -0.41879],
            [0.00453, -0.03543],
            [-0.13558, 0.02517],
            [-0.1177, 0.07452],
        ],
        [
            [0.14275, 0.52942],
            [0.08148, 0.25226],
            [-0.13256, -0.41699],
            [-0.03321, 0.01913],
            [0.08123, 0.15545],
            [0.13027, 0.1954],
            [0.04232, 0.00843],
            [0.16064, 0.10192],
            [0.30943, 0.2653],
            [0.13297, 0.48643],
            [-0.95368, -0.15748],
            [-0.02206, -1.77084],
            [-0.09775, -0.22013],
            [0.27376, 0.19691],
            [-0.07567, 0.24739],
            [0.06814, 0.49458],
            [0.07628, 0.41498],
            [0.0855, 0.01668],
            [-0.64735, -0.0069],
            [-0.04002, -0.73892],
            [-0.08356, -0.03127],
            [-0.52698, -0.15629],
            [0.00584, -1.23122],
            [-0.41757, -0.62251],
            [-0.32697, -0.60837],
            [-0.11982, -0.13193],
            [-0.30492, 0.44732],
            [-0.00987, 0.00883],
            [-0.0751, 0.03328],
            [-0.58132, -0.54899],
            [0.08588, -0.04183],
            [0.05408, -0.27503],
            [0.21411, 0.12955],
            [0.25527, 0.58907],
            [-0.16165, -0.23611],
            [0.24129, 0.20613],
            [0.05607, -0.22497],
        ],
    ],
    dtype="f",
)


def track(q):
    """Contour relative to the middle 60 percent of voiced frames."""
    w = confidence(q)
    vi = np.flatnonzero(w > 0.60)
    if len(vi) < 20 or len(q) < 42:
        return None
    z = np.column_stack(
        [curve(q[:, i] * x, w, 3) for i, x in ((0, F), (2, E), (3, np.float32(1)))]
    )
    m = vi[len(vi) // 5 : len(vi) - len(vi) // 5]
    base = np.median(z[m], 0)
    return vi, w, z, base


def features(q, plain, side, a):
    """Index by both wall time and the count of confidently voiced pairs."""
    vi, w, z, base = a
    direction = 1 if side == 0 else -1
    ids = vi[::direction]
    left, right = ids[0], ids[min(17, len(ids) - 1)]
    area = z - base
    zleft = np.median(area[ids[:5]], 0)
    zright = np.median(area[ids[6:15]], 0)
    t = direction * (np.arange(len(q), dtype="f") - left)
    position = np.interp(t, t[ids], np.arange(len(ids))).astype("f")
    p = np.arange(len(q))
    f, l, s = area.T
    local_f = curve(f, w, 8)
    local_l = curve(l, w, 8)
    local_s = curve(s, w, 8)
    short = (right - left) * direction / 16.0 - 1
    slope = (
        direction * (f[np.minimum(p + 2, len(p) - 1)] - f[np.maximum(p - 2, 0)]) * 0.25
    )
    level = (
        direction * (l[np.minimum(p + 2, len(p) - 1)] - l[np.maximum(p - 2, 0)]) * 0.25
    )
    one = np.ones_like(t)
    g = np.clip(position / 7 - 1, -1, 1)
    x = np.column_stack(
        [
            one,
            g,
            g * g,
            ramp((t - 1) / 7),
            ramp((position - 8) / 5),
            ramp((position - 3) / 2) * ramp((13 - position) / 5),
            zleft[0] * 0.25 * one,
            zleft[1] * 0.25 * one,
            zright[0] * 0.25 * one,
            zright[1] * 0.25 * one,
            0.25 * f,
            0.2 * l,
            s,
            0.16 * slope,
            0.14 * level,
            0.4 * base[0] * one,
            0.13 * (base[1] - 14) * one,
            0.5 * base[2] * one,
            0.35 * local_f,
            0.19 * local_l,
            local_s,
            0.27 * np.clip(f - local_f, -2, 2),
            0.25 * np.clip(l - local_l, -4, 4),
            g * 0.25 * f,
            g * 0.2 * l,
            0.5 * np.maximum(0, -0.25 * f - 1),
            0.5 * np.maximum(0, -0.25 * l - 1),
            0.5 * np.maximum(0, 0.25 * f - 0.5),
            0.5 * np.maximum(0, 0.25 * l - 0.5),
            0.32 * one * np.log(len(q) / 90),
            q[:, 1],
            q[:, 3],
            0.49 * one * short,
            0.38 * one * (plain.endswith("!")),
            one
            * (plain[0] in "оыауияеёэю" if side == 0 else plain[-2] in "оыауияеёэю"),
            one * (plain[0] in "сшжфц" if side == 0 else plain[-2] in "сшжфц"),
            np.clip(t - position, -1, 8) * 0.1,
        ]
    )
    return x, w, t, position


def trim(y, side, phase, w, t):
    v = y[:, 0]
    e = y[:, 1]
    if side == 1:
        gg = ramp((14 - phase) / 8) * ramp((24 - t) / 8) * w
        return np.column_stack(
            [np.clip(v, -0.4, 2.3) * gg, np.clip(e, -0.55, 2.0) * gg]
        )
    else:
        gg = ramp((13 - phase) / 6) * ramp((23 - t) / 8) * w
        return np.column_stack(
            [np.clip(v, -1.4, 0.55) * gg, np.clip(e, -1.4, 1.4) * gg]
        )


def suggest(mode, q, plain, hints, spans, protect_end=False):
    if len(plain) < 2 or plain[-1] not in ".!":
        return None
    row = track(q)
    if row is None:
        return None
    prior = attack(q, hints, spans)
    changes = np.zeros((len(q), 2), dtype="f")
    indices = np.arange(len(q))
    for side in (0, 1):
        if side and protect_end:
            continue
        x, w, t, pos = features(q, plain, side, row)
        pred = trim(x @ WEIGHTS[side], side, pos, w, t)
        smooth = np.column_stack([curve(pred[:, j], w, 4) for j in range(2)])
        # Limit the extent of each edge and preserve unvoiced consonants.
        opposite = indices if side else len(q) - 1 - indices
        # On short replies, two edges may otherwise adjust a voiced pair
        # twice. Fade and meet at the centre of the voiced sequence.
        budget = (len(row[0]) - 1) * 0.5
        window = (
            ramp((opposite - 8) / 12.0)
            * ramp((t + 5) / 3.0)
            * ramp((17 - pos) / 4.0)
            * ramp((budget - pos) / 3.0)
            * w
        )
        if not side and mode == "accent" and prior is not None:
            smooth[:, 0] = 0.68 * prior[0] + 0.25 * smooth[:, 0]
            smooth[:, 1] += 0.42 * prior[1]
        changes += smooth * window[:, None]
    if mode == "accent":
        changes[:, 1] *= 0.42
    return changes


def adjust(mode, dialogue, plain, hints, spans, cond, prior, *, protect_end=False):
    q = dialogue.estimate(cond)
    move = suggest(mode, q, plain, hints, spans, protect_end)
    if move is None or not np.any(move):
        return cond, prior
    return project(dialogue, q, move[:, 0], move[:, 1], cond, prior)
