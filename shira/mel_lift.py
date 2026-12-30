"""Local question contours for cl15 with the calibrated resonance profile.

The 128 coefficients are the balanced head from bench.voice_lift_fit
--strict. They map relative register and stress features to a pitch/level
residual around the last accented vowel of a question. Do not retime the
speech, edit the synthesized waveform or keep state across turns.
"""

from __future__ import annotations

import numpy as np

from .mel_cadence import confidence
from .mel_links import E, F, curve, project, ramp
from .mel_questions import MODES, segments

WEIGHTS = np.asarray(
    [
        [-0.084550, 0.018475],
        [0.004976, -0.047574],
        [-0.000859, 0.100996],
        [0.184812, 0.333827],
        [0.227025, 0.641966],
        [-0.105960, -0.253850],
        [0.019573, -0.081336],
        [-0.651194, -0.644835],
        [-0.122245, -1.626873],
        [0.073634, -0.206713],
        [0.198359, -0.000560],
        [0.093147, 0.258737],
        [-0.018439, 0.044882],
        [0.001427, -0.028142],
        [0.067383, 0.184000],
        [-0.059861, 0.433417],
        [-0.086283, 0.018530],
        [0.156658, 0.264313],
        [-0.422078, -0.134428],
        [0.195070, -0.316508],
        [0.273252, 0.368309],
        [-0.095009, 0.217973],
        [0.154043, 0.417762],
        [-0.295024, -0.340488],
        [0.240951, 0.353410],
        [-0.231137, -0.340418],
        [0.147606, 0.125599],
        [0.034619, -0.217560],
        [-0.125142, 0.070571],
        [0.233535, 0.175514],
        [0.078053, -0.050418],
        [-0.020971, 0.030345],
        [-0.038909, -0.087141],
        [0.040797, -0.095842],
        [-0.005916, -0.080133],
        [0.418217, 0.234765],
        [0.099160, -0.115740],
        [-0.367921, -0.141966],
        [-0.161765, -0.345972],
        [0.112860, -0.134529],
        [-0.081457, -0.029853],
        [-0.013058, 0.290811],
        [0.039232, 0.228542],
        [0.073446, 0.225937],
        [0.104361, -0.112324],
        [-0.029578, 0.068437],
        [-0.005629, -0.117772],
        [0.082200, -0.109274],
        [0.125962, -0.096280],
        [0.062110, -0.040273],
        [-0.002988, 0.103508],
        [-0.241516, -0.326673],
        [-0.117085, -0.271880],
        [0.128599, 0.133067],
        [0.124191, -0.078299],
        [0.279478, 0.136794],
        [0.442009, 0.092011],
        [-0.040455, -0.123291],
        [0.099711, 0.077147],
        [-0.035517, -0.006922],
        [-0.176366, -0.263572],
        [-0.123806, -0.153159],
        [0.215338, -0.040833],
        [0.101436, -0.066796],
    ],
    dtype="f",
)


def anchor(plain, h, d, use, q):
    """Locate a confidently voiced centre close to intended final stress.

    An unstressed last syllable and a noisy coda are different offsets.
    Use the end of voicing as a second reference for the word-final vowel.
    Avoid taking a global mean of two disjoint voiced spans.
    """
    if len(use) < 16:
        return None
    w = confidence(q)
    keep = np.flatnonzero((w > 0.32) & (q[:, 2] > 0.10))
    if len(keep) < 6:
        return None
    mid = 2 * use + 1
    end = mid[keep[-1]]
    edges = np.cumsum(d)
    stop = min(len(plain), int(np.searchsorted(edges, mid[-1], side="right")) + 1)
    while stop and not plain[stop - 1].isalpha():
        stop -= 1
    a = plain.rfind(" ", 0, stop) + 1
    vowels = np.flatnonzero(h[a:stop, 1]) + a
    if not len(vowels):
        return None
    prominent = np.flatnonzero(h[a:stop, 2]) + a
    j = prominent[-1] if len(prominent) else vowels[-1]
    after = int(np.sum(vowels > j))
    raw = edges[j] - 0.5 * d[j]
    final = edges[vowels[-1]] - 0.5 * d[vowels[-1]]
    expect = max(raw - 22.0, min(raw + end - final - 4.0, end - 3.0))
    mass = w * np.clip(0.8 * q[:, 2] + 0.25, 0.0, 1.0)
    score = mass * np.exp(-0.5 * ((mid - expect) / 7.0) ** 2)
    if score.max() < 0.13:
        return None
    weight = mass * np.exp(-0.5 * ((mid - mid[np.argmax(score)]) / 3.8) ** 2)
    return mid - float(np.average(mid, weights=weight)), mid - end, after


def registers(q):
    w = confidence(q)
    vi = np.flatnonzero(w > 0.55)
    if len(vi) < 7:
        return None
    pitch = curve(q[:, 0] * F, w, 3)
    level = curve(q[:, 2] * E, w, 3)
    core = vi[: max(5, int(0.78 * len(vi)))]
    base, gain = np.median(pitch[core]), np.median(level[core])
    rel = np.column_stack([pitch - base, level - gain])
    return rel, w, float(base), float(gain)


def bell(t, m, s):
    return np.exp(-0.5 * ((t - m) / s) ** 2)


def features(q, kind, geo, clock, predicted):
    t, late, after = clock
    z, w, base, gain = predicted
    pitch, power = z.T
    phase = geo[:, 0]

    def constant(a):
        return np.full(len(t), a)

    def local(y, c, r=7):
        b = bell(t, c, r) * w
        return constant(float(b @ y) / max(0.15, b.sum()))

    accent = np.column_stack([bell(t, j, 7) for j in (-28, -16, -8, 0, 8, 16, 28)])
    last = np.column_stack([bell(late, j, 7) for j in (-32, -20, -10, -3)])
    end = bell(t, 3, 10)
    before = bell(t, -12, 10)
    stop = bell(late, -6, 8)
    low = local(pitch, -15)
    high = local(pitch, 3)
    body = local(pitch, -30, 14)
    p = pitch / 4.0
    db = power / 8.0
    plain = np.column_stack(
        [
            constant(1.0),
            constant(min(2, after)),
            constant(min(2.0, len(q) / 110)),
            constant(base / 4.0),
            constant((gain - 12) / 8.0),
            constant(kind == 1),
            constant(kind == 2),
            p,
            db,
            w,
            q[:, 3],
            phase,
            np.clip(t / 28, -1, 1),
            np.clip(late / 30, -1, 1),
            (q[:, 0] * F - base - pitch) / 2.0,
            (pitch - curve(pitch, w, 8)) / 2.0,
            np.gradient(pitch),
            np.gradient(power) / 4.0,
            (pitch - curve(pitch, w, 15)) / 3.0,
            (power - curve(power, w, 9)) / 6.0,
            local(pitch, 16) / 4.0,
            body / 4.0,
            low / 4.0,
            high / 4.0,
            local(power, 0) / 6.0,
            local(power, -15) / 6.0,
        ]
    )
    interactions = np.column_stack(
        [
            p,
            db,
            (high - low) / 4.0,
            high / 4.0,
            body / 4.0,
            constant(after == 0),
            constant(after > 1),
            constant(kind == 1),
            constant(kind == 2),
        ]
    )
    x = np.column_stack(
        [plain, accent, last, *[interactions * b[:, None] for b in (before, end, stop)]]
    )
    return np.clip(x, -3.0, 3.0).astype("f")


def contour(sl, kind, geo, clock, src, style):
    """Keep a local inflection distinct from the neutral learned residual."""
    x = features(sl, kind, geo, clock, src)
    _, w, _, _ = src
    t, late, after = clock
    coeff, energy = (x @ WEIGHTS).T
    peak = bell(t, 2 if after else 4, 7.2)
    pre = bell(t, -12, 6.5)
    tail = bell(late, -4, 7)
    hand = 1.6 * peak - 0.79 * pre + 0.58 * tail
    if kind == 2:
        hand *= 0.75
    if style in ("focused", "serious"):
        hand *= 0.68

    def smooth(x):
        return 0.3 * x + 0.7 * curve(x, w, 4)

    coeff, energy = smooth(coeff), smooth(energy)
    coeff = 1.18 * (coeff + hand)
    energy += 1.3 * peak + 0.43 * tail
    # A separate, earlier dip softens the onset of the rise while retaining
    # the ceiling on high notes. Leave the start of short utterances alone.
    gate = ramp((t + 27) / 13) * ramp((late + 70) / 18) * w
    gate *= ramp((np.arange(len(t)) - 4) / 6)
    level = sl[:, 0] * F
    upper = np.clip(5.4 - level, 0.05, 2.86)
    lower = np.clip(-7.8 - level, -1.62, -0.05)
    offset = 0.84 * np.maximum(0, coeff) + 1.25 * np.minimum(0, coeff)
    offset -= 0.86 * bell(t, -10, 6)
    scale = 0.86 if kind == 2 else 1.0
    shift = np.clip(offset * scale, lower, upper)
    gain = np.clip(energy * 0.58, -1.0, 2.1)
    return shift * gate, gain * gate


def adjust(style, plain, h, d, cond, prior, dialogue, tint):
    """Apply a voiced accent only to sufficiently long polar questions."""
    if tint is None or style not in MODES or "?" not in plain:
        return cond, prior
    q = dialogue.estimate(cond)
    shift = np.zeros(len(q), "f")
    level = shift.copy()
    for _, u, kind, geo in segments(plain, h, d, q):
        if kind == 1 or len(u) < 34:
            continue
        clock = anchor(plain, h, d, u, q[u])
        src = registers(q[u])
        if clock is None or src is None:
            continue
        shift[u], level[u] = contour(q[u], kind, geo, clock, src, style)
    if not (shift.any() or level.any()):
        return cond, prior
    cond, prior = project(dialogue, q, shift, level, cond, prior, limit=1.4)
    return tint.adjust("steady", dialogue, plain, h, d, cond, prior)
