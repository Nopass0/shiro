"""Stress-relative question intonation on the cl15 speech graph.

Fit with bench.voice_questions on disjoint local Russian question clauses.
Only the style and live acoustic prediction are needed during inference.
"""

from __future__ import annotations

import re

import numpy as np

from .mel_dialogue import SIZE, harmonics

# Seven phrase bins, six final-accent windows, ten question-word windows,
# three nearest-accent windows and two endpoint windows. Each pair predicts
# pitch and energy. Coefficients use neutral then curious training clauses.
WEIGHTS = np.array(
    [
        [
            [0.1948, 0.96358],
            [0.17907, 0.95485],
            [0.07101, 0.90119],
            [0.06834, 0.94413],
            [-0.00572, 0.9516],
            [-0.09717, 1.00117],
            [-1.02732, 0.46398],
            [0.19515, 0.03802],
            [0.14311, 0.1148],
            [0.2509, 0.00314],
            [-0.54546, -0.02118],
            [-0.1266, -0.15891],
            [-0.40386, -0.26911],
            [-0.00156, -0.11684],
            [0.28224, 0.01093],
            [-0.10632, 0.01937],
            [0.1329, 0.05902],
            [0.09682, 0.06368],
            [0.19266, -0.04153],
            [0.06825, -0.02224],
            [0.25482, 0.07534],
            [-0.01572, 0.00846],
            [0.13807, 0.08543],
            [-0.03394, 0.02961],
            [0.35783, 0.13501],
            [-0.00733, -0.07162],
            [-0.1229, -0.06228],
            [0.08178, 0.21306],
        ],
        [
            [0.34652, 1.16282],
            [0.11898, 1.1268],
            [0.39085, 1.16824],
            [0.39272, 1.21846],
            [-0.00488, 1.21931],
            [0.16283, 1.20479],
            [-0.52505, 0.49844],
            [0.23193, -0.03116],
            [-0.06869, 0.16124],
            [-0.05699, 0.11592],
            [-0.2685, -0.00702],
            [-0.25559, -0.05268],
            [-0.06315, -0.08746],
            [0.0296, -0.00036],
            [0.2308, 0.04408],
            [-0.09114, -0.04764],
            [0.13976, 0.19277],
            [0.29322, -0.04675],
            [0.19152, 0.02639],
            [0.41681, -0.02216],
            [0.43616, 0.02487],
            [0.29821, 0.0005],
            [0.20282, -0.03064],
            [-0.28927, 0.07679],
            [0.05167, 0.08435],
            [0.18627, -0.00525],
            [0.33845, 0.10483],
            [-0.00858, 0.28322],
        ],
    ],
    dtype="f",
)
MODES = frozenset(("surprised", "playful", "focused", "curious", "serious"))
QUERY = re.compile(
    r"\b(?:кто|кого|кому|кем|что|чему|чем|чего|зачем|где|куда|откуда|как(?:о[ейю]|ая|ие|ую|их|ого|ому|им|ов|ова|ой)?|почему|сколько|когда|котор[а-яё]+|чей|чья|чьи|насколько)\b"
)
CHECK = re.compile(
    r"\b(?:правда|разве|точно|серьёзно|понимаешь|видишь|видел[аи]?|слышишь|думаешь|помнишь|можешь|неужели|уверен[аы]?|хочешь|ли)\b"
)


def segments(plain, h, spans, q):
    """Return local time, nearest accent and discourse anchor on the mel clock."""
    edges = np.r_[0, np.cumsum(spans)]
    mid = 2 * np.arange(len(q)) + 1
    begin = 0
    for j, mark in enumerate(plain):
        if mark not in ".?!":
            continue
        a = begin
        begin = j + 1
        if mark != "?":
            continue
        while a < j and plain[a] == " ":
            a += 1
        words = plain[a:j]
        if not words:
            continue
        start, stop = edges[a], edges[j]
        use = np.flatnonzero((mid >= start) & (mid < stop))
        if len(use) < 4:
            continue
        t = mid[use]
        pitch = q[use]
        mass = (
            np.clip((pitch[:, 1] + 0.03) / 0.85, 0, 1)
            * np.clip((pitch[:, 2] + 0.07) / 1.35, 0, 1) ** 1.5
        )
        active = np.flatnonzero(mass > 0.095)
        if len(active) < 3:
            continue
        strong = np.flatnonzero(h[a:j, 2]) + a
        if not len(strong):
            strong = np.flatnonzero(h[a:j, 1]) + a
        if not len(strong):
            continue
        marker = [
            m
            for pattern in (CHECK, QUERY)
            if (m := pattern.search(words)) and not words.startswith("ну что,")
        ]
        if marker:
            match = min(marker, key=lambda m: m.start())
            u = a + match.start()
            v = a + match.end()
            vowels = np.flatnonzero(h[u:v, 2])
            if not len(vowels):
                vowels = np.flatnonzero(h[u:v, 1])
            anchor = u + (vowels[0] if len(vowels) else 0)
            if match[0] == "ли":
                previous = strong[strong < u]
                if len(previous):
                    anchor = previous[-1]
            kind = 2 if match.re is CHECK else 1
        else:
            anchor = strong[-1]
            kind = 0
        centers = np.r_[strong, anchor]
        predicted = edges[centers] + 0.5 * spans[centers]
        # Move landmarks towards voiced energy. Endpoints may be off by
        # several letters because text alignments spread over plosives.
        kernel = np.exp(-0.5 * ((t[None] - predicted[:, None]) / 8.5) ** 2) * mass[None]
        center = (kernel @ t + predicted * 0.018) / (kernel.sum(1) + 0.018)
        at = center[-1]
        tail = center[-2]
        near = center[:-1]
        d = t - near[np.searchsorted(0.5 * (near[:-1] + near[1:]), t)]
        first, last = t[active[0]], t[active[-1]]
        phase = np.clip((t - first) / max(1, last - first), 0, 1)
        yield words, use, kind, np.column_stack((phase, t - tail, t - at, d, last - t))


def basis(kind, geo):
    phase, tail, anchor, near, remaining = geo.T

    def bell(x, centers, sd):
        return np.exp(-0.5 * ((x[:, None] - np.array(centers)[None]) / sd) ** 2)

    line = np.clip(1 - np.abs(phase[:, None] * 6 - np.arange(7)), 0, 1)
    end = bell(tail, [-20, -11, -4, 3, 10, 20], 6)
    gesture = bell(anchor, [-12, -4, 4, 12, 22], 6)
    dist = bell(near, [-7, 0, 7], 5)
    late = bell(remaining, [0, 6], 4)
    return np.column_stack(
        (line, end, gesture * (kind == 1), gesture * (kind == 2), dist, late)
    )


def cadence(plain, spans, rate, style):
    """Make room for the next sentence. Never extend the final block."""
    out = spans.copy()
    target = {"surprised": 21, "focused": 16, "serious": 16}.get(style, 18)
    for boundary in re.finditer(r"\? ", plain):
        j = boundary.start()
        out[j] += max(0, round(target * rate / 1.09) - int(sum(out[j : j + 2])))
    return out if out.sum() <= 2048 else spans


def contour(q, kind, geo, style):
    """Distinguish a rise on a check word from focus at the end.

    q[:,0] is approximately 4 log(F0/245). Energy and voicing jointly
    downweight regions where pitch edits could add an audible buzz.
    """
    phase, tail, anchor, near, remaining = geo.T
    X = basis(kind, geo)
    level, energy = (X @ WEIGHTS[0]).T
    lead = anchor if kind else tail

    def bell(t, a, s):
        return np.exp(-0.5 * ((t - a) / s) ** 2)

    gate = np.clip((q[:, 1] + 0.13) / 1.06, 0, 1) * np.clip(
        (q[:, 2] + 0.42) / 0.94, 0, 1
    )
    taps = np.array([1, 2, 3, 4, 3, 2, 1], "f") / 16

    def smooth(v):
        return np.convolve(np.pad(v, 3, mode="edge"), taps, "valid")

    register = smooth(q[:, 0] * gate) / np.maximum(0.05, smooth(gate))
    lift = (
        0.88 * bell(lead, 3, 7) - 0.76 * bell(lead, -10, 8) - 0.21 * bell(lead, 16, 8)
    )
    end = bell(remaining, 6, 9) - 0.44 * bell(remaining, 23, 10)
    turn = bell(tail, 2, 10)
    if style in ("curious", "surprised"):
        ask, accent = (X @ WEIGHTS[1]).T
        difference = 0.34 * (ask - level) + 0.10 * (ask - 0.31)
        pitch = difference + (0.70 if style == "surprised" else 0.52) * lift
        pitch += 0.11 * bell(near, -2, 6) + (0.39 if kind == 2 else 0.22) * end
        pitch -= 0.14 * bell(phase, 0.60, 0.17)
        gain = 0.04 + 1.83 * bell(lead, 0, 7) + 1.52 * (accent - 1.13) + 1.15 * turn
    elif style == "playful":
        # A subdued rise approaching the accent followed by a small rebound.
        pitch = 0.09 * level - 0.20 * bell(phase, 0.0, 0.15)
        pitch += 0.42 * bell(phase, 0.27, 0.14) - 0.36 * bell(phase, 0.53, 0.13)
        pitch += 0.49 * bell(lead, -4, 7) - 0.33 * bell(lead, 16, 9) + 0.55 * end
        gain = 0.32 + 1.70 * bell(lead, -3, 7) + 1.40 * (energy - 1.0) + 0.88 * turn
    else:
        pitch = 0.09 * level - 0.03 + 0.40 * lift + 0.07 * end
        gain = 0.13 + 1.64 * bell(lead, -2, 7) + 1.35 * (energy - 1.0) + 0.56 * turn
    ceiling = np.maximum(-0.36, 1.08 - 0.94 * register)
    floor = np.minimum(0.19, -1.60 - 0.97 * register)
    shift = np.minimum(np.maximum(pitch, floor), ceiling)
    short = 0.68 + 0.32 * np.clip((remaining[0] - 35) / 70, 0, 1)
    shift = short * np.clip(shift, -0.55, 0.92)
    return shift * gate, np.clip(gain, -1.5, 2.8) * gate


def adjust(style, plain, hints, spans, cond, prior, dialogue):
    """Apply to question clauses only in the same local pre-flow pass."""
    if style not in MODES or "?" not in plain:
        return cond, prior
    q = dialogue.estimate(cond)
    target = q.copy()
    db = np.zeros(len(q), dtype="f")
    strength = 0.66 if style in ("playful", "curious") else 1.0
    for _, use, kind, geo in segments(plain, hints, spans, q):
        shift, gain = contour(q[use], kind, geo, style)
        target[use, 0] += strength * shift
        db[use] = gain
    target[:, 0] = np.clip(target[:, 0], -2.8, 2.8)
    delta = np.clip((harmonics(target) - harmonics(q)) @ dialogue.response, -1.42, 1.42)
    curve, bands = delta[None, :, :256], delta[None, :, 256:]
    if strength < 1:
        # Rebalance this *change* only. A full-band shift at high pitch
        # otherwise changes the speaker's spectral colour as well as F0.
        slope = bands.reshape(-1, 100)
        taps = np.array([1, 2, 3, 4, 5, 4, 3, 2, 1], "f") / 25
        padded = np.pad(slope, ((0, 0), (4, 4)), mode="edge")
        smooth = np.lib.stride_tricks.sliding_window_view(padded, 9, axis=1) @ taps
        bands = (0.87 * slope - 0.22 * smooth).reshape(prior.shape)
        curve = 0.84 * curve
        db *= 0.82
    level = db[None, :, None] * np.float32(0.5 * SIZE)
    return cond + curve, prior + bands + level
