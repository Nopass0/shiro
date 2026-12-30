"""Compare question trajectories on a new text split through the live cl15 voice.

Measured endpoints use normalised autocorrelation of PCM, independent of
the pitch proxy used to position the intended accent. All arms reference the
same original letter clock. A higher pitch is not a quality judgement.
"""

from __future__ import annotations

import argparse
import hashlib
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import numpy as np

from bench import voice_groups as audit
from bench.voice_lift_fit import anchor, bell, features, registers
from bench.voice_quality import HOP as ANALYSIS_HOP
from bench.voice_quality import WIN, _level, _tracks
from bench.voice_rise_board import SIGNATURE, board
from shira import mel_questions
from shira.mel_links import F, curve, project, ramp
from shira.mel_questions import segments
from shira.vocos import HOP

MODES = dict.fromkeys(
    ("plain", "readout", "focus", "strong"), ("expressive", False, False, "expressive")
)
PAIRS = tuple(("plain", k) for k in tuple(MODES)[1:])
OLD = mel_questions.adjust


def move(q, use, kind, geo, plain, h, d, mode, style, weights):
    sl = q[use]
    clock = anchor(plain, h, d, use, sl)
    src = registers(sl)
    if clock is None or src is None:
        return None
    x = features(sl, kind, geo, clock, src)
    _, w, _, _ = src
    t, late, after = clock
    coeff, energy = (x @ weights).T
    peak = bell(t, 2 if after else 4, 7.2)
    pre = bell(t, -12, 6.5)
    tail = bell(late, -4, 7)
    hand = 1.6 * peak - 0.79 * pre + 0.58 * tail
    if kind == 1:
        hand *= 0.1
    if kind == 2:
        hand *= 0.75
    if style in ("focused", "serious"):
        hand *= 0.68

    def smooth(x):
        return 0.3 * x + 0.7 * curve(x, w, 4)

    coeff, energy = smooth(coeff), smooth(energy)
    scale = 1.0
    if mode == "focus":
        scale = 1.18
        coeff += hand
        energy += 1.3 * peak + 0.43 * tail
    elif mode == "strong":
        scale = 0.94
        coeff += 1.63 * hand
        energy += 1.25 * peak + 0.52 * tail
    gate = ramp((t + 42) / 16) * ramp((late + 70) / 18) * w
    level = sl[:, 0] * F
    upper = np.clip(5.4 - level, 0.05, 3.4)
    lower = np.clip(-7.8 - level, -1.7, -0.05)
    shift = np.clip(coeff * scale, lower, upper)
    gain = np.clip(energy * 0.74, -1.25, 2.6)
    return shift * gate, gain * gate


def trial(style, plain, h, d, cond, prior, dialogue, mode, weights, observed):
    c, pr = OLD(style, plain, h, d, cond, prior, dialogue)
    q = dialogue.estimate(c)
    shift = np.zeros(len(q), "f")
    level = shift.copy()
    for _, u, k, g in segments(plain, h, d, q):
        clock = anchor(plain, h, d, u, q[u])
        if clock is not None:
            centre = float(2 * u[0] + 1 - clock[0][0])
            observed.append([centre, int(u[0]), int(u[-1]), int(k)])
        if mode != "plain":
            result = move(q, u, k, g, plain, h, d, mode, style, weights)
            if result is not None:
                shift[u], level[u] = result
    if mode == "plain" or not (shift.any() or level.any()):
        return c, pr
    return project(dialogue, q, shift, level, c, pr, limit=1.4)


def measurements(y, centres):
    if not centres:
        return {}
    x = y.astype("f") / 32768
    ref = max(float(np.percentile(_level(x), 90)), 1.0e-8)
    (frequency, rho, _, total, body, *_), _ = _tracks(x, ref)
    mid = (np.arange(len(frequency)) * ANALYSIS_HOP + WIN / 2) / HOP
    stable = (
        (body > ref * 0.025)
        & (body > total * 0.50)
        & (rho > 0.65)
        & (frequency >= 90)
        & (frequency < 460)
    )
    if stable.sum() < 5:
        return {}
    notes = 12 * np.log2(frequency / 245.0)
    voice = frequency[stable]
    out = {
        "voice_p95_hz": float(np.percentile(voice, 95)),
        "above_365_pct": float(np.mean(voice > 365) * 100),
        "below_175_pct": float(np.mean(voice < 175) * 100),
    }
    slopes = []
    accents = []
    for centre, a, b, _ in centres:
        ix = stable & (mid >= 2 * a) & (mid <= 2 * b + 2)
        relative = mid[ix] - centre
        f = notes[ix]
        pre = f[(relative >= -22) & (relative <= -6)]
        here = f[(relative >= -5) & (relative <= 10)]
        if len(here) < 3:
            continue
        high = np.percentile(here, 80)
        accents.append(float(high))
        if len(pre) >= 3:
            slopes.append(float(high - np.median(pre)))
    if slopes:
        out.update(
            rise_st=np.mean(slopes), upward=float(np.mean(np.array(slopes) >= 1.35))
        )
    if accents:
        out["accent_st"] = float(np.mean(accents))
    return out


def run(a):
    with np.load(a.weights, allow_pickle=False) as f:
        weights = f["biased"]
    if (
        weights.shape != (64, 2)
        or weights.dtype != np.float32
        or not np.isfinite(weights).all()
    ):
        raise ValueError("invalid question profile")
    digest = hashlib.sha256(weights.tobytes()).hexdigest()
    prompts = list(board())
    render = audit.render
    report = audit.report
    mode = "plain"

    @contextmanager
    def scope(voice, trial_mode):
        nonlocal mode
        mode = trial_mode
        try:
            yield
        finally:
            mode = "plain"

    def traced(voice, group, style, text, rate):
        centres = []

        def apply(*args):
            return trial(*args, mode, weights, centres)

        with patch.object(mel_questions, "adjust", apply):
            y, info = render(voice, group, style, text, rate)
        return y, {**info, "centres": centres, "heard": measurements(y, centres)}

    def checked(data, **kw):
        rows = data["records"]
        for arm in rows.values():
            for i, (group, *_) in enumerate(prompts):
                row = arm[i]
                base = rows["plain"][i]
                if group == "other" and row["hash"] != base["hash"]:
                    raise ValueError("negative control changed")
                if (
                    row["centres"] != base["centres"]
                    or row["duration"] != base["duration"]
                ):
                    raise ValueError("different question clock")
        result = report(data, **kw)
        result["focus"] = {}
        for k in ("all", "polar", "check", "wh", "mixed"):
            ids = [
                i
                for i, (g, *_) in enumerate(prompts)
                if (
                    g != "other"
                    if k == "all"
                    else g in ("final", "weak")
                    if k == "polar"
                    else g == k
                )
            ]
            scores = {}
            for key in (
                "rise_st",
                "upward",
                "accent_st",
                "voice_p95_hz",
                "above_365_pct",
                "below_175_pct",
            ):
                valid = [
                    i for i in ids if all(key in v[i]["heard"] for v in rows.values())
                ]
                if not valid:
                    continue
                scores[key] = {
                    "paired": len(valid),
                    "columns": [
                        "baseline",
                        "candidate",
                        "difference",
                        "low_95",
                        "high_95",
                    ],
                    **{
                        right: audit.interval(
                            *(
                                [rows[m][i]["heard"][key] for i in valid]
                                for m in (left, right)
                            )
                        )
                        for left, right in PAIRS
                    },
                }
            result["focus"][k] = scores
        return result

    with patch.object(audit, "render", traced), patch.object(audit, "report", checked):
        audit.run(
            a,
            prompts=prompts,
            expected=SIGNATURE,
            modes=MODES,
            pairs=PAIRS,
            scope=scope,
            tint=True,
            contacts=True,
            fingerprint={"lift": list(MODES), "weights": digest},
        )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", type=Path, default=Path(".local/models"))
    p.add_argument("--asr", type=Path, default=Path(".local/models"))
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--out", type=Path, default=Path("reports/voice_lift.json"))
    p.add_argument("--resume", type=int, default=0)
    p.add_argument("--audio", action="store_true")
    run(p.parse_args())


if __name__ == "__main__":
    main()
