"""Test a trained 1109-parameter pause and register predictor on cl15.

The original acoustic timeline and the noise samples remain unchanged.
An optional shorter output clock can omit central low-energy rows of an
overlong orthographic space. Never trim a comma or any part of a letter.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np

from bench import voice_groups as audit
from bench.voice_gaps_board import SIGNATURE, board
from bench.voice_gaps_data import energy
from bench.voice_gaps_features import boundaries, features, quiet_range, summary
from bench.voice_gaps_fit import apply
from bench.voice_quality import HOP as ANALYSIS_HOP
from bench.voice_quality import WIN, _level, _tracks
from shira import mel_lift, mel_stream
from shira.mel_boundaries import _CLAUSE
from shira.mel_cadence import confidence
from shira.mel_links import project, ramp
from shira.vocos import HOP

MODES = dict.fromkeys(
    ("plain", "timing", "reset"), ("expressive", False, False, "expressive")
)
PAIRS = (("plain", "timing"), ("plain", "reset"), ("timing", "reset"))
FORBID = _CLAUSE | {"и", "да", "потому", "ведь", "ни"}
SHAPES = {
    "mean": (75,),
    "scale": (75,),
    "0.weight": (14, 75),
    "0.bias": (14,),
    "2.weight": (3, 14),
    "2.bias": (3,),
}


def load_weights(path, report):
    tag = "residual_"
    with np.load(path, allow_pickle=False) as z:
        w = {k.removeprefix(tag): z[k] for k in z if k.startswith(tag)}
    if (
        sorted(w) != sorted(SHAPES)
        or any(
            v.shape != SHAPES[k] or v.dtype != np.float32 or not np.isfinite(v).all()
            for k, v in w.items()
        )
        or w["scale"].min() < 0.1
    ):
        raise ValueError("invalid transition model")
    key = hashlib.sha256(b"".join(w[k].tobytes() for k in sorted(w))).hexdigest()
    if key != report["training"]["residual"]["weights"]:
        raise ValueError("different transition checkpoint")
    return w, key


def sample(net, style, plain, d, prior, p, weights):
    """Predict boundaries and local register jumps on the source clock."""
    n = int(d.sum())
    level = energy(prior.reshape(-1, 100)[:n] * 2 - 2)
    q = np.repeat(p, 2, axis=0)[:n]
    ticks = np.r_[0, np.cumsum(d)]
    rows = []
    for g in boundaries(plain):
        a, b = int(ticks[g.start]), int(ticks[g.stop])
        if a < 15 or n - b < 22:
            continue
        estimate = summary(q, level, a, b)
        if (
            g.mark == " "
            and estimate[0] < 3
            and (abs(estimate[7]) <= 4.5 or estimate[9] <= 3)
        ):
            continue
        score = net.logit(g.words)
        f = features(g, ticks, score, style, plain, d, level, estimate)
        base = estimate[[0, 7, 8]]
        values = apply(weights, f[None], base[None], "residual")[0]
        rows.append((g, a, b, estimate, score, values))
    return rows, level


def trim(power, g, a, b, description, evidence, predicted):
    """Return a half-open source range; a guard stays on each edge."""
    quiet = description[0]
    if (
        g.mark != " "
        or len(g.words.left) < 3
        or g.words.right in FORBID
        or evidence >= -1.52
        or quiet < 8
        or b - a < 8
        or b - a > 36
    ):
        return None
    # A separate lexical pause logit and the learned estimate both
    # influence the retained floor. The cap handles unusual weak joins.
    excess = min(quiet - predicted + 1.0, max(0, quiet - 6))
    cap = 6 + 3 * ramp((evidence + 3.6) / 1.25)
    want = round(min(8, max(excess, quiet - cap)))
    if want < 2:
        return None
    i, j = quiet_range(power, a, b, pad=1, cut=-36)
    i = max(a, i)
    j = min(b, j)
    count = min(int(j - i - 4), want)
    if count < 2:
        return None
    k = i + (j - i - count) // 2
    return k, k + count


def edits(data, power, p):
    """Bound both shifts and coordinate them across neighbouring syllables."""
    n = len(power)
    x = 2 * np.arange(len(p)) + 1
    weight = confidence(p)
    shift = np.zeros(len(x), "f")
    level = shift.copy()
    norm = shift.copy()
    keep = np.ones(n, bool)
    cuts = []
    accents = []
    for g, a, b, describe, evidence, prediction in data:
        cut = trim(power, g, a, b, describe, evidence, prediction[0])
        if cut is not None:
            i, j = cut
            keep[i:j] = False
            cuts.append((i, j))
        if not describe[2] or a < 18 or n - b < 23:
            continue
        df, dg = prediction[1:] - describe[7:9]
        if abs(df) <= 1.1 and abs(dg) <= 2.4:
            continue
        left, right = quiet_range(power, a, b)
        mid = (left + right) // 2 if left < right else (a + b) // 2
        first = np.flatnonzero((x < mid) & (x >= a - 42) & (weight > 0.32))
        last = np.flatnonzero((x >= mid) & (x < b + 42) & (weight > 0.32))
        if min(len(first), len(last)) < 3:
            continue
        u = x[first[-5:]].mean()
        v = x[last[:5]].mean()
        if v - u <= 9:
            continue
        before = np.exp(-0.5 * ((x - u) / 10.0) ** 2) * ramp((mid + 1 - x) / 5.0)
        after = np.exp(-0.5 * ((x - v) / 10.0) ** 2) * ramp((x - mid + 1) / 5.0)
        contrast = (0.47 if g.mark == " " else 0.57) * (after - before)
        shift += contrast * np.clip(df, -2.3, 2.3)
        level += contrast * np.clip(dg, -3.4, 3.4)
        norm += before + after
        accents.append((int(mid), g.mark))
    gate = (
        ramp((x - 15) / 23.0) * ramp((n - x - 28) / 24.0) * weight / np.maximum(1, norm)
    )
    pitch = (np.clip(shift, -1.2, 1.2) * 0.74 * gate).astype("f")
    gain = (np.clip(level, -1.8, 1.8) * 0.74 * gate).astype("f")
    return cuts, accents, pitch, gain, np.flatnonzero(keep) if cuts else None


def estimate_effect(y, cuts, accents):
    """Use independent F0 estimates on delivered PCM near each matched accent."""
    values = {"omitted_db": [], "offsets": []}
    if not accents and not cuts:
        return values
    x = y.astype("f") / 32768
    ref = float(np.percentile(_level(x), 90))
    tracks, _ = _tracks(x, ref)
    freq, period, _, power = tracks[:4]
    reliable = (period > 0.64) & (power > ref * 0.015) & (freq > 85) & (freq < 450)
    pts = (np.arange(len(period)) * ANALYSIS_HOP + 0.5 * WIN) / HOP
    for j, i in enumerate(accents):
        mid, mark = i
        keep = np.flatnonzero(reliable)
        a = keep[(pts[keep] < mid) & (pts[keep] >= mid - 40)][-9:]
        b = keep[(pts[keep] >= mid) & (pts[keep] < mid + 40)][:9]
        if min(len(a), len(b)) < 3:
            continue
        jump = 12 * np.log2(np.median(freq[b]) / np.median(freq[a]))
        gain = 10 * np.log10(np.median(power[b]) / np.median(power[a]))
        values["offsets"].append([j, mark, abs(float(jump)), abs(float(gain))])
    db = 10 * np.log10(np.maximum(1e-9, np.mean(x.reshape(-1, HOP) ** 2, axis=1)))
    db -= np.percentile(db, 90)
    for i, j in cuts:
        # Verify quiet regions directly on unedited audio in the baseline.
        values["omitted_db"].append(float(np.max(db[i:j])))
    return values


def compare(data):
    results = {}
    for a, b in PAIRS:
        first = data[a]
        second = data[b]
        u = []
        v = []
        for x, y in zip(first, second, strict=True):
            old = {j: [p, g] for j, _, p, g in x["offsets"]}
            new = {j: [p, g] for j, _, p, g in y["offsets"]}
            shared = sorted(old.keys() & new.keys())
            if not shared:
                continue
            u.append(np.mean([old[j] for j in shared], 0))
            v.append(np.mean([new[j] for j in shared], 0))
        results[f"{a}_to_{b}"] = {
            "matched_turns": len(u),
            "jump_st": audit.interval(*([row[0] for row in arm] for arm in (u, v))),
            "jump_db": audit.interval(*([row[1] for row in arm] for arm in (u, v))),
        }
    return results


def run(a):
    source = json.loads(a.fit.read_text(encoding="utf-8"))
    weights, key = load_weights(a.weights, source)
    render = audit.render
    report = audit.report
    mode = "plain"

    def traced(voice, group, style, text, rate):
        voice.lift = True
        old = voice.synth._condition
        note = mel_stream.letters
        stretch = mel_stream.stretch
        state = {}
        accents = []
        cuts = []

        def mark(t, *args):
            state["plain"] = t.replace("+", "")
            return note(t, *args)

        def clock(d):
            state["d"] = d
            return stretch(d)

        def apply_model(t, s, stop):
            out = old(t, s, stop)
            n, c, z, *rest = out
            cfg = voice.synth.settings
            if (
                rest
                or cfg.get("marked")
                or cfg.get("explicit")
                or cfg.get("entering")
                or cfg.get("following")
                or cfg.get("cue")
                or cfg.get("links") is not None
            ):
                return out
            p = voice.dialogue.estimate(c)
            rows, db = sample(
                voice.boundaries, s, state["plain"], state["d"], z, p, weights
            )
            skipped, locations, f, q, mapping = edits(rows, db, p)
            if mode == "plain":
                cuts.extend(skipped)
                accents.extend(locations)
                return out
            if mode == "reset" and (f.any() or q.any()):
                c, z = project(voice.dialogue, p, f, q, c, z, limit=1.2)
            if mapping is not None:
                accents.extend(
                    (int(mapping.searchsorted(k)), tag) for k, tag in locations
                )
                return n, c, z, None, None, mapping
            accents.extend(locations)
            return n, c, z

        with (
            patch.object(mel_stream, "letters", mark),
            patch.object(mel_stream, "stretch", clock),
            patch.object(voice.synth, "_condition", apply_model),
        ):
            y, info = render(voice, group, style, text, rate)
        return y, {**info, **estimate_effect(y, cuts, accents)}

    from contextlib import contextmanager

    @contextmanager
    def scope(voice, trial):
        nonlocal mode
        mode = trial
        try:
            yield
        finally:
            mode = "plain"

    def check(data, **kw):
        records = data["records"]
        if (
            data["header"]["source"] != source["source"]
            or data["header"]["boundaries"] != source["boundaries"]
        ):
            raise ValueError("wrong cl15 model or boundary ranker")
        for i, (group, *_) in enumerate(board()):
            row = {k: rows[i] for k, rows in records.items()}
            if group == "other" and len({v["hash"] for v in row.values()}) != 1:
                raise ValueError("unexpected control change")
            if row["timing"]["duration"] != row["reset"]["duration"]:
                raise ValueError("inconsistent pause edits")
            if bool(row["plain"]["omitted_db"]) != (
                row["timing"]["hash"] != row["plain"]["hash"]
            ):
                raise ValueError("pause mapped to another take")
        result = report(data, **kw)
        result["joins"] = compare(records)
        removed = [x for row in records["plain"] for x in row["omitted_db"]]
        result["omitted"] = {
            "turns": sum(bool(row["omitted_db"]) for row in records["plain"]),
            "gaps": len(removed),
            "peak_relative_to_90_db": round(float(max(removed)), 5)
            if removed
            else None,
            "above_minus_30": sum(x > -30 for x in removed),
        }
        return result

    with patch.object(audit, "render", traced), patch.object(audit, "report", check):
        audit.run(
            a,
            prompts=list(board()),
            expected=SIGNATURE,
            modes=MODES,
            pairs=PAIRS,
            scope=scope,
            tint=True,
            contacts=True,
            fingerprint={
                "gaps": list(MODES),
                "weights": key,
                "lift": hashlib.sha256(mel_lift.WEIGHTS.tobytes()).hexdigest(),
            },
        )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", type=Path, default=Path(".local/models"))
    p.add_argument("--asr", type=Path, default=Path(".local/models"))
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--audio", action="store_true")
    p.add_argument("--resume", type=int, default=0)
    p.add_argument("--fit", type=Path, default=Path("reports/voice_gaps_fit.json"))
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--out", type=Path, default=Path("reports/voice_gaps.json"))
    run(p.parse_args())


if __name__ == "__main__":
    main()
