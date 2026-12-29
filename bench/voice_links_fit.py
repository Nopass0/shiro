"""Calibrate the two ends of a spoken clause without changing cl15.

Samples have three aligned tracks on the original recording's mel clock.
The references are recorded voice, one unsplit cl15 clause and a prediction
of two cl15 fragments generated independently from the text cut at a comma.
Only the compact ridge coefficients and aggregate errors leave this script.
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np

from bench.voice_clock import ROOT, digest, entries
from bench.voice_dialogue import args_for
from scripts.speech_shards import restore
from shira import mel_stream as ms
from shira.mel import delivery_code, letters
from shira.mel_emphasis import SOURCE
from shira.mel_links import WEIGHTS, features
from shira.mel_profile import STYLES
from shira.mel_sampler import DesktopVoice, interpretation

SEED = 6873931
EXAMPLES = 2000


def samples(root, report):
    for group, part, style, row in entries(
        root, json.loads(report.read_text())["shards"]
    ):
        text = row["stress"]
        if row["alignment"] < 0.72 or row["cer"] > 0.04 or not 21 <= len(text) <= 132:
            continue
        valid = [
            (m.start(), m.end(), m[0][0])
            for m in re.finditer(r"[.,?!] ", text)
            if min(m.start(), len(text) - m.end()) >= 10
        ]
        if not valid:
            continue
        sep = min(valid, key=lambda g: abs(len(text) / 2 - g[0]) + (g[-1] != ",") * 6)
        if style not in STYLES:
            style = "neutral"
        yield group, part, style, text, row["dur"].copy(), row["mel"].copy(), sep


def reservoir(root, report):
    rng = np.random.default_rng(SEED)
    train = []
    valid = []
    direct = []
    seen = Counter()
    for item in samples(root, report):
        group, part = item[:2]
        if group == "direct":
            direct.append(item)
            continue
        group_rows, maximum = (train, EXAMPLES) if part == "train" else (valid, 240)
        seen[part] += 1
        if len(group_rows) < maximum:
            group_rows.append(item)
        else:
            pos = int(rng.integers(0, seen[part]))
            if pos < maximum:
                group_rows[pos] = item
    rng.shuffle(train)
    rng.shuffle(valid)
    return direct + valid + train


def prediction(voice, style, text, duration, *, follow=False, enter=False):
    c = voice.profile.controls(style, interpretation(style, 0, None)[1])
    c[1] *= 0.78
    s = np.r_[c, delivery_code(style, 0.60 if style == "playful" else 1.0)][None]
    ids, h, d = letters(text, duration)
    enc = voice.synth.enc
    x, y = enc.run(None, {"ids": ids[None], "hints": h[None], "style": s})
    x, y = voice.dialogue.encode(text, s, enc, x, y)
    x, y = ms.connect(text, s, enc, x, y)
    x, y = ms.internal(text, s, enc, x, y)
    x = voice.diction.encode(text, s, enc, x)
    x = voice.word_release.encode(text, x)
    x = voice.clusters.encode(text, x)
    cond, prior = voice.synth.prior.run(None, args_for(x, d))
    cond, _ = voice.dialogue.adjust(
        text.replace("+", ""),
        d,
        cond,
        prior,
        connected=True,
        entering=enter,
        following=follow,
    )
    return voice.dialogue.estimate(cond)


def tracks(base, root, report):
    import torch

    from shira.intonation import basis, hints

    torch.set_num_threads(1)
    voice = DesktopVoice(base, threads=1)
    if voice.identity != SOURCE or not voice.clusters:
        raise ValueError("need cl15 with voice profiles")
    table = basis("cpu")
    selected = reservoir(root, report)
    print(len(selected), "candidate phrases", flush=True)
    for group, part, style, text, d, m, (left, right, mark) in selected:
        if mark != ",":
            continue
        m = restore(m)
        n = len(m)
        raw = np.pad(m, ((0, n % 2), (0, 0)), mode="edge")
        y = torch.from_numpy(raw)[None]
        truth = hints((y + 2) * 0.5, torch.ones((*y.shape[:2], 1)), table)[0].numpy()
        a = text[: left + 1]
        b = text[right:]
        da = d[: left + 1].astype("i4")
        db = d[right:].astype("i4")
        da[-1] += int(d[left + 1 : right].sum())
        sep = int(da.sum())
        if sep % 2:
            k0 = int(b.startswith("+"))
            if da[-1] > 1:
                da[-1] -= 1
                db[k0] += 1
                sep -= 1
            elif db[k0] > 1:
                da[-1] += 1
                db[k0] -= 1
                sep += 1
            else:
                continue
        if min(sep, n - sep) < 25:
            continue
        first = prediction(voice, style, a, da, follow=True)
        second = prediction(voice, style, b, db, enter=True)
        full = prediction(voice, style, text, d)
        yield (
            group,
            part,
            sep // 2,
            np.stack((truth, full, np.concatenate([first, second])), axis=1),
        )


def observation(values):
    i = np.flatnonzero((values[:, 1] > 0.12) & (values[:, 2] > -0.41))
    if len(i) < 10:
        return None
    y = values[i[:7]]
    return np.median(y[:, [0, 2]], 0) * [12.0 / np.log(2) / 4.0, 13.57]


def prepare(triples):
    store = [[], []]
    counts = Counter()
    for group, part, index, q in triples:
        direct = group == "direct"
        counts[("direct" if direct else "distilled") + "_" + part] += 1
        for side, segment in enumerate((q[:index], q[index:])):
            values = segment if side else segment[::-1]
            observations = [
                observation(track[:40]) for track in values.transpose(1, 0, 2)
            ]
            if any(v is None for v in observations):
                continue
            x = features(segment[:, 2], bool(side))
            if x is None:
                raise ValueError("feature extraction mismatch")
            row = np.r_[
                float(part == "train"),
                float(direct),
                x[0],
                np.stack(observations).flatten(),
            ]
            store[side].append(row)
    return [np.stack(s) for s in store], counts


def robust(x, y, w):
    ridge = 42 * np.eye(x.shape[1])
    ridge[0, 0] = 0.08
    output = []
    for index, level in enumerate((2.0, 3.0)):
        weights = w
        target = y[:, index]
        for _ in range(6):
            h = x.T * weights
            coef = np.linalg.solve(h @ x + ridge, h @ target)
            weights = w * np.minimum(1, level / (np.abs(x @ coef - target) + 1e-8))
        output.append(coef)
    return np.stack(output, 1)


def fit(tracks):
    store, counts = prepare(tracks)
    summary = {"source": SOURCE, "seed": SEED, "candidates_at_commas": counts}
    result = []
    for name, rows in zip(("outgoing", "incoming"), store, strict=True):
        train = rows[:, 0].astype(bool)
        w = np.where(rows[:, 1] > 0, 7.0, 1.0)
        x = rows[:, 2:-6]
        observed, whole, base = np.split(rows[:, -6:], 3, axis=1)
        truth = observed - base
        unsplit = whole - base
        target = 0.60 * truth + 0.40 * unsplit
        coef = robust(x[train], target[train], w[train])
        rounded = np.round(coef, 5)
        delta = x @ rounded
        group = {
            "train": int(train.sum()),
            "held": int((~train).sum()),
            "direct_train": int(rows[train, 1].sum()),
        }
        for marker, y in [("recorded", truth), ("whole", unsplit)]:
            group[marker] = {
                "before": np.mean(abs(y[~train]), 0).round(4).tolist(),
                "after": np.mean(abs((y - delta)[~train]), 0).round(4).tolist(),
            }
        summary[name] = group
        result.append(rounded)
    theta = np.stack(result)
    summary["weights"] = theta.tolist()
    summary["max_abs_diff_from_runtime"] = round(float(np.max(abs(theta - WEIGHTS))), 6)
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", required=True, type=Path)
    p.add_argument("--root", default=ROOT, type=Path)
    p.add_argument("--report", required=True, type=Path)
    args = p.parse_args()
    manifest = args.root / "cl15" / "report.json"
    summary = fit(tracks(args.base, args.root, manifest))
    summary["train_manifest_sha256"] = digest(manifest)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(summary["outgoing"], summary["incoming"], flush=True)


if __name__ == "__main__":
    main()
