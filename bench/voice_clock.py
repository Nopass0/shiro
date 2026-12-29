"""Learn timing corrections from local Russian speech, without training the base.

The fixed graph projects text onto its hidden text representation. The cache
contains only symbol IDs, timing supervision and encoded features, never
audio or speaker embeddings. Keep it outside published assets.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from collections import Counter
from pathlib import Path

import numpy as np

from shira.mel import letters, style_target
from shira.mel_profile import STYLES, VERSION, VoiceProfile, timing_features
from shira.mel_sampler import DesktopVoice, interpretation

ROOT = Path("runs/pod")
BASE = Path("runs/mel90-base")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def entries(base, hashes):
    """Read the same disjoint text partitions and source checksums as cl15."""
    from scripts.speech_shards import unfold

    seen = set()
    assignment = {}
    for key in hashes:
        p = base / key
        if digest(p) != hashes[key]:
            raise ValueError(f"unaligned source {key}")
        group = key.split("/")[0]
        for row in unfold(p):
            name = "".join(c for c in row["stress"] if c.isalpha()).replace("ё", "е")
            part = assignment.setdefault(name, row["split"])
            style = group[4:] if group.startswith("perf") else ""
            if group == "direct":
                style = row["delivery"]
            if (name, style) in seen:
                continue
            seen.add((name, style))
            yield group, part, style or "neutral", row


def extract(source, base, cache, reference):
    expected = json.loads(reference.read_text())["shards"]
    cache.mkdir(parents=True, exist_ok=True)
    net = DesktopVoice(base, threads=1, calibrated=False)
    stored = {
        "identity": net.identity,
        "text": digest(base / "mel" / "text.onnx"),
        "shards": len(expected),
        "reference_sha256": digest(reference),
        "groups": [],
    }
    current = None
    payload = []
    total = 0
    start = time.monotonic()

    def save(group):
        nonlocal total
        hidden, ids, hints, duration, target, splits, confidence = zip(
            *payload, strict=True
        )
        lengths = [len(v) for v in ids]
        filename = cache / (group + ".npz")
        with filename.open("wb") as f:
            np.savez(
                f,
                x=np.concatenate(hidden).astype("f2"),
                ids=np.concatenate(ids).astype("u1"),
                hints=np.concatenate(hints).astype("f2"),
                old=np.concatenate(duration).astype("f"),
                y=np.concatenate(target).astype("u1"),
                lens=np.asarray(lengths, "i4"),
                valid=np.asarray([k == "valid" for k in splits], "?"),
                score=np.asarray(confidence, "f"),
            )
        stats = {
            "group": group,
            "rows": len(payload),
            "symbols": sum(lengths),
            "parts": dict(Counter(splits)),
            "bytes": filename.stat().st_size,
            "checksum": digest(filename),
        }
        stored["groups"].append(stats)
        total += sum(lengths)
        print(
            group,
            len(payload),
            sum(lengths),
            total,
            round(time.monotonic() - start, 1),
            flush=True,
        )
        payload.clear()

    for group, split, style, r in entries(source, expected):
        if current is not None and group != current:
            save(current)
        current = group
        cfg = net.synth.settings
        cfg.update(
            controls=interpretation("neutral", 0, None, style)[1],
            acting_gain=0.6 if style == "playful" else 1.0,
        )
        word, h, alignment = letters(r["stress"], r["dur"])
        x, d = net.synth.enc.run(
            None,
            {"ids": word[None], "hints": h[None], "style": net.synth.controls(style)},
        )
        if alignment.min() < 0 or alignment.max() > 255:
            raise ValueError("duration out of range")
        payload.append((x[0], word, h, d[0], alignment, split, r["alignment"]))
    if current:
        save(current)
    if len(stored["groups"]) != len({k.split("/")[0] for k in expected}):
        raise ValueError("noncontiguous group")
    (cache / "index.json").write_text(json.dumps(stored, indent=2) + "\n")


def masks(valid):
    """The development slice of direct takes is disjoint by text."""
    dev = np.arange(len(valid)) % 8 == 3
    return {"fit": ~dev & ~valid, "dev": dev & ~valid, "valid": valid}


def data_block(data, select):
    lengths = data["lens"]
    keep = np.repeat(select, lengths)
    target = data["y"][keep].astype("f")
    h = data["hints"][keep].astype("f")
    f, base = timing_features(h, data["x"][keep], data["old"][keep])
    pause = h[:, 0] == 0
    start = np.r_[0, np.cumsum(lengths[select])[:-1]]
    weight = np.clip((data["score"][select] - 0.5) * 3, 0.2, 1)
    weight = np.repeat(weight, lengths[select])
    weight *= np.where(pause, 0.6, 1)
    return f, base, target, pause, start, weight


def fit(block, decay=40.0, rounds=5):
    """Iteratively reweighted least squares with bounded timing influence."""
    f, base, y, _, _, weight = block
    target = ((y + 2) - (base + 2)) / (base + 2)
    ridge = np.eye(f.shape[1]) * decay
    theta = np.zeros(f.shape[1], dtype="f")
    for _ in range(rounds):
        error = target - f @ theta
        score = weight * np.minimum(1, 0.33 / (1e-5 + np.abs(error)))
        weighted = f * score[:, None]
        theta = np.linalg.solve(f.T @ weighted + ridge, weighted.T @ target).astype("f")
    return theta


def timing_stats(block, theta, strength):
    f, base, y, pause, start, _ = block
    delta = np.clip(f @ theta, -0.24, 0.30) * strength
    lengths = np.diff(np.r_[start, len(base)])
    delta[np.repeat(lengths, lengths) < 14] = 0
    base = np.clip(base, 2 * (~pause), 64)
    result = np.clip(base + (base + 2) * delta, 2 * (~pause), 64)
    words = np.unique(np.r_[start, np.flatnonzero(pause) + 1])
    words = words[words < len(base)]
    diff = result - y
    return {
        name: round(float(np.abs(values).mean()), 4)
        for name, values in {
            "mae_frame": diff,
            "letters": diff[~pause],
            "spaces_and_punctuation": diff[pause],
            "word_sum": np.add.reduceat(diff, words),
            "utterance_sum": np.add.reduceat(diff, start),
        }.items()
        if len(values)
    }


def direct_takes(source, reference):
    """Verify the exact direct-take partition before fitting any offsets."""
    from scripts.speech_shards import restore

    shards = json.loads(reference.read_text())["shards"]
    direct = {k: v for k, v in shards.items() if k.startswith("direct/")}
    if list(shards)[: len(direct)] != list(direct):
        raise ValueError("direct presentations must be partitioned first")
    seen = set()
    for _, split, style, row in entries(source, direct):
        key = "".join(c for c in row["stress"] if c.isalpha()).replace("ё", "е")
        if key in seen:
            raise ValueError("direct text duplicated across styles")
        seen.add(key)
        ids, h, d = letters(row["stress"], row["dur"])
        yield split, style, row["stress"], ids, h, d, restore(row["mel"])


def anchors(source, reference, direct):
    """Estimate one robust target per observed style from the fitting split."""
    by_style = {}
    select = masks(direct["valid"])["fit"]
    rows = 0
    for j, (split, style, _, ids, h, _, mel) in enumerate(
        direct_takes(source, reference)
    ):
        if (split == "valid") != direct["valid"][j] or len(ids) != direct["lens"][j]:
            raise ValueError("unmatched direct split")
        rows += 1
        if select[j]:
            by_style.setdefault(style, []).append(style_target(mel, h))
    if rows != len(select):
        raise ValueError("incomplete direct cache")
    return {k: np.median(v, axis=0) for k, v in by_style.items()}


def calibrate(table, blend):
    """Shrink style-wise medians toward the existing desktop style controls."""
    offsets = []
    for kind in STYLES:
        base = interpretation("neutral", 0, None, kind)[1]
        # No direct performances for this style. Transfer a fraction of its
        # old offset from neutral so every style retains a separate control.
        goal = table.get(kind, table["neutral"] + base * 0.60)
        offsets.append(np.asarray(blend, "f") * (goal - base))
    return np.stack(offsets)


def save(path, profile):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as f:
        np.savez(
            f,
            version=VERSION,
            source=profile.source,
            styles=STYLES,
            offsets=profile.offsets,
            clock=profile.clock,
            influence=profile.influence,
            level=profile.level,
        )


def train(args):
    index = json.loads((args.cache / "index.json").read_text())
    if index["reference_sha256"] != digest(args.reference):
        raise ValueError("wrong source set")
    if index["text"] != digest(args.base / "mel" / "text.onnx"):
        raise ValueError("wrong text graph")
    record = next(x for x in index["groups"] if x["group"] == "direct")
    path = args.cache / "direct.npz"
    if record["checksum"] != digest(path):
        raise ValueError("wrong encoded direct data")
    with np.load(path, allow_pickle=False) as rows:
        direct = dict(rows)
    splits = masks(direct["valid"])
    samples = {k: data_block(direct, v) for k, v in splits.items()}
    theta = fit(samples["fit"])
    table = anchors(args.source, args.reference, direct)
    profile = VoiceProfile(
        index["identity"],
        calibrate(table, args.blend),
        theta,
        args.strength,
        args.level,
    )
    save(args.weights, profile)
    report = {
        "scope": "Frozen cl15 text graph. Fit direct supervision only. Development timing and delivery variants chosen before the final voice challenge. No audio in the profile.",
        "timing": "Continuous per-symbol frame counts at default speed, before cumulative rounding and punctuation compression. A frame is 256 samples at 24 kHz. Fewer than 14 symbols bypass the correction.",
        "regularizer": 40,
        "iterations": 5,
        "blend": args.blend,
        "strength": profile.influence,
        "level": profile.level,
        "features": len(theta),
        "direct_reference": index["reference_sha256"],
        "direct_source": json.loads(args.reference.read_text())["shards"][
            "direct/mel00000.npz"
        ],
        "checkpoint": profile.source,
        "text_sha256": index["text"],
        "weights_sha256": digest(args.weights),
        "weights_bytes": args.weights.stat().st_size,
        "cached_shards": index["shards"],
        "cached_examples": sum(a["rows"] for a in index["groups"]),
        "cached_symbols": sum(a["symbols"] for a in index["groups"]),
        "anchors": {k: v.round(5).tolist() for k, v in table.items()},
        "partitions": {
            k: {
                "rows": int(splits[k].sum()),
                "symbols": len(sample[1]),
                "original": timing_stats(sample, theta, 0.0),
                "adapted": timing_stats(sample, theta, profile.influence),
                "full": timing_stats(sample, theta, 1.0),
            }
            for k, sample in samples.items()
        },
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(report["weights_sha256"], report["weights_bytes"], flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, default=ROOT)
    p.add_argument("--base", type=Path, default=BASE)
    p.add_argument("--reference", type=Path, default=ROOT / "cl15" / "report.json")
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--extract", action="store_true")
    p.add_argument("--weights", type=Path)
    p.add_argument("--report", type=Path)
    p.add_argument("--blend", nargs=4, type=float, default=[0.22, 0.58, 0.42, 0.2])
    p.add_argument("--strength", type=float, default=0.5)
    p.add_argument("--level", type=float, default=0.69)
    args = p.parse_args()
    if bool(args.report) != bool(args.weights):
        p.error("--report and --weights must both be supplied for training")
    if not args.extract and not args.weights:
        p.error("specify --extract or --weights and --report")
    if args.extract:
        extract(args.source, args.base, args.cache, args.reference)
    if args.weights:
        train(args)


if __name__ == "__main__":
    main()
