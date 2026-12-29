"""Fit per-position corrections for close vowels and consonant clusters in cl15.

Only the frozen network is used to predict the local spectral residual.
Read pre-verified partitions from scripts.speech_shards. Never import data
from the live desktop, microphone or the listening evaluation.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import torch

from bench.voice_challenge import canonical
from bench.voice_clock import digest
from bench.voice_clusters_data import DATA
from bench.voice_diction_fit import coefficients, group, train
from scripts.speech_shards import restore, unfold
from shira.mel_clusters import VERSION, WORDS, Clusters
from shira.mel_model import load


def short_onset(row):
    """Ignore a silent lead-in assigned to a real vowel in the alignment."""
    text = row["stress"]
    if not text.startswith(("+анна ", "я откр+ыла ")):
        return row
    index = int(text[0] == "+")
    d = row["dur"].copy()
    width = int(d[index])
    if width < 13:
        return row
    # There can be a single loud frame right before a run of near silence.
    # Scan *backwards* from the aligned vowel, never across the next phoneme.
    power = 10 * np.log10(np.exp(2 * restore(row["mel"])).sum(axis=1))
    quiet = power[:width] < power.max() - 24.0
    gaps = np.flatnonzero(
        np.convolve(quiet.astype("i4"), np.ones(3, "i4"), "valid") == 3
    )
    keep = 8 if index else 6
    start = min(width - keep, int(gaps[-1] + 2) if len(gaps) else 0)
    if start < 4:
        return row
    d[index] -= start
    return {**row, "dur": d, "mel": row["mel"][start:], "length": row["length"] - start}


def examples(folder, source, *, trim=True):
    manifest = json.loads((folder / "dataset.json").read_text(encoding="utf8"))
    if manifest["data_sha256"] != digest(source) or manifest["generated"] != sum(
        len(lines) for lines in DATA.values()
    ):
        raise ValueError("requires the complete matching supplement")
    with np.load(source, allow_pickle=False) as z:
        rows = json.loads(z["manifest"].tobytes())["speech"]
    expected = {
        canonical(t): ("train" if j < 9 else "valid")
        for lines in DATA.values()
        for j, t in enumerate(lines)
    }
    if (
        len(rows) != len(expected)
        or {canonical(r["text"]): r["split"] for r in rows} != expected
    ):
        raise ValueError("changed training partition")
    by_id = {r["id"]: (r["split"], r["stress"]) for r in rows}
    seen = set()
    shortened = {}
    parts = {"train": [], "valid": []}
    for key, check in sorted(manifest["shards"].items()):
        if (
            not re.fullmatch(r"mel[0-9]{5}[.]npz", key)
            or digest(folder / key) != check["hash"]
        ):
            raise ValueError("corrupt training shard")
        for row in unfold(folder / key):
            identifier = row["id"]
            split = row["split"]
            if identifier in seen or by_id.get(identifier) != (split, row["stress"]):
                raise ValueError("duplicate or changed supplement row")
            seen.add(identifier)
            if not any(
                re.search(r"\b" + term + r"\b", row["stress"].replace("+", ""))
                for term in WORDS
            ):
                continue
            item = short_onset(row) if trim else row
            if item is not row:
                shortened[identifier] = int(row["length"] - item["length"])
            parts[split].append(item)
    if len(seen) != manifest["counts"]["kept"] or not all(parts.values()):
        raise ValueError("incomplete training shard")
    return parts, manifest, shortened


def run(args):
    if not 0 < args.steps <= 500 or not 0 < args.lr < 0.02:
        raise ValueError("invalid schedule")
    torch.set_num_threads(1)
    source = digest(args.checkpoint)
    with np.load(args.profile, allow_pickle=False) as z:
        if source != z["source"].item():
            raise ValueError("base checkpoint mismatch")
    net = load(args.checkpoint).requires_grad_(False)
    parts, manifest, shortened = examples(args.input, args.source, trim=not args.raw)
    fitting, counts = group(net, parts["train"], words=WORDS)
    held, validation = group(net, parts["valid"], words=WORDS)
    if counts.keys() != set(WORDS) or validation.keys() != set(WORDS):
        raise ValueError("missing word in a partition")
    centre, frames = coefficients(fitting)
    print("frames", frames.tolist(), flush=True)
    frames = np.clip(frames, 1, 24)
    delta, history = train(net, fitting, held, args.steps, args.lr)
    args.out.parent.mkdir(exist_ok=True, parents=True)
    np.savez(
        args.out,
        version=VERSION,
        source=source,
        words=WORDS,
        delta=delta,
        centre=centre,
        frames=frames,
    )
    if Clusters.load(args.out, source) is None:
        raise ValueError("incompatible profile")
    report = {
        "source": source,
        "version": VERSION,
        "profile": digest(args.out),
        "bytes": args.out.stat().st_size,
        "parameters": delta.size,
        "pooled_statistics": centre.size + frames.size,
        "frames": frames.tolist(),
        "notes": "Known target words in disjoint synthetic sentences. Unscaled correction with forced training alignments. Evaluate final waveforms separately.",
        "optimizer": "ShiraStep",
        "lr": args.lr,
        "steps": args.steps,
        "dataset": manifest,
        "shortened": shortened,
        "train_counts": counts,
        "valid_counts": validation,
        "history": history,
    }
    args.report.parent.mkdir(exist_ok=True, parents=True)
    args.report.write_text(
        json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2) + "\n",
        encoding="utf8",
    )
    print(report["profile"], report["bytes"], flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--profile", type=Path, default=Path("models/voice_release.npz"))
    p.add_argument(
        "--checkpoint", type=Path, default=Path("models/shiro-cl15.safetensors")
    )
    p.add_argument("--steps", type=int, default=20)
    p.add_argument("--lr", type=float, default=0.0095)
    p.add_argument("--raw", action="store_true")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--report", type=Path, required=True)
    run(p.parse_args())


if __name__ == "__main__":
    main()
