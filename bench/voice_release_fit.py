"""Fit utterance-final pronunciation offsets and the Ши́ро name profile.

The current name is rare in generated Russian speech. Reuse a small, audited
set of name pronunciations from the original synthetic training partition.
No waveform or per-frame contours are exported.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import torch

from bench.voice_challenge import canonical
from bench.voice_clock import ROOT, digest
from bench.voice_diction_fit import coefficients, group, train
from scripts.speech_shards import unfold
from shira.mel_model import load
from shira.mel_release import VERSION, WORDS, Release

# Chosen by listening to aligned *training* rows. The ASR gate on the new
# prompts often writes a final а instead, even for plausible speech.
NAME_IDS = frozenset(
    (
        "e07a77a1a12c88495b07",
        "af5590fbafd82b6b08a2",
        "8ddba8b7ee74a24472c8",
        "5ac05eeb835986058700",
        "420c5d643bec43344e8f",
        "1f37cc8dcc66a35f62fc",
        "f7d30e71229aae17421e",
        "9692f7263af3bfa98ced",
        "b8476bbcecdd976c3f58",
        "207a820e51803930ff8f",
    )
)


def examples(folder, source, reference):
    manifest = json.loads((folder / "dataset.json").read_text(encoding="utf8"))
    parts = {"train": [], "valid": []}
    seen, chosen = set(), set()
    ignored = []

    def add(row):
        phrase = canonical(row["stress"])
        if phrase in seen:
            raise ValueError("duplicate training utterance")
        seen.add(phrase)
        parts[row["split"]].append(row)

    for key, item in sorted(manifest["shards"].items()):
        if (
            not re.fullmatch(r"mel[0-9]{5}[.]npz", key)
            or digest(folder / key) != item["hash"]
        ):
            raise ValueError("corrupt training archive")
        for row in unfold(folder / key):
            if re.search(r"\bш\+иро\b", row["stress"]):
                ignored.append(row["id"])
            else:
                add(row)
    baseline = json.loads(reference.read_text(encoding="utf8"))["shards"]
    for key, identity in baseline.items():
        if not re.fullmatch(r"(?:names|turns)/mel[0-9]{5}[.]npz", key):
            continue
        if digest(source / key) != identity:
            raise ValueError("corrupt name training archive")
        for row in unfold(source / key):
            if not re.search(r"\bш\+иро\b", row["stress"]):
                continue
            if row["split"] == "train" and row["id"] in NAME_IDS:
                chosen.add(row["id"])
                add(row)
            elif row["split"] == "valid" and row["alignment"] >= 0.78:
                add(row)
    if chosen != NAME_IDS:
        raise ValueError("missing audited name examples")
    if not all(parts.values()):
        raise ValueError("missing train or validation partition")
    return parts, manifest, ignored


def run(args):
    if not 0 < args.steps <= 500 or not 0 < args.lr < 0.02:
        raise ValueError("invalid schedule")
    torch.set_num_threads(1)
    source = digest(args.checkpoint)
    with np.load(args.profile, allow_pickle=False) as z:
        if source != z["source"].item():
            raise ValueError("base checkpoint mismatch")
    net = load(args.checkpoint).requires_grad_(False)
    parts, manifest, ignored = examples(args.input, args.source, args.reference)
    train_data, train_counts = group(net, parts["train"], words=WORDS)
    valid_data, valid_counts = group(net, parts["valid"], words=WORDS)
    if train_counts.keys() != set(WORDS) or valid_counts.keys() != set(WORDS):
        raise ValueError("missing target in train or validation partition")
    centre, frames = coefficients(train_data)
    delta, history = train(net, train_data, valid_data, args.steps, args.lr)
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
    if Release.load(args.out, source) is None:
        raise ValueError("unusable profile")
    report = {
        "source": source,
        "version": VERSION,
        "profile": digest(args.out),
        "bytes": args.out.stat().st_size,
        "parameters": delta.size,
        "pooled_statistics": centre.size + frames.size,
        "frames": frames.tolist(),
        "notes": "Unscaled correction in cl15 with forced alignments. Validation has different full prompts, but the same words. The name uses a selected subset of the existing synthetic cl15 training corpus. Validation for the name therefore does not measure novelty for the base model. See the PCM report for unseen phrases.",
        "optimizer": "ShiraStep",
        "lr": args.lr,
        "steps": args.steps,
        "dataset": manifest,
        "baseline_manifest": digest(args.reference),
        "train_counts": train_counts,
        "valid_counts": valid_counts,
        "ignored": ignored,
        "history": history,
    }
    args.report.parent.mkdir(exist_ok=True, parents=True)
    args.report.write_text(
        json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2) + "\n",
        encoding="utf8",
    )
    print(report["profile"], report["bytes"])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--profile", type=Path, default=Path("models/voice_diction.npz"))
    p.add_argument("--source", type=Path, default=ROOT)
    p.add_argument("--reference", type=Path, default=ROOT / "cl15/report.json")
    p.add_argument(
        "--checkpoint", type=Path, default=Path("models/shiro-cl15.safetensors")
    )
    p.add_argument("--out", type=Path, default=Path("models/voice_release.npz"))
    p.add_argument(
        "--report", type=Path, default=Path("reports/voice_release_fit.json")
    )
    p.add_argument("--steps", type=int, default=20)
    p.add_argument("--lr", type=float, default=0.005)
    run(p.parse_args())


if __name__ == "__main__":
    main()
