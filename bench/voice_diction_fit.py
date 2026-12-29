"""Learn spelling-specific acoustic corrections through the frozen cl15 prior.

Uses a very small, private supplement made with bench.voice_diction_data and
scripts.speech_shards. Neither audio nor time-series features are published.
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from bench.voice_clock import digest
from scripts.speech_shards import restore, unfold
from shira.mel import letters, stretch, style_target
from shira.mel_diction import VERSION, WORDS, Diction
from shira.mel_model import load
from shira.optim import ShiraStep


def group(net, rows, *, words=WORDS):
    """Align one complete Russian word in each utterance, retaining context."""
    pattern = re.compile(r"\b(?:" + "|".join(re.escape(w) for w in words) + r")\b")
    edges = np.r_[0, np.cumsum([len(w) for w in words])]
    width = max(len(r["stress"]) for r in rows)
    n = len(rows)
    length = 2 * ((max(int(r["length"]) for r in rows) + 1) // 2)
    ids = torch.zeros(n, width, dtype=torch.long)
    hints = torch.zeros(n, width, 12)
    styles = torch.zeros(n, 10)
    valid = torch.zeros(n, width, 1)
    ix = torch.zeros(n, length, dtype=torch.long)
    phase = torch.zeros(n, length, 8)
    mask = torch.zeros(n, length, 1)
    cut = torch.zeros(n, length, 1)
    y = torch.zeros(n, length, 100)
    address = torch.zeros(n, width, dtype=torch.long)
    spans = torch.zeros(n, int(edges[-1]) + 1)
    counts = Counter()
    for k, r in enumerate(rows):
        text = r["stress"]
        plain = text.replace("+", "")
        matches = list(pattern.finditer(plain))
        if len(matches) != 1:
            raise ValueError("expected exactly one target term")
        match = matches[0]
        a, b = match.span()
        j = words.index(match[0])
        counts[match[0]] += 1
        key, h, d = letters(text, r["dur"])
        mel = restore(r["mel"])
        t = len(key)
        s = len(mel)
        ids[k, :t] = torch.from_numpy(key)
        hints[k, :t] = torch.from_numpy(h)
        styles[k, :4] = torch.from_numpy(style_target(mel, h))
        valid[k, :t] = 1
        mask[k, :s] = 1
        i, p = stretch(d)
        ix[k, :s] = torch.from_numpy(i)
        phase[k, :s] = torch.from_numpy(p)
        left = max(0, int(d[:a].sum()) - 6)
        right = min(s, int(d[:b].sum()) + 2)
        cut[k, left:right] = 1
        y[k, :s] = torch.from_numpy((mel + 2) * 0.5)
        index = torch.arange(edges[j] + 1, edges[j + 1] + 1)
        address[k, a:b] = index
        spans[k, index] = torch.from_numpy(d[a:b]).float()
    x, _ = net.encode(ids, hints, styles, valid)
    return (x, ix, phase, mask, cut, y, address, spans), dict(counts)


def smooth(y):
    """Suppress pitch-sensitive variation across a 9-bin neighbourhood."""
    return F.avg_pool1d(y.reshape(-1, 1, 100), 9, stride=1, padding=4).reshape(y.shape)


def power(y):
    return torch.logsumexp(4 * y - 4, -1, keepdim=True)


def objective(net, delta, data):
    x, ix, phase, mask, cut, y, address, _ = data
    predicted = x + F.pad(delta, (0, 0, 1, 0))[address]
    _, guess = net.condition(predicted, ix, phase, mask)
    raw = guess.reshape_as(y)
    weights = cut + 0.13 * (mask - cut)
    den = weights.sum()
    value = (weights * (raw - y).abs()).sum() / (den * 100)
    shape = (weights * (smooth(raw) - smooth(y)).abs()).sum() / (den * 100)
    level = (
        weights * F.smooth_l1_loss(power(raw), power(y), reduction="none")
    ).sum() / den
    loss = value + 0.68 * shape + 0.054 * level + 0.21 * delta.square().mean()
    mae = (cut * (raw - y).abs()).sum() / (cut.sum() * 100)
    return loss, mae * 2, shape * 2, level


def measures(terms):
    return {
        key: round(float(value.detach()), 6)
        for key, value in zip(
            ("objective", "local_mae", "smoothed_mae", "power_huber"),
            terms,
            strict=True,
        )
    }


def coefficients(data):
    """A centre per written position pooled over all training contexts."""
    x, *_, address, spans = data
    centre = np.stack(
        [x[address == j].mean(0).numpy() for j in range(1, spans.shape[1])]
    )
    frames = np.stack([np.median(values[values > 0]) for values in spans.numpy().T[1:]])
    return centre, frames.astype("f")


def train(net, train_data, valid_data, steps, lr):
    delta = torch.nn.Parameter(torch.zeros(train_data[-1].shape[1] - 1, 256))
    optimizer = ShiraStep([delta], lr=lr, cap=0.7)
    history = []
    for step in range(steps + 1):
        values = objective(net, delta, train_data)
        if step % 5 == 0 or step == steps:
            with torch.no_grad():
                valid = objective(net, delta, valid_data)
                row = {
                    "step": step,
                    "train": measures(values),
                    "valid": measures(valid),
                }
                history.append(row)
                print(row, flush=True)
        if step < steps:
            optimizer.zero_grad(set_to_none=True)
            values[0].backward()
            optimizer.step()
    return delta.detach().numpy(), history


def run(args):
    if not 0 < args.steps <= 500 or not 0 < args.lr < 0.02:
        raise ValueError("invalid schedule")
    torch.set_num_threads(1)
    source = digest(args.checkpoint)
    with np.load(args.profile, allow_pickle=False) as z:
        if source != z["source"].item():
            raise ValueError("base checkpoint mismatch")
    net = load(args.checkpoint).requires_grad_(False)
    manifest = json.loads((args.input / "dataset.json").read_text(encoding="utf8"))
    parts = {"train": [], "valid": []}
    seen = set()
    ignored = []
    for key, identity in manifest["shards"].items():
        if (
            not re.fullmatch("mel[0-9]{5}[.]npz", key)
            or digest(args.input / key) != identity["hash"]
        ):
            raise ValueError("corrupt training archive")
        for row in unfold(args.input / key):
            term = row["stress"].replace("+", "")
            if term in seen:
                raise ValueError("duplicate training utterance")
            seen.add(term)
            if not any(re.search(r"\b" + name + r"\b", term) for name in WORDS):
                ignored.append(row["id"])
                continue
            parts[row["split"]].append(row)
    if not all(parts.values()):
        raise ValueError("missing train or validation partition")
    train_data, train_counts = group(net, parts["train"])
    valid_data, valid_counts = group(net, parts["valid"])
    if train_counts.keys() != set(WORDS):
        raise ValueError("no training frames for at least one target")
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
    if Diction.load(args.out, source) is None:
        raise ValueError("unusable profile")
    report = {
        "source": source,
        "version": VERSION,
        "profile": digest(args.out),
        "bytes": args.out.stat().st_size,
        "parameters": delta.size,
        "pooled_statistics": centre.size + frames.size,
        "frames": frames.tolist(),
        "notes": "Unscaled learned residual on the frozen prior with forced alignments. Validation phrases share the target word with training, but no full texts. Separate PCM checks are required for the shipped clock and style controls.",
        "optimizer": "ShiraStep",
        "lr": args.lr,
        "steps": args.steps,
        "dataset": manifest,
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
    p.add_argument("--profile", type=Path, default=Path("models/voice_profile.npz"))
    p.add_argument(
        "--checkpoint", type=Path, default=Path("models/shiro-cl15.safetensors")
    )
    p.add_argument("--out", type=Path, default=Path("models/voice_diction.npz"))
    p.add_argument(
        "--report", type=Path, default=Path("reports/voice_diction_fit.json")
    )
    p.add_argument("--steps", type=int, default=50)
    p.add_argument("--lr", type=float, default=0.006)
    run(p.parse_args())


if __name__ == "__main__":
    main()
