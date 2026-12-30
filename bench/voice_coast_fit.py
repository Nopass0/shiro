"""Distill internal word boundaries from aligned cl15 training utterances.

The input ends at a full stop, exclamation or question mark. The target
is the same prefix with its original continuation, including a short
acoustic interval checked against the energy in the original synthetic
speech. The offline cache includes short texts to verify partition identity.
Only parameter matrices and biases go into the trial model.
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from bench.voice_challenge import canonical
from bench.voice_clock import ROOT, digest, entries
from shira.mel import delivery_code, letters
from shira.mel_emphasis import SOURCE
from shira.mel_final import VOWELS
from shira.mel_profile import STYLES, VoiceProfile
from shira.mel_sampler import interpretation

SEED = 516207
TAIL = 7
D = 256
BASE = Path("models/shiro-cl15.safetensors")
RULE = re.compile(r"(?<= )([а-яё+]+)([ ,.!?:])")


def endings(text, d):
    """Yield internal word ends followed by space or a comma and space."""
    for m in RULE.finditer(text):
        word, mark = m[1], m[2]
        plain = word.replace("+", "")
        if (
            not 3 <= len(plain) <= 14
            or word.count("+") + word.count("ё") != 1
            or m.start() < 6
            or not text[m.start() - 2].isalpha()
            or mark not in (" ", ",")
            or len(text[: m.end()]) > 112
            or sum(x in VOWELS for x in plain) < 2
            or word[-1] == "ё"
            or word[-2] == "+"
        ):
            continue
        first = m.start(2)
        last = first + 1
        if mark == "," and text[last : last + 1] == " ":
            last += 1
        if last >= len(text) - 3 or text[last] in " .!?,:":
            continue
        gap = int(np.sum(d[first:last]))
        if gap < 6 or gap > 57 or d[first - 1] == 0:
            continue
        yield first, word, mark, gap


def extract(text, d, mel):
    """Measure energy relative to this recording on its alignment clock."""
    from scripts.speech_shards import restore

    p = 10 * np.log10(np.exp(2 * restore(mel)).sum(1))
    p -= np.percentile(p, 90)
    frame = np.cumsum(d)
    for j, word, mark, gap in endings(text, d):
        k = frame[j - 1]
        # Guard a short, low-energy window. Word and space boundaries have
        # alignment jitter, so don't treat the very last frame as a vowel.
        head = p[max(0, k - 13) : k + 1]
        inner = p[k + 1 : k + gap - 1]
        if len(head) < 9 or len(inner) < 4 or np.mean(inner < -25) < 0.50:
            continue
        quiet = inner < -31
        changes = np.flatnonzero(np.diff(np.r_[False, quiet, False])).reshape(-1, 2)
        if len(changes) < 1 or np.max(changes[:, 1] - changes[:, 0]) < 3:
            continue
        late = head[-9:]
        power = 10 * np.log10(np.maximum(1e-7, np.mean(np.power(10, late / 10))))
        prefix = text[:j]
        plain = word.replace("+", "")
        if word[-1] in VOWELS:
            if np.sum(late > -21) < 3 or power < -18:
                continue
            tag = "pair" if plain[-2] in VOWELS else "vowel"
        else:
            if np.max(head) < -19:
                continue
            tag = "stop"
        yield j, prefix, word, tag, mark, gap, float(power)


def dataset(root, observe=None):
    parts = defaultdict(list)
    rng = np.random.default_rng(SEED)
    seen = set()
    for group, part, style, row in entries(
        root, json.loads((root / "cl15/report.json").read_text())["shards"]
    ):
        if group == "direct" or row["alignment"] < 0.72 or row["cer"] > 0.04:
            continue
        text = row["stress"]
        for k, prefix, word, tag, mark, gap, volume in extract(
            text, row["dur"], row["mel"]
        ):
            key = canonical(prefix)
            if key in seen:
                continue
            seen.add(key)
            # Partition after deduplication. Never assign the same prefix to
            # both sides regardless of style, punctuation or acoustic role.
            name = style if style in STYLES else "neutral"
            ending = rng.choice([".", "?", "!"], p=(0.58, 0.24, 0.18))
            short = prefix + ending
            _, _, target = letters(short, np.r_[row["dur"][:k], min(13, max(7, gap))])
            compact = target[-TAIL:]
            if len(compact) < TAIL or np.max(compact) > 30 or np.min(compact) < 0:
                continue
            token = word.replace("+", "")
            if observe is not None:
                observe(short, part, row, k, gap, compact)
            parts[part].append(
                (short, text, name, token, tag, mark, gap, volume, compact)
            )
    return parts


def encode(net, profile, examples):
    """Batch full and reduced texts under the exact same voice controls."""
    import torch

    batch_size = len(examples)
    total = batch_size * 2
    m = max(len(s[1]) for s in examples)
    ids = np.zeros((total, m), "i8")
    hints = np.zeros((total, m, 12), "f")
    valid = np.zeros((total, m, 1), "f")
    ctrl = np.zeros((total, 10), "f")
    length = np.zeros(total, "i4")
    for i, (short, text, style, *_) in enumerate(examples):
        c = profile.controls(style, interpretation(style, 0, None)[1])
        c[1] *= 0.78
        control = np.r_[c, delivery_code(style, 0.60 if style == "playful" else 1.0)]
        for j, s in ((i, short), (i + batch_size, text)):
            t, h = letters(s)
            n = len(t)
            ids[j, :n], hints[j, :n] = t, h
            valid[j, :n] = 1
            ctrl[j] = control
            length[j] = n
    enc, t = net.encode(*map(torch.from_numpy, (ids, hints, ctrl, valid)))
    x = enc.numpy()
    y = t.numpy()
    curves = []
    for i, (short, text, style, word, tag, mark, gap, volume, target) in enumerate(
        examples
    ):
        n = length[i]
        j = i + batch_size
        z = length[j]
        if n > z or n < TAIL:
            raise ValueError("bad prefix")
        trim = slice(n - TAIL, n)
        prior = profile.timing(hints[i, :n], x[i : i + 1, :n], y[i, :n]).reshape(-1)[
            trim
        ]
        teacher = profile.timing(hints[j, :z], x[j : j + 1, :z], y[j, :z]).reshape(-1)[
            trim
        ]
        strength = np.r_[np.clip(np.arange(-TAIL + 1, 0) + len(word) + 1, 0, 1), 1.0]
        curves.append(
            (
                ids[i, trim].copy(),
                hints[i, trim].copy(),
                x[i, trim].copy(),
                x[j, trim].copy(),
                prior.copy(),
                teacher.copy(),
                target,
                strength,
                tag,
                mark,
                volume,
                short,
                word,
            )
        )
    return curves


KEYS = (
    "ids",
    "hints",
    "student",
    "target",
    "d",
    "teacher_d",
    "observed",
    "active",
    "kind",
    "mark",
    "db",
    "short",
    "word",
)


def collect(a):
    import torch

    from shira.mel_model import load

    torch.set_num_threads(1)
    torch.manual_seed(SEED)
    if digest(a.model) != SOURCE:
        raise ValueError("requires the original cl15")
    net = load(a.model).requires_grad_(False)
    profile = VoiceProfile.load(a.base / "voice_profile.npz", SOURCE)
    if profile is None:
        raise ValueError("requires the original calibration")
    parts = dataset(a.root)
    result = []
    source = []
    for split in ("train", "valid"):
        items = parts[split]
        items.sort(key=lambda x: len(x[1]))
        print(split, len(items), Counter((r[4], r[5]) for r in items), flush=True)
        for i in range(0, len(items), 24):
            part = items[i : i + 24]
            result.extend(encode(net, profile, part))
            source.extend([split] * len(part))
            if i % 504 == 0:
                print(split, i, flush=True)
    data = {}
    for key, values in zip(KEYS, zip(*result, strict=True), strict=True):
        col = np.stack(values)
        if key in ("student", "target"):
            col = col.astype("f2")
        if key in ("d", "teacher_d", "db", "active"):
            col = col.astype("f")
        data[key] = col
    data.update(
        split=np.array(source),
        source=SOURCE,
        manifest=digest(a.root / "cl15/report.json"),
        profile=digest(a.base / "voice_profile.npz"),
    )
    a.cache.parent.mkdir(exist_ok=True, parents=True)
    np.savez(a.cache, **data)
    print("data", len(source), a.cache.stat().st_size, digest(a.cache), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=BASE)
    parser.add_argument("--base", type=Path, default=Path("models"))
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--collect", action="store_true")
    args = parser.parse_args()
    if args.collect:
        collect(args)


if __name__ == "__main__":
    main()
