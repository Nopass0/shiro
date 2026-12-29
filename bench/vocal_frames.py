"""Training/evaluation views of real recordings. Never load eval features for fitting."""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from scripts.get_noise import NAMES
from scripts.get_noise import ROOT as NOISE
from scripts.get_vocal import FOLDER, GRAPH, SHA, sha
from shira.events import features

# 0..5 VocalSound, 6..14 ESC-10 (sneeze shared), 15 speech, 16 other/noise
ESC = np.array([6, 7, 8, 9, 10, 4, 11, 12, 13, 14, 15], dtype="i4")
SPEECH = 15
OTHER = 16
STORES = Path("data/cache/ambient.npz")


@dataclass
class Part:
    clips: np.ndarray
    labels: np.ndarray
    mean: np.ndarray
    peak: np.ndarray
    starts: np.ndarray
    count: np.ndarray
    samples: np.ndarray
    energy: np.ndarray
    source: np.ndarray
    subject: np.ndarray

    def frames(self):
        return np.repeat(self.labels, self.count)


def base(x):
    return features(x[:, :521], x[:, 521:])


def encode(x):
    return np.concatenate(
        [base(block) for block in np.array_split(x, 1 + len(x) // 2048)]
    )


class Data:
    def __init__(self, blocks=0, folder=FOLDER):
        self.folder = folder
        self.pilot = blocks > 0
        if not blocks:
            manifest = json.loads((folder / "verified.json").read_text())
            if manifest["source"] != SHA or manifest["network"] != GRAPH:
                raise ValueError("expected verified archive")
            blocks = len(manifest["ranges"])
        self.files = []
        people = {}
        groups = Counter()
        self.distribution = Counter()
        self.rates = Counter()
        for block in range(blocks):
            f = folder / f"part{block:03d}.npz"
            if not self.pilot:
                entry = manifest["ranges"][block]
                if sha(f.read_bytes()) != entry["features"]:
                    raise ValueError("broken cache")
            with np.load(f, allow_pickle=False) as z:
                table = z["meta"]
                digest = [bytes(x) for x in z["identity"]]
                if len(digest) != len(table):
                    raise ValueError("missing audio")
            for split, cat, speaker, count, rate in table:
                if people.setdefault(int(speaker), int(split)) != split:
                    raise ValueError("cross-split speaker")
                self.distribution[int(split)] += 1
                self.rates[int(rate)] += 1
            groups.update(digest)
            self.files.append((f, table, digest))
        self.speakers = Counter(people.values())
        # Remove all copies, even if every copy was marked training.
        self.deny = {k for k, n in groups.items() if n > 1}
        self.duplicate = sum(groups[k] for k in self.deny)

    def view(self, split, noise=True):
        if split not in (0, 1, 2) or (self.pilot and split == 2):
            raise ValueError("held-out data withheld from pilot")
        arrays, groups = [], []
        for path, table, digest in self.files:
            j = table[:, 0] == split
            if not j.any():
                continue
            with np.load(path, allow_pickle=False) as z:
                x = z["data"]
            lengths = table[:, 3]
            start = lengths.cumsum() - lengths
            for i in np.flatnonzero(j):
                row = x[start[i] : start[i] + lengths[i]]
                if digest[i] in self.deny or row[:, 0].max() <= -8.0:
                    continue
                arrays.append(row)
                groups.append((table[i, 1], 0, table[i, 2]))
        with np.load(STORES, allow_pickle=False) as z:
            subset = np.maximum(0, z["fold"] - 3) == split
            y = z["y"][subset]
            h = z["h"][subset]
            source = z["target"][subset]
            for i, c in enumerate(source):
                # Original ambient.npz stores all windows without energies.
                # Blank and weak windows receive less weight in training.
                v = np.column_stack([np.zeros(len(y[i])), y[i], h[i]])
                arrays.append(v.astype("f2"))
                groups.append((ESC[c], 1 if c < 10 else 2, i))
        if noise:
            for subj, name in enumerate(NAMES[split]):
                with np.load(NOISE / (name + ".npz"), allow_pickle=False) as z:
                    x = z["data"]
                    if json.loads(str(z["record"]))["split"] != split:
                        raise ValueError("cross-split scene")
                for i in range(0, len(x), 10):
                    row = x[i : i + 10]
                    arrays.append(np.column_stack([np.zeros(len(row), "f2"), row]))
                    groups.append((OTHER, 3, subj))
        labels, source, subject = np.array(groups, dtype="i4").T
        lens = np.array(list(map(len, arrays)), dtype="i4")
        offsets = lens.cumsum() - lens
        a = np.concatenate(arrays)
        arrays.clear()
        power = a[:, 0].astype("f")
        samples = a[:, 1:]
        av = np.add.reduceat(samples, offsets, axis=0, dtype=np.float32)
        av /= lens[:, None]
        relative = power - np.repeat(np.maximum.reduceat(power, offsets), lens)
        weights = np.exp(1.2 * np.maximum(relative, -10))
        weights /= np.repeat(np.add.reduceat(weights, offsets), lens)
        focus = np.empty_like(av)
        for first in range(0, len(lens), 128):
            last = min(len(lens), first + 128)
            start = offsets[first]
            stop = offsets[last] if last < len(lens) else len(samples)
            focus[first:last] = np.add.reduceat(
                samples[start:stop] * weights[start:stop, None],
                offsets[first:last] - start,
                0,
            )
        return Part(
            np.arange(len(lens)),
            labels,
            av,
            focus,
            offsets,
            lens,
            samples,
            relative,
            source,
            subject,
        )


def train_set(data, strategy):
    """Only weak clip labels are available. Make each clip carry equal total mass."""
    x, t = data.samples, data.frames()
    wav = np.repeat(data.source, data.count)
    active = 1 - np.clip(x[:, 494].astype("f"), 0, 1)
    if strategy == "flat":
        w = np.ones(len(x), dtype="f")
    elif strategy in ("energy", "mixed"):
        # A 20 dB loss corresponds to -2 log10 mean square. No oracle target
        # or test-data percentile enters this pooling rule.
        w = (0.03 + active**2) * (0.02 + np.exp(1.3 * data.energy))
        w[wav >= 2] = 1
    else:
        raise ValueError(strategy)
    w /= np.repeat(np.add.reduceat(w, data.starts), data.count)
    # Leave representative silence present as explicitly unknown. Include
    # device noise in its own dedicated class, separate from speech.
    t = np.where((active < 0.06) & (wav < 2), OTHER, t)
    p = data.peak if strategy != "flat" else data.mean
    if strategy == "mixed":
        # Multiple views of an event. The total frame mass equals the mass
        # allocated to clip aggregation, regardless of event duration.
        w *= 0.5
        mats = [encode(p), encode(data.mean)]
        weights = [np.full(len(p), 0.30, "f"), np.full(len(p), 0.20, "f")]
    else:
        w *= 0.65
        mats = [encode(p)]
        weights = [np.full(len(p), 0.35, "f")]
    masks = w > 0.00005
    feats = np.empty((int(masks.sum()) + len(p) * len(mats), x.shape[1]), dtype="f")
    for i, m in enumerate(mats):
        feats[i * len(p) : (i + 1) * len(p)] = m
    j = len(p) * len(mats)
    for i in range(0, len(x), 2048):
        sl = slice(i, i + 2048)
        f = base(x[sl][masks[sl]])
        feats[j : j + len(f)] = f
        j += len(f)
    labels = np.concatenate([data.labels] * len(mats) + [t[masks]])
    weight = np.concatenate(weights + [w[masks]])
    total = np.bincount(labels, weights=weight, minlength=OTHER + 1)
    if len(total) != OTHER + 1 or total.min() == 0 or j != len(feats):
        raise ValueError("missing class or rows")
    weight /= total[labels] ** 0.84
    # A single wrong watch notification is more expensive than a missed class.
    weight[labels == SPEECH] *= 2.0
    weight[labels == OTHER] *= 1.5
    return feats, labels, weight / weight.sum()
