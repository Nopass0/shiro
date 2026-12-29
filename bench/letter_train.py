"""Estimate character context and word frequency on the published Russian corpora.
Keep no original lines or audio in the exported model.
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import re
import time
from pathlib import Path

import numpy as np

from shira.corpus import internet, permitted

ALPHABET = "абвгдеёжзийклмнопрстуфхцчшщъыьэюя "
WORDS = re.compile("[а-яё]+")
CODES = {s: i for i, s in enumerate(ALPHABET)}
START = 34
HISTORY = 9


def digest(s):
    return hashlib.blake2s(s.encode("utf8"), digest_size=12).digest()


def corpus(dest, raw):
    dest.mkdir(exist_ok=True, parents=True)
    lexicon = collections.Counter()
    counts = collections.Counter()
    seen = set()
    streams = [(dest / key).open("wb") for key in ("train.u8", "dev.u8")]
    try:
        for name, question, reply in internet(raw):
            if not permitted(question, reply):
                continue
            for line in (question, reply):
                words = WORDS.findall(line.lower().replace("ё", "е"))
                if len(words) < 3 or max(map(len, words)) > 29:
                    continue
                body = " ".join(words)
                sig = digest(body)
                if sig in seen:
                    continue
                seen.add(sig)
                dev = sig[-1] < 5
                streams[dev].write(bytes([START]) + bytes(map(CODES.get, body + " ")))
                if not dev:
                    lexicon.update(words)
                counts[name + ("_dev" if dev else "")] += 1
    finally:
        for f in streams:
            f.close()
    print(counts, len(seen), len(lexicon), sum(lexicon.values()), flush=True)
    sorted_rows = sorted(lexicon.items(), key=lambda x: (-x[1], x[0]))
    (dest / "vocab.tsv").write_text(
        "".join(f"{v}\t{k}\n" for k, v in sorted_rows[:125000] if v >= 3),
        encoding="utf8",
    )


def neural(dest, epochs, blocks, batch):
    import torch
    from torch import nn

    torch.manual_seed(233)
    torch.set_num_threads(1)
    model = nn.Sequential(
        nn.Embedding(35, 20),
        nn.Flatten(),
        nn.Linear(20 * HISTORY, 128),
        nn.ReLU(),
        nn.Linear(128, 96),
        nn.ReLU(),
        nn.Linear(96, 34),
    )
    print("trainable params", sum(t.numel() for t in model.parameters()), flush=True)
    from torch.nn.functional import cross_entropy

    train, dev = [
        torch.as_tensor(np.fromfile(dest / f, "u1").astype("i4"))
        for f in ("train.u8", "dev.u8")
    ]
    opt = torch.optim.AdamW(model.parameters(), lr=0.005)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, 0.005, epochs=epochs, steps_per_epoch=blocks, pct_start=0.09
    )
    print(len(train), len(dev), flush=True)

    def draw(d, n):
        idx = torch.randint(HISTORY, len(d), (n,), dtype=torch.int32)
        hist = d[idx[:, None] - torch.arange(HISTORY, 0, -1, dtype=torch.int32)]
        mask = hist == START
        hist[torch.flip(torch.flip(mask, [1]).cumsum(1), [1]) > 0] = START
        return hist, d[idx].long()

    d, y = draw(dev, 32768)
    valid = y != START
    d, y = d[valid], y[valid]
    clock = time.perf_counter()
    best = float("inf")
    for epoch in range(epochs):
        for _ in range(blocks):
            x, ref = draw(train, batch)
            opt.zero_grad(set_to_none=True)
            loss = cross_entropy(model(x), ref, ignore_index=START)
            loss.backward()
            opt.step()
            sched.step()
        with torch.no_grad():
            pred = torch.cat([model(x) for x in d.split(1024)])
            val = cross_entropy(pred, y).item()
            acc = (pred.argmax(-1) == y).float().mean().item()
            print(
                epoch,
                round(time.perf_counter() - clock, 2),
                round(val, 5),
                round(acc, 4),
                flush=True,
            )
            if val < best:
                best = val
                np.savez(
                    dest / "chars.npz",
                    **{
                        f"p{i}": v.detach().numpy()
                        for i, v in enumerate(model.parameters())
                    },
                    epoch=epoch,
                    validation=val,
                )
    print("best", best, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", choices=["text", "fit", "both"])
    p.add_argument("dest", type=Path)
    p.add_argument("--raw", type=Path, default=Path("data/raw"))
    p.add_argument("--epochs", type=int, default=12)
    p.add_argument("--blocks", type=int, default=850)
    p.add_argument("--batch", type=int, default=1536)
    a = p.parse_args()
    if a.run != "fit":
        corpus(a.dest, a.raw)
    if a.run != "text":
        neural(a.dest, a.epochs, a.blocks, a.batch)
