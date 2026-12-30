"""Compare uncertainty refinements and a single parallel turn decoder."""

import json
from pathlib import Path

import numpy as np
import torch

from shira.reply_tokens import TAGS, TOPICS, B, M, T

from .smalltalk_refine import Denoise, cases, tensors


@torch.no_grad()
def evaluate(net, x, y, steps):
    filled = torch.zeros_like(y, dtype=torch.bool)
    guess = torch.zeros_like(y)
    confidence = torch.zeros_like(y, dtype=torch.float32)
    for count in steps:
        chunks = net(x, guess, filled)
        maxima = []
        for j, z in enumerate(chunks):
            p, a = z.softmax(1).max(1)
            guess[:, j] = torch.where(filled[:, j], guess[:, j], a)
            maxima.append(p)
        p = torch.stack(maxima, 1)
        confidence = torch.where(filled, confidence, p)
        order = p.masked_fill(filled, -1).argsort(dim=1, descending=True, stable=True)
        filled.scatter_(1, order[:, :count], True)
    ok = guess == y
    quality = confidence.min(1).values
    accept = quality >= 0.75
    hit = ok.all(1)
    return {
        "n": len(x),
        "exact": int(hit.sum()),
        "move": int(ok[:, M].sum()),
        "topic": int(ok[:, T].sum()),
        "phrase": int(ok[:, B].sum()),
        "accepted": int(accept.sum()),
        "false": int((accept & ~hit).sum()),
        "nll": round(float(-torch.log(quality.clamp_min(1e-8)).mean()), 5),
    }


def damage(x, seed=1181):
    g = torch.Generator().manual_seed(seed)
    k = len(TAGS) - 1
    old = x[:, :k].argmax(1)
    new = (old + torch.randint(1, k, (len(x),), generator=g)) % k
    yield "good", x
    for p in (0.2, 0.4, 0.49):
        a = x.clone()
        a[:, :k] *= 1.0 - p
        a[torch.arange(len(a)), new] = p
        yield f"blend_{p:.2f}", a
    a = x.clone()
    a[:, k + len(TOPICS) + 1 : -4] = 0
    yield "missing_detail", a
    a = x.clone()
    a[:, k + len(TOPICS) + 1 :] = a[
        torch.randperm(len(x), generator=g), k + len(TOPICS) + 1 :
    ]
    yield "stale_detail", a
    # Stable 8 bit quantization of semantic scores is tested elsewhere.
    # Here every coordinate of the turn vector receives independent noise.
    for sigma in (0.05, 0.1, 0.15):
        noise = torch.randn(x.shape, generator=g) * sigma
        yield f"jitter_{sigma:.2f}", x + noise


def main(root, output):
    torch.set_num_threads(1)
    seed = 84767
    source = cases(seed, 22000, 6)
    dev = {k: v for k, v in cases(seed + 1, 5500, 8).items() if k not in source}
    test = {
        k: v
        for k, v in cases(132019, 17000, 12).items()
        if k not in source and k not in dev
    }
    x, y = tensors(test)
    results = {}
    for mode in ("plain", "refine", "step"):
        d = root / mode
        net = Denoise().eval()
        with np.load(d / "decoder.npz", allow_pickle=False) as f:
            net.load_state_dict(
                {
                    k: torch.from_numpy(f[k.replace(".", "_")].T.copy())
                    for k in net.state_dict()
                }
            )
        meta = json.loads((d / "report.json").read_text())
        results[mode] = {
            "train": meta["train"],
            "dev": meta["val"],
            "parameters": meta["params"],
            "best": meta["best"],
            "private": meta["opt_bytes"],
            "sha": meta["model_sha256"],
            "evaluations": {},
        }
        for name, b in damage(x):
            sets = {
                str(len(s)): evaluate(net, b, y, s) for s in ((5,), (3, 2), (2, 2, 1))
            }
            results[mode]["evaluations"][name] = sets
            print(
                mode,
                name,
                len(x),
                [(s["exact"], s["false"]) for s in sets.values()],
                flush=True,
            )
    output.write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n", "utf8")


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path("runs/smalltalk"))
    p.add_argument("--out", type=Path, default=Path("runs/smalltalk/noise.json"))
    a = p.parse_args()
    main(a.root, a.out)
