"""Train a conditional word denoiser on CPU. No chat history, audio or mail."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import torch
from torch import nn
from torch.nn import functional as F
import numpy as np

from bench.phrase_pairs import examples, split
from shira.phrasing import FIELDS, LENGTH, WIDTH, SUBJECTS


class Words(nn.Module):
    def __init__(self, v):
        super().__init__()
        self.entries = nn.Parameter(torch.randn(FIELDS, WIDTH) * 0.19)
        self.gain = nn.Parameter(torch.randn(LENGTH, WIDTH) * 0.6)
        self.bias = nn.Parameter(torch.randn(LENGTH, WIDTH) * 0.2)
        self.word = nn.Embedding(v, 16)
        self.word.weight.data.normal_(std=0.1)
        self.around = nn.Linear(3 * 16, WIDTH, bias=False)
        self.cross = nn.Linear(WIDTH, WIDTH)
        self.head = nn.Linear(WIDTH, v)

    def forward(self, x, words):
        query = x @ self.entries
        e = self.word(words)
        pad = F.pad(e, (0, 0, 1, 1), value=0)
        c = torch.cat((pad[:, :-2], e, pad[:, 2:]), -1)
        h = query[:, None, :] * self.gain + self.bias + self.around(c)
        return self.head(F.relu(h + self.cross(F.relu(h))))

    def np(self, vocab):
        return dict(
            vocab=np.array(vocab),
            base=self.entries.detach().numpy(),
            gain=self.gain.detach().numpy(),
            bias=self.bias.detach().numpy(),
            context=self.word.weight.detach().numpy(),
            wnd=self.around.weight.detach().numpy().T,
            ff=self.cross.weight.detach().numpy().T,
            ffb=self.cross.bias.detach().numpy(),
            head=self.head.weight.detach().numpy().T,
            headb=self.head.bias.detach().numpy(),
        )


def multi(x):
    t = torch.zeros(len(x), FIELDS)
    return t.scatter_(1, torch.tensor(x).long(), 1.0)


@torch.inference_mode()
def generate(model, x):
    ids = torch.ones((len(x), LENGTH), dtype=torch.long)
    for steps in range(3):
        raw = model(x, ids)
        conf, result = raw.softmax(2).max(2)
        yield result, conf
        # Reveal high confidence words. A wrong guess need not stay fixed.
        count = (LENGTH + 1) * (steps + 1) // 3
        index = conf.topk(min(count, LENGTH)).indices
        seen = conf.ge(conf.gather(1, index[:, -1:]))
        ids = torch.where(seen, result, 1)


@torch.inference_mode()
def test(model, x, y):
    gs = [list(generate(model, z)) for z in x.split(128)]
    outs = []
    for step in range(3):
        pred = torch.cat([g[step][0] for g in gs])
        scores = torch.cat([g[step][1] for g in gs])
        eq = y.eq(pred)
        outs.append(
            (
                dict(
                    exact=int(eq.all(1).sum()),
                    words=int(eq.sum()),
                    errors=int((~eq).sum()),
                    n=len(x),
                    bad_accepts=int(((~eq.all(1)) & (scores.amin(1) >= 0.9)).sum()),
                    rejected=int((scores.amin(1) < 0.9).sum()),
                ),
                pred,
            )
        )
    return outs


def state_bytes(optim):
    return sum(
        z.numel() * z.element_size()
        for state in optim.state.values()
        for z in state.values()
        if isinstance(z, torch.Tensor)
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("run", type=Path)
    p.add_argument("--torch", default=1, type=int)
    p.add_argument("--seed", default=128, type=int)
    p.add_argument("--steps", default=1400, type=int)
    p.add_argument("--batch", default=112, type=int)
    p.add_argument("--lr", default=0.012, type=float)
    p.add_argument("--plain", action="store_true")
    p.add_argument("--algorithm", choices=("adam", "shira"), default="shira")
    p.add_argument("--share", action="store_true")
    p.add_argument("--blocked", action="store_true")
    p.add_argument("--single", action="store_true")
    p.add_argument("--final", action="store_true")
    a = p.parse_args()
    a.run.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(a.torch)
    torch.manual_seed(a.seed)
    if a.plain and a.share:
        p.error("plain and share are mutually exclusive")
    plans, x, y, v = examples(not a.plain, a.share)
    bins = split(plans, a.blocked)
    x, y = multi(x), torch.tensor(y, dtype=torch.long)
    train = np.flatnonzero(bins == 0)
    val = np.flatnonzero(bins == 1)
    test_set = np.flatnonzero(bins == 2)
    model = Words(len(v))
    if a.algorithm == "shira":
        from shira.optim import ShiraStep

        optim = ShiraStep(model.parameters(), lr=a.lr)
    else:
        optim = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.0)
    best = (-1, -1, -1)
    summary = {
        "train": len(train),
        "validation": len(val),
        "held": len(test_set),
        "vocab": len(v),
        "weights": sum(t.numel() for t in model.parameters()),
        "config": vars(a).copy(),
        "epochs": [],
    }
    del summary["config"]["run"]
    t0 = time.perf_counter()
    for i in range(1, a.steps + 1):
        idx = train[torch.randint(0, len(train), (a.batch,)).numpy()]
        gold = y[idx]
        strength = torch.rand(a.batch, 1)
        mask = (torch.rand(a.batch, LENGTH) < strength) | (
            torch.rand(a.batch, 1) < 0.45
        )
        if a.single:
            mask[:] = True
        guesses = torch.where(mask, 1, gold)
        # Train on corrupt guesses as well as exact visible context.
        noise = (torch.rand_like(guesses, dtype=torch.float32) < 0.09) & (~mask)
        guesses = torch.where(noise, torch.randint(0, len(v), guesses.shape), guesses)
        raw = model(x[idx], guesses)
        loss = F.cross_entropy(
            raw.flatten(0, 1), gold.flatten(), reduction="none"
        ).reshape_as(gold)
        w = torch.where(gold == 0, 0.25, 1.0) * torch.where(mask | noise, 1.0, 0.19)
        obj = (loss * w).mean()
        optim.zero_grad(set_to_none=True)
        obj.backward()
        optim.param_groups[0]["lr"] = a.lr * min(
            1.0, 0.15 + 0.85 * i / 60, 0.15 + 2.5 * (1 - i / a.steps)
        )
        optim.step()
        if i in (1, 25, 50, 100, 150, 250, a.steps) or i % 200 == 0:
            ev = [m for m, _ in test(model, x[val], y[val])]
            row = {
                "step": i,
                "loss": obj.item(),
                "elapsed": round(time.perf_counter() - t0, 3),
                "dev": ev,
            }
            summary["epochs"].append(row)
            print(
                i,
                round(obj.item(), 6),
                row["elapsed"],
                [z["errors"] for z in ev],
                [z["exact"] for z in ev],
                flush=True,
            )
            key = (
                sum(z["exact"] for z in ev),
                -sum(z["errors"] for z in ev),
                -sum(z["rejected"] for z in ev),
            )
            if key > best:
                best = key
                best_state = {k: t.clone() for k, t in model.state_dict().items()}
                summary["best"] = i
                np.savez_compressed(a.run / "phrasing.npz", **model.np(v))
            summary["optimizer_bytes"] = state_bytes(optim)
            (a.run / "log.json").write_text(json.dumps(summary, indent=2) + "\n")
    if a.final:
        model.load_state_dict(best_state)
        ev = test(model, x[test_set], y[test_set])
        summary["test"] = [m for m, _ in ev]
        summary["by_topic"] = {}
        for sid in sorted(set(plans[i].topic for i in test_set)):
            j = test_set[[plans[i].topic == sid for i in test_set]]
            if len(j):
                summary["by_topic"][SUBJECTS[sid]] = [
                    m["exact"] for m, _ in test(model, x[j], y[j])
                ] + [len(j)]
        (a.run / "log.json").write_text(json.dumps(summary, indent=2) + "\n")
        print(summary["test"])


if __name__ == "__main__":
    main()
