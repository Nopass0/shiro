"""Fit a small numeric re-planner with per-goal and per-slot supervision."""

import argparse
import hashlib
import json
import random
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .optim import optimizer, state_bytes
from .plan_data import states
from .plan_tokens import (
    HISTORY,
    HORIZON,
    OFFSETS,
    SLOTS,
    Goal,
    Op,
    Order,
    Ref,
    encode_steps,
    events,
)
from .stepper import Stepper
from .workflows import oracle


class Network(nn.Module):
    def __init__(self):
        super().__init__()
        self.goals = nn.Embedding(len(Goal), 56)
        self.states = nn.Embedding(sum(SLOTS), 14)
        self.events = nn.Embedding(len(Op), 8, padding_idx=0)
        self.register_buffer("offsets", torch.tensor(OFFSETS))
        self.reduce = nn.Linear(56 + len(SLOTS) * 14 + HISTORY * 8, 144)
        self.refine = nn.Linear(144, 144)
        self.read = nn.Linear(144, HORIZON * 40)
        self.action = nn.Linear(40, len(Op))
        self.pointer = nn.Linear(40, len(Ref))

    def forward(self, g, s, h):
        x = torch.cat(
            [
                self.goals(g),
                self.states(s + self.offsets).flatten(1),
                self.events(h).flatten(1),
            ],
            -1,
        )
        z = F.silu(self.reduce(x))
        z = F.layer_norm(z + F.silu(self.refine(z)), (144,))
        y = F.silu(self.read(z).reshape(len(g), HORIZON, 40))
        return self.action(y), self.pointer(y)


def examples(n, seed):
    rng = random.Random(seed)
    gset = (
        list(Goal)
        + [Goal.NEXT] * 9
        + [Goal.SORT_MAIL] * 4
        + [Goal.MAIL_QUERY, Goal.TYPE, Goal.SEARCH, Goal.DRAFT] * 2
    )
    data = []
    seen = set()
    for _ in range(n):
        goal = rng.choice(gset)
        st, h = states(rng, goal)
        if goal == Goal.NEXT and rng.random() < 0.6:
            st = replace(st, previous=rng.choice(list(Goal)))
        st = replace(st, order=rng.choice(list(Order)))
        key = (goal, st, tuple(h))
        if key in seen:
            continue
        seen.add(key)
        data.append(
            (int(goal), st.encode(), events(h), encode_steps(oracle(goal, st, h)))
        )
    return [torch.as_tensor(np.stack(cols), dtype=torch.long) for cols in zip(*data)]


def split():
    # Make duplicate state+goal+history impossible across the three splits.
    cols = examples(270000, 9203)
    rng = np.random.default_rng(522)
    per = rng.permutation(len(cols[0]))
    return [
        [a[idx] for a in cols] for idx in (per[20000:], per[:10000], per[10000:20000])
    ]


@torch.no_grad()
def metrics(net, data):
    g, s, h, t = data
    y = [
        net(g[i : i + 512], s[i : i + 512], h[i : i + 512])
        for i in range(0, len(g), 512)
    ]
    pairs = torch.stack([torch.cat(x).argmax(-1) for x in zip(*y)], -1)
    equal = (pairs == t).all(-1)
    live = F.pad(t[:, :-1, 0] != 0, (1, 0), value=True)
    exact = (equal | ~live).all(-1)
    avg = lambda v: round(float(v.float().mean()), 6)
    return dict(
        exact=avg(exact),
        steps=avg(equal[live]),
        first=avg(equal[:, 0]),
        followup=avg(exact[g == Goal.NEXT]),
        mail=avg(exact[g == Goal.SORT_MAIL]),
    )


def main(a):
    torch.manual_seed(a.seed)
    torch.set_num_threads(2)
    net = Network()
    opt = optimizer(a.opt, net.parameters(), a.lr)
    a.out.mkdir(exist_ok=True, parents=True)
    train, val, test = split()
    report = dict(
        train=len(train[0]),
        valid=len(val[0]),
        test_size=len(test[0]),
        optimizer=a.opt,
        lr=a.lr,
        seed=a.seed,
        parameters=sum(p.numel() for p in net.parameters()),
        history=[],
    )
    start = time.perf_counter()
    best = -1
    for i in range(a.steps + 1):
        if i % 500 == 0 or i == a.steps:
            row = dict(
                step=i,
                seconds=round(time.perf_counter() - start, 3),
                **metrics(net, val),
            )
            print(row, flush=True)
            report["history"].append(row)
            if row["exact"] > best:
                win = {n: w.detach().clone() for n, w in net.named_parameters()}
                best = row["exact"]
                report["step"] = i
        if i == a.steps:
            break
        idx = torch.randint(0, len(train[0]), (256,))
        g, s, h, t = [v[idx] for v in train]
        y = net(g, s, h)
        weight = F.pad((t[:, :-1, 0] != 0).float(), (1, 0), value=1.0) + 0.04
        loss = sum(
            (
                F.cross_entropy(scores.transpose(1, 2), t[..., j], reduction="none")
                * weight
            ).mean()
            for j, scores in enumerate(y)
        )
        opt.param_groups[0]["lr"] = (
            a.lr
            * min(1.0, (i + 1) / 50)
            * (0.1 + 0.9 * np.cos(i / a.steps * 0.5 * np.pi) ** 2)
        )
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
    net.load_state_dict(win, strict=False)
    report["test"] = metrics(net, test)
    report["no_history"] = metrics(
        net, [*test[:2], torch.zeros_like(test[2]), test[-1]]
    )
    report["no_context"] = metrics(
        net, [test[0], torch.zeros_like(test[1]), torch.zeros_like(test[2]), test[-1]]
    )
    report["opt_bytes"] = state_bytes(opt)
    path = a.out / "stepper.npz"
    np.savez(path, **{k: v.numpy() for k, v in win.items()})
    report["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    runtime = Stepper(path)
    batch = [v[:50] for v in test[:3]]
    preds = runtime.predict(*[v.numpy() for v in batch])[0]
    expected = torch.stack([v.argmax(-1) for v in net(*batch)], -1).numpy()
    np.testing.assert_array_equal(preds, expected)
    (a.out / "stepper.json").write_text(json.dumps(report, indent=2) + "\n")
    print(report["test"], report["parameters"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=6500)
    p.add_argument("--opt", default="shira")
    p.add_argument("--out", default=Path("runs/stepper"), type=Path)
    p.add_argument("--seed", type=int, default=550)
    p.add_argument("--lr", type=float, default=0.0036)
    main(p.parse_args())
