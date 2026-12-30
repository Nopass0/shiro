"""Multi-task direct token planning with an auxiliary real transition loss."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .optim import optimizer, state_bytes
from .plan_data import build, web
from .plan_tokens import (
    HISTORY,
    HORIZON,
    NUM_BUCKETS,
    OFFSETS,
    SLOTS,
    Goal,
    Op,
    Ref,
)
from .planner import Planner


class PlanNetwork(nn.Module):
    def __init__(self):
        super().__init__()
        self.query = nn.Embedding(NUM_BUCKETS, 64, padding_idx=0)
        self.states = nn.Embedding(sum(SLOTS), 16)
        self.actions = nn.Embedding(len(Op), 12, padding_idx=0)
        self.register_buffer("offsets", torch.tensor(OFFSETS))
        self.read = nn.Linear(64, 112)
        self.merge = nn.Linear(112 + len(SLOTS) * 16 + HISTORY * 12, 176)
        self.mix = nn.Linear(176, 176)
        self.goal = nn.Linear(176, len(Goal))
        self.decode = nn.Linear(176, HORIZON * 64)
        self.pos = nn.Parameter(torch.randn(HORIZON, 64) * 0.03)
        self.ff = nn.Linear(64, 64)
        self.op = nn.Linear(64, len(Op))
        self.ref = nn.Linear(64, len(Ref))
        self.web = nn.Sequential(
            nn.Linear(HISTORY * 12, 80), nn.SiLU(), nn.Linear(80, 64)
        )

    def forecast(self, history):
        x = self.web(self.actions(history).flatten(1))
        return self.op(x + F.silu(self.ff(x)))

    def forward(self, q, s, h):
        x = self.query(q).sum(1) / (q != 0).sum(1, keepdim=True).clamp_min(1).sqrt()
        text = F.silu(self.read(F.layer_norm(x, (64,))))
        mem = self.actions(h).flatten(1)
        obs = self.states(s + self.offsets).flatten(1)
        z = F.silu(self.merge(torch.cat((text, obs, mem), -1)))
        z = F.layer_norm(z + F.silu(self.mix(z)), (176,))
        y = F.silu(self.decode(z).reshape(-1, HORIZON, 64) + self.pos)
        y = y + F.silu(self.ff(y))
        return self.goal(z), self.op(y), self.ref(y)


def batch_loss(net, d):
    q, s, h, g, plan = d
    goal, op, ref = net(q, s, h)
    w = (plan[:, :, 0] != 0).float()
    w += 0.8 * F.pad(w[:, :-1], (1, 0), value=1.0) * (1.0 - w)
    w = w + 0.025
    cost = F.cross_entropy(goal, g)
    for i, z in enumerate((op, ref)):
        c = F.cross_entropy(z.transpose(1, 2), plan[:, :, i], reduction="none")
        cost = cost + (c * w).sum() / w.sum()
    return cost


@torch.no_grad()
def metrics(net, data):
    q, s, h, g, labels = data
    logits = [
        net(q[i : i + 256], s[i : i + 256], h[i : i + 256])
        for i in range(0, len(g), 256)
    ]
    goals, op, ref = [torch.cat(v).argmax(-1) for v in zip(*logits)]
    hit = goals == g
    correct = (op == labels[:, :, 0]) & (ref == labels[:, :, 1])
    live = F.pad((labels[:, :, 0] != 0)[:, :-1], (1, 0), value=True)
    exact = (correct | ~live).all(-1)
    avg = lambda b: round(float(b.float().mean()), 6) if len(b) else None
    return dict(
        goal=avg(hit),
        exact=avg(exact),
        first=avg(correct[:, 0]),
        goal_and_plan=avg(hit & exact),
        followup=avg(exact[g == Goal.NEXT]),
        mailbox=avg(exact[g == Goal.SORT_MAIL]),
        steps=avg(correct[live]),
        count=len(g),
    )


def prepare(device):
    data = []
    for i, (s, n) in enumerate(
        zip(["train", "validation", "test"], [105000, 6800, 8000])
    ):
        path = Path("data/cache") / f"plans_{s}.npz"
        path.parent.mkdir(exist_ok=True, parents=True)
        if not path.exists():
            np.savez(path, *build(n, 119 + i, i > 0))
        with np.load(path, allow_pickle=False) as f:
            data.append([torch.as_tensor(f[k], device=device) for k in f.files])
    for part in ["train", "test"]:
        x, y, n = web(part)
        data.append(
            (torch.as_tensor(x, device=device), torch.as_tensor(y, device=device), n)
        )
    return data


def dump(net, path):
    np.savez(
        path,
        **{
            n: p.detach().cpu().numpy()
            for n, p in net.named_parameters()
            if not n.startswith("web.")
        },
    )


def run(a):
    torch.set_num_threads(a.threads)
    torch.manual_seed(a.seed)
    train, val, test, (hx, hy, nt), (tx, ty, ne) = prepare(a.device)
    net = PlanNetwork().to(a.device)
    init_scale = getattr(a, "query_scale", 1.0)
    if not 0.0 <= init_scale <= 2.0:
        raise ValueError("invalid query scale")
    if init_scale != 1.0:
        with torch.no_grad():
            net.query.weight.mul_(init_scale)
    if a.optimizer == "clock":
        from .row_clock import RowClock, clip_rows

        net.query.sparse = True
        method = RowClock
        extra = {}
        if getattr(a, "clock_library", None):
            from bench.clock_native import NativeClock

            method = NativeClock
            extra["library"] = a.clock_library
        opt = method(
            net.parameters(),
            **extra,
            lr=a.lr,
            packing=a.pack,
            response=a.response,
            align=a.align,
        )
    else:
        opt = optimizer(a.optimizer, net.parameters(), a.lr)
    a.out.mkdir(exist_ok=True, parents=True)
    best = -1
    rep = dict(
        train=len(train[0]),
        seed=a.seed,
        lr=a.lr,
        steps=a.steps,
        opt=a.optimizer,
        auxiliary_weight=a.aux,
        gui_act=dict(
            train_series=nt, train_pairs=len(hx), test_series=ne, test_pairs=len(tx)
        ),
        history=[],
        inference_parameters=sum(
            p.numel() for n, p in net.named_parameters() if not n.startswith("web.")
        ),
    )
    rep.update(query_scale=init_scale, threads=a.threads, batch=a.batch)
    if a.optimizer == "clock":
        rep.update(
            response=a.response, packing=a.pack, align=a.align, native=bool(extra)
        )
    path = a.out / "planner.npz"
    start = time.perf_counter()
    for step in range(a.steps + 1):
        if step % a.every == 0 or step == a.steps:
            val_metrics = metrics(net, val)
            with torch.no_grad():
                webacc = float((net.forecast(tx).argmax(-1) == ty).float().mean())
            row = dict(
                step=step, seconds=round(time.perf_counter() - start, 3), **val_metrics
            )
            print(row, round(webacc, 4), flush=True)
            rep["history"].append(row)
            score = row["goal_and_plan"] + 0.2 * row["goal"]
            if score > best:
                best = score
                rep["best_step"] = step
                rep["gui_act"]["test_next_action"] = webacc
                dump(net, path)
            if step == a.steps:
                break
        opt.param_groups[0]["lr"] = (
            a.lr
            * min(1.0, (step + 1) / 60)
            * (0.2 + 0.8 * np.cos(np.pi * 0.5 * step / a.steps) ** 2)
        )
        ix = torch.randint(len(train[0]), (a.batch,), device=a.device)
        batch = [x[ix] for x in train]
        # Random feature erasure regularizes novel utterances.
        batch[0] = batch[0].masked_fill(
            torch.rand(batch[0].shape, device=a.device) < 0.075, 0
        )
        loss = batch_loss(net, batch)
        if a.aux:
            j = torch.randint(len(hx), (a.batch,), device=a.device)
            loss = loss + a.aux * F.cross_entropy(net.forecast(hx[j]), hy[j])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        if a.optimizer == "clock":
            clip_rows(net.parameters(), 1.0)
        else:
            torch.nn.utils.clip_grad_norm_(
                net.parameters(), 1.0, error_if_nonfinite=True
            )
        opt.step()
    runtime = Planner(path)
    net.load_state_dict(
        {k: torch.as_tensor(v) for k, v in runtime.w.items()}, strict=False
    )
    rep["test"] = metrics(net, test)
    muted = list(test)
    muted[2] = torch.zeros_like(muted[2])
    rep["test_no_history"] = metrics(net, muted)
    muted[1] = torch.zeros_like(muted[1])
    rep["test_no_state_or_history"] = metrics(net, muted)
    rep["opt_bytes"] = state_bytes(opt)
    with torch.no_grad():
        scores = net(*[t[:32] for t in test[:3]])
        res = runtime.infer(*[t[:32].cpu().numpy() for t in test[:3]])
        np.testing.assert_allclose(
            scores[0].softmax(-1).cpu().numpy(), res.goals, atol=2e-5
        )
        for i, z in enumerate(scores[1:]):
            np.testing.assert_array_equal(z.cpu().numpy().argmax(-1), res.pairs[..., i])
    rep["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    (a.out / "planner.json").write_text(json.dumps(rep, indent=2) + "\n")
    print("final", rep["test"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--batch", type=int, default=192)
    p.add_argument("--seed", type=int, default=313)
    p.add_argument("--optimizer", default="adamw")
    p.add_argument("--pack", choices=["bf16", "int8", "float"], default="int8")
    p.add_argument("--query-scale", type=float, default=1.0)
    p.add_argument("--clock-library", type=Path)
    p.add_argument("--response", type=float, default=0.12)
    p.add_argument("--align", type=float, default=0.0)
    p.add_argument("--lr", type=float, default=0.0035)
    p.add_argument("--device", default="cpu")
    p.add_argument("--steps", type=int, default=5200)
    p.add_argument("--every", type=int, default=400)
    p.add_argument("--aux", type=float, default=0.16)
    p.add_argument("--out", type=Path, default=Path("runs/planner"))
    run(p.parse_args())
