"""Train an integer-goal bottleneck from two complementary views of a query."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from bench.clock_native import NativeClock
from shira.plan_tokens import NUM_BUCKETS, Goal
from shira.row_clock import RowClock, clip_rows

MODES = ("lex", "semantic", "joint")


class RequestNet(nn.Module):
    def __init__(self, mode, sparse=True, width=40, hidden=112):
        super().__init__()
        self.mode = mode
        if mode != "semantic":
            self.tokens = nn.Embedding(NUM_BUCKETS, width, padding_idx=0, sparse=sparse)
            self.tokens.weight.data.mul_(0.02)
            self.lex = nn.Linear(width, hidden)
            self.head_l = nn.Linear(hidden, len(Goal))
        if mode != "lex":
            self.sem = nn.Linear(312, hidden)
            self.head_s = nn.Linear(hidden, len(Goal))
        if mode == "joint":
            self.mix = nn.Linear(hidden * 3, len(Goal))

    def branch(self, vec, layer):
        return F.silu(layer(F.layer_norm(vec, (vec.shape[-1],))))

    def forward(self, keys, features):
        scores = []
        if self.mode != "semantic":
            if self.training:
                keys = keys.masked_fill(
                    torch.rand(keys.shape, device=keys.device) < 0.13, 0
                )
            x = self.tokens(keys).sum(1)
            x = self.branch(x, self.lex)
            scores.append(self.head_l(F.dropout(x, 0.19, self.training)))
        if self.mode != "lex":
            y = self.branch(F.dropout(features, 0.12, self.training), self.sem)
            scores.append(self.head_s(F.dropout(y, 0.21, self.training)))
        if self.mode == "joint":
            # The paired product lets even simple linear logits learn agreement
            # per feature. Keep separate heads to make each channel predictive.
            pair = torch.cat((x, y, x * y), -1)
            return self.mix(F.dropout(pair, 0.22, self.training)) + 0.35 * sum(
                scores
            ), scores
        return scores[0], []


def series(file):
    with np.load(file, allow_pickle=False) as data:
        q = torch.tensor(data["ids"], dtype=torch.long)
        feats = torch.tensor(data["features"], dtype=torch.float32)
        labels = torch.tensor(data["labels"], dtype=torch.long)
        source = torch.tensor(data["source"], dtype=torch.long)
        split = torch.tensor(data["dev"], dtype=torch.bool)
    mean = feats[~split].mean(0)
    scale = feats[~split].std(0).clamp_min(0.00001)
    x = (feats - mean) / scale
    groups = [
        tuple(field[m] for field in (q, x, labels, source)) for m in (~split, split)
    ]
    return *groups, {"avg": mean.numpy(), "std": scale.numpy()}


@torch.no_grad()
def evaluate(net, data):
    q, x, y, source = data
    net.eval()
    out = net(q, x)[0]
    prob = out.softmax(-1)
    score, choice = prob.max(-1)
    action = y != 0
    controls = ~action
    right = choice == y
    is_action = choice != 0
    matched = int((right & action).sum())
    false = int((controls & is_action).sum())
    wrong = int((is_action & action & ~right).sum())
    return {
        "actions": int(action.sum()),
        "correct": matched,
        "false_action": false,
        "other_action": wrong,
        "chat": int(controls.sum()),
        "false_over_80": int((controls & is_action & (score >= 0.8)).sum()),
        "false_massive": int((is_action & (source == 0)).sum()),
        "false_counter": int((is_action & (source == 1)).sum()),
        "confidence": round(float(score.mean()), 5),
        "cross_entropy": round(float(F.cross_entropy(out, y)), 6),
        "utility": matched - 2 * false - wrong,
    }


def run(a):
    train, valid, stats = series(a.input)
    q, x, y, _ = train
    torch.manual_seed(a.seed)
    net = RequestNet(a.mode, a.optimizer != "adamw")
    if a.optimizer == "adamw":
        opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=0.0)
        clip = torch.nn.utils.clip_grad_norm_
    else:
        args = {"lr": a.lr, "packing": a.pack, "response": a.response, "align": a.align}
        opt = (
            NativeClock(net.parameters(), library=a.library, **args)
            if a.library
            else RowClock(net.parameters(), **args)
        )
        clip = clip_rows
    path = a.output / a.tag
    path.mkdir(parents=True, exist_ok=True)
    chosen = None
    history = []
    start = time.monotonic()
    for t in range(a.steps + 1):
        if t % a.every == 0 or t == a.steps:
            m = evaluate(net, valid)
            history.append(
                {"step": t, "wall_s": round(time.monotonic() - start, 3), **m}
            )
            rank = m["utility"], -m["cross_entropy"]
            if chosen is None or rank > chosen[0]:
                chosen = (rank, t, copy.deepcopy(net.state_dict()), m)
            print(
                a.tag,
                t,
                m["correct"],
                m["other_action"],
                m["false_action"],
                m["utility"],
                flush=True,
            )
        if t == a.steps:
            break
        net.train()
        opt.param_groups[0]["lr"] = (
            a.lr
            * min(1, (t + 1) / 36)
            * (0.14 + 0.86 * math.cos(0.5 * math.pi * t / a.steps) ** 2)
        )
        ids = torch.randint(len(y), (a.batch,))
        logits, parts = net(q[ids], x[ids])
        loss = F.cross_entropy(logits, y[ids], label_smoothing=0.012)
        for term in parts:
            loss = loss + 0.28 * F.cross_entropy(term, y[ids], label_smoothing=0.012)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        clip(net.parameters(), 0.85)
        opt.step()
    _, step, state, top = chosen
    path_weights = path / "request.npz"
    arrays = {k: v.cpu().numpy() for k, v in state.items()}
    if a.mode != "lex":
        arrays.update(stats)
    np.savez(path_weights, **arrays)
    net.load_state_dict(state)
    net.eval()
    from shira.request_net import Request

    consumer = Request(path_weights)
    with torch.no_grad():
        dev_q, dev_x = valid[0][:512], valid[1][:512]
        target = net(dev_q, dev_x)[0].softmax(-1).numpy()
        feat = dev_x.numpy() * stats["std"] + stats["avg"]
        live = consumer.forward(dev_q.numpy(), feat)
        np.testing.assert_allclose(target, live, atol=3e-6)
    report = {
        "data": json.loads(a.input.with_suffix(".json").read_text()),
        "args": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(a).items()},
        "sha256": hashlib.sha256(path_weights.read_bytes()).hexdigest(),
        "selected_step": step,
        "validation": top,
        "weights": sum(p.numel() for p in net.parameters()),
        "optimizer_bytes": sum(
            v.element_size() * v.numel()
            for d in opt.state.values()
            for v in d.values()
            if torch.is_tensor(v)
        ),
        "history": history,
    }
    (path / "request.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    print(a.tag, "selected", step, top, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tag")
    p.add_argument("--input", type=Path, default=Path("runs/relay/requests.npz"))
    p.add_argument("--output", type=Path, default=Path("runs/relay/request"))
    p.add_argument("--steps", type=int, default=2200)
    p.add_argument("--batch", type=int, default=192)
    p.add_argument("--every", type=int, default=100)
    p.add_argument("--mode", choices=MODES, default="joint")
    p.add_argument("--optimizer", choices=("adamw", "clock"), default="adamw")
    p.add_argument("--pack", choices=("int8", "float", "bf16"), default="int8")
    p.add_argument("--response", type=float, default=0.12)
    p.add_argument("--align", type=float, default=0.0)
    p.add_argument("--library", type=Path)
    p.add_argument("--lr", type=float, default=0.0035)
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--seed", type=int, default=172)
    args = p.parse_args()
    torch.set_num_threads(args.threads)
    run(args)
