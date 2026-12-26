"""Evaluate continuous episodes causally. Test episodes never set thresholds."""

from __future__ import annotations

import argparse
import hashlib
import json
import struct
from pathlib import Path

import numpy as np
import torch

from bench.train_motion import episodes, f1, metric
from shira.motion import WIDTH, decode, torch_model


def load(path):
    with np.load(path, allow_pickle=False) as z:
        hidden, embed, memory, plan = map(int, z["config"])
        net = torch_model(hidden, embed, bool(memory), bool(plan))
        net.load_state_dict(
            {k: torch.from_numpy(z[k]) for k in z.files if k != "config"}
        )
    return net.eval()


def dump(net, decision):
    h, e, memory, plan = net.config
    if not memory:
        raise ValueError("export a recurrent network")
    stream = bytearray(struct.pack(">5i", 0x534D5431, WIDTH, h, e, int(plan)))
    seq = (
        "encoder.weight",
        "encoder.bias",
        "memory.weight_ih_l0",
        "memory.weight_hh_l0",
        "memory.bias_ih_l0",
        "memory.bias_hh_l0",
        "plan.weight",
        "plan.bias",
        "motor.weight",
        "motor.bias",
    )
    state = net.state_dict()
    if set(state) != set(seq):
        raise ValueError("unexpected keys")
    stream.extend(np.array([*decision["keys"], *decision["angles"]], ">f4").tobytes())
    for k in seq:
        stream.extend(state[k].numpy().astype(">f4").tobytes())
    return bytes(stream)


def output(net, x):
    pred = []
    mem = None
    with torch.inference_mode():
        for i in range(0, len(x), 128):
            z, mem = net(torch.from_numpy(x[None, i : i + 128]), mem)
            pred.append(z[0].numpy())
    return np.concatenate(pred)


def apply(key, mouse, decision):
    k = key.copy()
    k[:, :7] = (key[:, :7] >= np.array(decision["keys"], "f")).astype("f")
    for a, b in [(0, 1), (2, 3)]:
        both = (k[:, a] > 0) & (k[:, b] > 0)
        k[both & (key[:, a] >= key[:, b]), b] = 0
        k[both & (key[:, a] < key[:, b]), a] = 0
    k[:, 5] *= k[:, 0] * (1 - k[:, 6])
    a = mouse * np.array(decision["angles"], "f")
    a = np.clip(a, [-9.0, -14.0], [9.0, 14.0]).astype("f")
    return k, a


def tune(y, key, mouse):
    kd = []
    for i in range(7):
        trials = [
            (f1(key[:, i] >= t, y[:, i] > 0.5)[0], float(t))
            for t in np.round(np.arange(0.25, 0.8, 0.025), 3)
        ]
        kd.append(max(trials)[1])
    factors = []
    for i in range(2):
        truth = y[:, 9 + i]

        def score(c, i=i, truth=truth):
            c1, c2 = mouse[:, i] * c, truth
            return f1(
                np.column_stack([c1 <= -0.75, c1 >= 0.75]),
                np.column_stack([c2 <= -0.75, c2 >= 0.75]),
            )[0]

        factors.append(
            max([0.60, 0.70, 0.80, 0.90, 1.0, 1.10, 1.25, 1.40, 1.60], key=score)
        )
    return {"keys": kd, "angles": factors}


def diagnostics(y, k, mouse):
    m = metric(y, k, mouse, 0.5)
    gap = 4

    def transition(z):
        on = z[:, 0] > 0.5
        return np.logical_and(on[gap:], ~on[:-gap])

    m["forward_onset_4_ticks"] = f1(transition(k), transition(y))
    return m


def eval_net(net, source, part, decision=None, limit=0):
    outputs = []
    meta = []
    for info, x, y in episodes(source, part, limit):
        z = output(net, x)
        key, mouse, _, _, _ = decode(z)
        outputs.append((y, key, mouse))
        meta.append(info)
    if not outputs:
        raise ValueError("no requested episodes")
    y, key, mouse = map(np.concatenate, zip(*outputs))
    if part == "dev" and decision is None:
        decision = tune(y, key, mouse)
    if decision is None:
        raise ValueError("test requires earlier thresholds")
    pred, aim = apply(key, mouse, decision)
    episode = []
    begin = 0
    for info, (yy, _, _) in zip(meta, outputs, strict=True):
        pred[begin, :7] = 0
        aim[begin] = 0
        span = slice(begin, begin + len(yy))
        quality = diagnostics(yy, pred[span], aim[span])
        episode.append({"episode": info["episode"], **quality})
        begin += len(yy)
    summary = metric(y, pred, aim, 0.5)
    return {
        "part": part,
        "decision": decision,
        "summary": summary,
        "episodes": episode,
        "rules": "First tick neutral, held actions and look from RGB history only. F1 rows = [F1, TP, proposed, actual]. A horizontal turn starts at 0.75 degrees per tick. Correct direction required. No attack/use execution.",
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--source", type=Path, default=Path("data/cache/motion"))
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--part", choices=["dev", "test"], default="dev")
    p.add_argument("--decisions", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--export", type=Path)
    p.add_argument("--limit", type=int, default=0)
    args = p.parse_args()
    torch.set_num_threads(1)
    net = load(args.weights)
    sha = hashlib.sha256(args.weights.read_bytes()).hexdigest()
    decision = None
    if args.decisions:
        record = json.loads(args.decisions.read_text())
        if record["part"] != "dev" or record["weights"] != sha:
            raise ValueError("use validation on the same model")
        decision = record["decision"]
    stats = eval_net(net, args.source, args.part, decision, args.limit)
    stats["weights"] = sha
    if args.export:
        data = dump(net, stats["decision"])
        stats["export"] = hashlib.sha256(data).hexdigest()
        args.export.parent.mkdir(parents=True, exist_ok=True)
        args.export.write_bytes(data)
    args.out.parent.mkdir(exist_ok=True, parents=True)
    args.out.write_text(json.dumps(stats, indent=2) + "\n")
    print(stats["decision"], stats["summary"])


if __name__ == "__main__":
    main()
