"""Audit per-episode skew, motor transition error, CPU training runs and uncertainty."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from bench.motion_eval import apply, load, output
from bench.train_motion import episodes, f1, metric
from shira.motion import decode


def counts(y, k, a):
    pressed = y[:, 0] > 0
    jump = y[:, 4] > 0
    look = y[:, -1]
    idle = np.abs(look) < 0.75
    events = np.stack((pressed, jump, look <= -0.75, look >= 0.75), axis=1)
    actuated = np.stack(
        (k[:, 0] > 0.5, k[:, 4] > 0.5, a[:, 1] <= -0.75, a[:, 1] >= 0.75), axis=1
    )

    def rising(x):
        return x[1:] & ~x[:-1]

    lags = {}

    def aligned(n):
        return slice(n, None) if n > 0 else slice(None, n or None)

    for delta in range(-4, 5):
        # Positive delay: prediction[t + delta] resembles the earlier human action[t].
        p = actuated[aligned(delta)]
        g = events[aligned(-delta)]

        def combo(x):
            return x[:, 0:1] & x[:, 1:2] & x[:, 2:]

        lags[delta] = [
            f1(p[:, 0], g[:, 0]),
            f1(p[:, 1], g[:, 1]),
            f1(p[:, 2:], g[:, 2:]),
            f1(combo(p), combo(g)),
        ]
    at_rest = ~pressed & ~jump & idle
    false_start = int(np.sum(at_rest & actuated.any(axis=1)))
    return (
        lags,
        np.array(
            [
                f1(m, n)[1:]
                for m, n in zip(rising(actuated).T, rising(events).T, strict=True)
            ]
        ),
        [false_start, int(at_rest.sum())],
    )


def aggregate(c):
    c = np.asarray(c)
    return np.take(c, 0, -1) * 2 / np.maximum(1, np.take(c, 1, -1) + np.take(c, 2, -1))


def inspect(source, dev, net, part):
    events, starts, stop, baselines, scores = [], [], [], [], []
    for _, x, y in episodes(source, part):
        k, a = apply(*decode(output(net, x))[:2], dev["decision"])
        k[0, :7] = 0
        a[0, :] = 0
        lag, start, stopped = counts(y, k, a)
        events.append([[q[1:] for q in v] for v in lag.values()])
        starts.append(start)
        stop.append(stopped)
        # A deliberately privileged comparator has yesterday's *true human*
        # input supplied on every frame. Never part of the policy.
        baseline = metric(
            y,
            np.vstack([np.zeros(9), y[:-1, :9]]),
            np.vstack([np.zeros(2), y[:-1, -2:]]),
        )
        baselines.append(baseline["forward_jump_turn"][1:])
        scores.append(metric(y, k, a, 0.5)["forward_jump_turn"][1:])
    lag_f1 = aggregate(np.sum(events, axis=0))
    a = np.array(scores)
    rng = np.random.default_rng(7072)
    reps = a[rng.integers(len(a), size=(20000, len(a)))].sum(axis=1)
    interval = np.quantile(aggregate(reps), [0.025, 0.975])
    influence = a[:, 2].argmax()
    return {
        "episodes": len(a),
        "forward_jump_turn_micro": round(float(aggregate(a.sum(axis=0))), 5),
        "forward_jump_turn_mean_episode": round(float(np.mean(aggregate(a))), 5),
        "forward_jump_turn_without_largest_positive_episode": round(
            float(aggregate(a.sum(axis=0) - a[influence])), 5
        ),
        "fraction_targets_in_largest_episode": round(
            float(a[influence, 2] / a[:, 2].sum()), 5
        ),
        "exploratory_episode_bootstrap_interval": np.round(interval, 5).tolist(),
        "privileged_previous_human_action_f1": round(
            float(aggregate(np.sum(baselines, axis=0))), 5
        ),
        "delay_ticks_f1_W_jump_turn_triple": {
            str(k): v.round(5).tolist()
            for k, v in zip(range(-4, 5), lag_f1, strict=True)
        },
        "rising_edge_exact_f1_W_jump_left_look_right_look": aggregate(
            np.sum(starts, axis=0)
        )
        .round(5)
        .tolist(),
        "any_W_jump_or_turn_without_those_human_actions_counts": np.sum(
            stop, axis=0
        ).tolist(),
    }


def summarize(root):
    result = {}
    for key in (
        "still",
        "b1",
        "b0",
        "plain",
        "adam",
        "full1",
        "full2",
        "base_cos",
        "joint",
    ):
        folder = root / key
        item = json.loads((folder / "report.json").read_text())
        rows = item.pop("scores")
        item.setdefault("horizon_weight", 1.1)
        item.setdefault("anneal", False)
        item.setdefault("coupled", 0.0)
        item.setdefault("jitter", False)
        item.setdefault("still", key == "still")
        item["epochs"] = len(rows) - 1
        item["training_seconds_including_validation"] = round(
            sum(r["sec"] for r in rows), 3
        )
        item["windows"] = rows[item["best"]]
        item["learning_curve_epoch_loss_score"] = [
            [r["epoch"], r["loss"], r["score"]] for r in rows
        ]
        if key in ("full1", "full2", "base_cos", "joint"):
            item["continuous_dev"] = json.loads((folder / "cont.json").read_text())[
                "summary"
            ]
        item["train"] = len(item["train"])
        item["dev"] = len(item["dev"])
        result[key] = item
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--source", type=Path, default=Path("data/cache/motion"))
    p.add_argument("--weights", type=Path, default=Path("models/motion.npz"))
    p.add_argument("--dev", type=Path, default=Path("reports/motion_dev.json"))
    p.add_argument("--training", type=Path)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    report = json.loads(args.dev.read_text())
    net = load(args.weights)
    findings = {
        "notes": "Positive delay compares later proposals to earlier human actions. One tick is 50 ms of retained video. Episode-level bootstrap with replacement is descriptive only. Episodes may be correlated. Oracle copies previous ground truth, which a live controller does not see.",
        "dataset": "jxiong60/vpt-contractor · 692256058b478411a09adba112d8d2ada1dc6227",
    }
    if args.training:
        findings["runs"] = summarize(args.training)
    for part in ("dev", "test"):
        findings[part] = inspect(args.source, report, net, part)
        print(part, findings[part], flush=True)
    args.out.write_text(json.dumps(findings, indent=2) + "\n")
