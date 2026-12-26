"""Frozen synthetic propagation network and explicit directional BFS on ARC train.

Only the demonstration pairs participate in fitting. Both methods have the same
palette/region adapters. Every proposed program must reproduce all demonstrations
before it can transform the new input. No official evaluation tasks are read.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from bench.arc import _percentiles
from scripts.arc_data import SEED, fingerprint, load
from shira import arc
from shira.train_recursion import DIRECTIONS, HALT_THRESHOLD, Recursor, _observe

LIMIT = 64
MASKS = sorted(range(1, 16), key=lambda n: (-n.bit_count(), n))
WEIGHTS = "recursion.npz"


@dataclass
class Scene:
    examples: np.ndarray
    query: np.ndarray
    original: np.ndarray
    colors: tuple
    inverse: bool
    frame: bool

    def restore(self, predicted):
        masks = (self.query == 0) & ((predicted == 3) != self.inverse)
        if np.any(masks.sum(axis=0) > 1):
            return None
        y = self.original.copy()
        d = int(self.frame)
        for mask, color in zip(masks, self.colors, strict=True):
            y[mask[d : d + y.shape[0], d : d + y.shape[1]]] = color
        return y


def _encode(view, bg, seed, frame, side):
    a = view.a
    out = np.ones((side, side), np.uint8)
    d = int(frame)
    if frame:
        out[: view.h + 2, : view.w + 2] = 2
    marked = a == seed if seed is not None else (a != bg) & (not frame)
    out[d : d + view.h, d : d + view.w] = np.where(a == bg, 0, np.where(marked, 2, 1))
    return out


def scenes(search):
    """Describe a monochrome fill, a separate fill per seed or a boundary flood."""
    if not search.same:
        return
    pairs = list(zip(search.observed, search.ys, strict=True))
    diffs = [g.a != y for g, y in pairs]
    if not any(mask.any() for mask in diffs):
        return
    fills = [np.unique(y[m]).tolist() for (_, y), m in zip(pairs, diffs, strict=True)]
    common = set().union(*map(set, fills))
    single = all(len(row) <= 1 for row in fills)
    roles = [role for _, role in search.backgrounds(True)]
    seen = set()
    side = max(4, max(max(g.a.shape) for g in search.views))
    for role in roles:
        if any(
            np.any(g.a[m] != role(g))
            for g, m in zip(search.observed, diffs, strict=True)
        ):
            continue
        if not (search.query.a == role(search.query)).any():
            continue
        # Color roles are deterministic functions of the visible input.
        for mode, selector in [
            ("separate", None),
            ("border", None),
            ("all", None),
            *(("seed", f) for f in roles),
        ]:
            frame = mode == "border"
            separate = mode == "separate"
            if not separate and not single:
                continue
            actors = []
            for i, g in enumerate(search.views):
                colors = tuple(c for c in g.colors if c != role(g))
                if separate:
                    if not colors or (
                        i < len(fills) and not set(fills[i]).issubset(colors)
                    ):
                        break
                    actors.append([(c, c) for c in colors])
                else:
                    seed = selector(g) if selector else None
                    if seed is not None and (seed == role(g) or seed not in colors):
                        break
                    if len(common) == 1:
                        color = next(iter(common))
                    elif seed is not None and (
                        i == len(fills) or not fills[i] or seed == fills[i][0]
                    ):
                        color = seed
                    else:
                        break
                    if color == role(g):
                        break
                    actors.append([(seed, color)])
            if len(actors) != len(search.views):
                continue
            batch = [
                (i, color, _encode(g, role(g), seed, frame, side + 2 * frame))
                for i, (g, row) in enumerate(zip(search.views, actors, strict=True))
                for seed, color in row
            ]
            n = len(batch) - len(actors[-1])
            x = np.stack([v[2] for v in batch])
            signature = (x.shape, x.tobytes(), tuple((i, c) for i, c, _ in batch))
            if signature in seen:
                continue
            seen.add(signature)
            want = np.zeros(x[:n].shape, bool)
            d = int(frame)
            for j, (i, color, _) in enumerate(batch[:n]):
                g, y = pairs[i]
                want[j, d : d + g.h, d : d + g.w] = diffs[i] & (y == color)
            for inverse in (False, True) if not separate else (False,):
                marked = (want != inverse) & (x[:n] == 0)
                ex = np.stack((x[:n], np.where(marked, 3, x[:n])), axis=-1)
                yield Scene(
                    ex,
                    x[n:],
                    search.query.a,
                    tuple(c for _, c, _ in batch[n:]),
                    inverse,
                    frame,
                )


def bfs(a, directions):
    """Plain FIFO search. A marked cell is put on the queue at most once."""
    h, w = a.shape
    out = a.tolist()
    y0, x0 = np.nonzero(a == 2)
    queue = deque(zip(y0.tolist(), x0.tolist(), strict=True))
    while queue:
        y, x = queue.popleft()
        for dy, dx in directions:
            v, u = y + dy, x + dx
            if 0 <= v < h and 0 <= u < w and out[v][u] == 0:
                out[v][u] = 3
                queue.append((v, u))
    return np.asarray(out, dtype=np.uint8)


def classical(scene):
    for mask in MASKS:
        moves = [offset for d, offset in enumerate(DIRECTIONS) if mask & (1 << d)]
        if all(
            np.array_equal(bfs(pair[..., 0], moves), pair[..., 1])
            for pair in scene.examples
        ):
            proposal = scene.restore(
                np.stack([bfs(grid, moves) for grid in scene.query])
            )
            if proposal is not None:
                yield proposal


def recurse(net, support, grids, limit=LIMIT):
    """Same learned stop threshold as the synthetic experiment, any number of examples."""
    empty = grids == 0
    prior = np.zeros_like(empty, dtype=np.float32)
    examples = np.broadcast_to(support, (len(grids), *support.shape))
    for step, logits in enumerate(net.iterate(examples, grids, limit), 1):
        features, prior = _observe(logits, empty, prior)
        if np.all(features[:, 0] == 0) and np.all(
            net.readiness(features) >= HALT_THRESHOLD
        ):
            return np.where((prior > 0.5) & empty, 3, grids), step
    return None, limit


def neural(net, scene):
    verified, _ = recurse(net, scene.examples, scene.examples[..., 0])
    if verified is None or not np.array_equal(verified, scene.examples[..., 1]):
        return
    prediction, _ = recurse(net, scene.examples, scene.query)
    if prediction is not None:
        proposal = scene.restore(prediction)
        if proposal is not None:
            yield proposal


def _unique(predictions):
    known = set()
    for grid in predictions:
        key = (grid.shape, grid.tobytes())
        if key not in known:
            known.add(key)
            yield grid


def _base(search, model):
    candidates = search.run(base_only=True)
    return [h.output for h in arc._rank(search, candidates, model)]


def proposals(demo, question, ranker, net):
    xs, ys, q = arc._validated(demo, question)
    s = arc._Search(xs, ys, q, float("inf"), lambda: False)
    t0 = time.process_time_ns()
    views = list(scenes(s))
    t1 = time.process_time_ns()
    plain = list(_unique(p for view in views for p in classical(view)))
    t2 = time.process_time_ns()
    learned = list(_unique(p for view in views for p in neural(net, view)))
    t3 = time.process_time_ns()
    base = _base(s, ranker)
    return {
        "eligible": bool(views),
        "adapters": len(views),
        "encode": (t1 - t0) / 1e6,
        "bfs_ms": (t2 - t1) / 1e6,
        "trm_ms": (t3 - t2) / 1e6,
        "base": base,
        "bfs": plain,
        "trm": learned,
    }


def _evaluate(tasks, ranker, net):
    rows = {}
    for key, task in tasks.items():
        predictions = [
            proposals(task["train"], question["input"], ranker, net)
            for question in task["test"]
        ]
        # The complete set of proposals for every query is frozen before scoring.
        for row, question in zip(predictions, task["test"], strict=True):
            expected = np.asarray(question["output"])
            for method in ("base", "bfs", "trm"):
                outputs = row[method]
                row[method + "_n"] = len(outputs)
                row[method] = next(
                    (
                        k
                        for k, grid in enumerate(outputs, 1)
                        if np.array_equal(grid, expected)
                    ),
                    0,
                )
        rows[key] = predictions
    return rows


def summarize(rows):
    flat = [row for task in rows.values() for row in task]
    eligible = [r for r in flat if r["eligible"]]

    def solved(method, limit=1):
        return {
            key
            for key, task in rows.items()
            if all(0 < r[method] <= limit for r in task)
        }

    def merged(method):
        return sum(
            all(r["base"] == 1 or (not r["base_n"] and r[method] == 1) for r in task)
            for task in rows.values()
        )

    report = {
        "tasks": len(rows),
        "questions": len(flat),
        "eligible_questions": len(eligible),
        "adapter_count": sum(r["adapters"] for r in flat),
        "encode_cpu_ms": _percentiles([r["encode"] for r in eligible])
        if eligible
        else {},
    }
    for method in ("base", "bfs", "trm"):
        exact = solved(method)
        oracle = solved(method, 10**6)
        stats = {
            "questions_answered": sum(r[method + "_n"] > 0 for r in flat),
            "questions_exact": sum(r[method] == 1 for r in flat),
            "tasks_exact": len(exact),
            "tasks_top3": len(solved(method, 3)),
            "tasks_oracle": len(oracle),
        }
        if method != "base":
            other = "bfs" if method == "trm" else "trm"
            stats.update(
                {
                    "task_ids_train_exact": sorted(exact),
                    "unique_vs_other_oracle": sorted(oracle - solved(other, 10**6)),
                    "unique_vs_base_oracle": sorted(oracle - solved("base", 10**6)),
                    "base_then_fallback_exact": merged(method),
                    "search_cpu_ms_eligible": _percentiles(
                        [r[method + "_ms"] for r in eligible]
                    )
                    if eligible
                    else {},
                    "search_total_cpu_ms": round(
                        sum(r[method + "_ms"] for r in eligible), 3
                    ),
                }
            )
        report[method] = stats
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--models", type=Path, default=Path("models"))
    p.add_argument("--out", type=Path, default=Path("reports/arc-transfer.json"))
    args = p.parse_args()
    net = Recursor(args.models / WEIGHTS)
    solver = arc.Solver(args.models)
    if not solver.model:
        raise ValueError("Train the ARC ranker first")
    tasks = load("train")
    report = dict(
        source="ARC-AGI-1 data/training",
        subset="train",
        seed=SEED,
        task_digest=fingerprint(tasks),
        official_evaluation=False,
        frozen_models={
            name: hashlib.sha256((args.models / name).read_bytes()).hexdigest()
            for name in (WEIGHTS, arc.MODEL)
        },
        steps=LIMIT,
        halt_threshold=HALT_THRESHOLD,
        max_bfs_masks=len(MASKS),
        system=platform.system(),
        python=sys.version.split()[0],
        numpy=np.__version__,
        **summarize(_evaluate(tasks, solver.model, net)),
    )
    text = json.dumps(report, indent=2, ensure_ascii=False) + "\n"
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(text, encoding="utf8")
    print(text, end="")


if __name__ == "__main__":
    main()
