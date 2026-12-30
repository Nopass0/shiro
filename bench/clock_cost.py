"""Single-thread CPU cost of a preassembled gradient update, no gradient clipping."""

import argparse
import gc
import json
import math
import platform
import random
import statistics
import time
from collections import defaultdict
from pathlib import Path

import torch

from bench.clock_native import NativeClock
from shira.row_clock import RowClock


def tensor_bytes(ts):
    return sum(t.numel() * t.element_size() for t in ts if torch.is_tensor(t))


def describe(ns):
    us = sorted(t / 1000 for t in ns)
    return {
        "median_us": round(statistics.median(us), 2),
        "p95_us": round(us[math.ceil(0.95 * len(us)) - 1], 2),
    }


def run(lib, n, active, d, repeats, seed):
    assert 0 < active <= n and d > 0 and repeats > 0
    torch.manual_seed(seed)
    rng = random.Random(seed)
    shape = (n, d)
    opts = {
        "adamw": torch.optim.AdamW,
        "sparse_adam": torch.optim.SparseAdam,
        "row_torch": lambda p, lr: RowClock(p, lr=lr, packing="int8"),
        "row_rust": lambda p, lr: NativeClock(p, lr=lr, packing="int8", library=lib),
    }
    rows = {}
    for key, method in opts.items():
        w = torch.nn.Parameter(torch.zeros(shape, dtype=torch.float32))
        rows[key] = (w, method([w], lr=0.0035))
    grad = torch.zeros(shape)
    times = defaultdict(list)
    wall = defaultdict(list)
    order = list(rows)
    for i in range(repeats + 5):
        # Same data for every method. Use a different random subset every step.
        indices = torch.tensor(sorted(rng.sample(range(n), active)), dtype=torch.long)
        values = torch.randn(active, d)
        g_sparse = torch.sparse_coo_tensor(
            indices[None], values, shape, is_coalesced=True
        )
        grad.zero_()
        grad.index_copy_(0, indices, values)
        rng.shuffle(order)
        for method in order:
            w, opt = rows[method]
            w.grad = grad if method == "adamw" else g_sparse
            start = time.perf_counter_ns()
            cpu = time.thread_time_ns()
            opt.step()
            elapsed = time.thread_time_ns() - cpu
            real = time.perf_counter_ns() - start
            if i >= 5:
                times[method].append(elapsed)
                wall[method].append(real)
        assert torch.equal(values, grad.index_select(0, indices))
    summary = {"shape": list(shape), "active": active, "repeats": repeats}
    for key, (w, opt) in rows.items():
        assert torch.isfinite(w).all() and w.count_nonzero() > 0
        summary[key] = {
            "thread": describe(times[key]),
            "wall": describe(wall[key]),
            "state_bytes": tensor_bytes(opt.state[w].values()),
        }
    return summary


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("library", type=Path)
    ap.add_argument("--out", type=Path, default=Path("reports/row_clock_cost.json"))
    ap.add_argument("--repeats", type=int, default=101)
    a = ap.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    info = {
        "arch": platform.machine(),
        "pytorch": str(torch.__version__),
        "cpu": next(
            (
                x.split(":", 1)[1].strip()
                for x in Path("/proc/cpuinfo").read_text().splitlines()
                if x.startswith("model name")
            ),
            "unknown",
        ),
        "warmup": 5,
        "threads": 1,
        "scope": "Shuffled optimizer step only. Prebuilt dense or coalesced COO gradients. Times are per call. Not a quality comparison.",
        "seed": 19491,
        "cases": [],
    }
    for n, sizes in ((8192, (8, 32, 256, 1700, 8192)), (262144, (32, 1700))):
        for k in sizes:
            gc.collect()
            case = run(a.library, n, k, 64, a.repeats, info["seed"])
            info["cases"].append(case)
            print(
                n,
                k,
                {
                    key: x["thread"]["median_us"]
                    for key, x in case.items()
                    if isinstance(x, dict)
                },
                flush=True,
            )
    a.out.write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
