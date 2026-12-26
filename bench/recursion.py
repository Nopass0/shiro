"""Single-core, batch-one test of the synthetic recursive grid model."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import time
from collections import Counter, deque
from pathlib import Path

import numpy as np

from shira.train_recursion import (
    COMBINED,
    DIRECTIONS,
    ENCODER,
    HALT_DIM,
    HALT_THRESHOLD,
    HALT_WIDTH,
    HIDDEN,
    SEEN,
    STEPS,
    D,
    Recursor,
    generate,
)

SEED = 968417
BUDGETS = (1, 2, 4, 8, 16)
ADAPTIVE = (8, 32)
SETS = (
    ("familiar_7", SEEN, 7),
    ("combined_7", COMBINED, 7),
    ("familiar_11", SEEN, 11),
    ("combined_11", COMBINED, 11),
)


def _check_generator(cases):
    """Independent queue expansion checks the synchronous task renderer."""
    for query, expected, rule, dist in zip(
        cases.question, cases.answer, cases.rules, cases.distance, strict=True
    ):
        visited = np.full(query.shape, -1, np.int32)
        seeds = np.argwhere(query == 2)
        frontier = deque(map(tuple, seeds.tolist()))
        visited[query == 2] = 0
        while frontier:
            y, x = frontier.popleft()
            for i, (dy, dx) in enumerate(DIRECTIONS):
                if not rule & (1 << i):
                    continue
                r, c = y + dy, x + dx
                if (
                    0 <= r < len(query)
                    and 0 <= c < len(query)
                    and query[r, c] != 1
                    and visited[r, c] < 0
                ):
                    visited[r, c] = visited[y, x] + 1
                    frontier.append((r, c))
        reference = np.where((visited >= 0) & (query == 0), 3, query)
        if not np.array_equal(reference, expected) or not np.array_equal(visited, dist):
            raise RuntimeError("The two task renderers disagree")


def _cost(side, count, head_checks):
    """MACs of dense layers. Pooling, nonlinearities and encoding are timed separately by the full call."""
    context = 4 * (12 * ENCODER + ENCODER * D)
    recursion = side * side * (2 * ((3 + 3 * D) * HIDDEN + HIDDEN * D) + D)
    halt = HALT_DIM * HALT_WIDTH + HALT_WIDTH
    return context + recursion * count + halt * head_checks


def _digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _percentiles(values):
    return {
        key: round(float(value), 3)
        for key, value in zip(
            ("p50", "p95"), np.percentile(values, [50, 95]), strict=True
        )
    }


def _control(model, examples, query, answer):
    result = {str(t): 0 for t in BUDGETS}
    for i in range(0, len(query), 48):
        q = query[i : i + 48]
        for t, z in enumerate(model.iterate(examples[i : i + 48], q, max(BUDGETS)), 1):
            if t in BUDGETS:
                prediction = np.where((q == 0) & (z > 0), 3, q)
                result[str(t)] += int(
                    (prediction == answer[i : i + 48]).all(axis=(1, 2)).sum()
                )
    return result


def _measure(model, cases):
    choices = [(t, False) for t in BUDGETS] + [(t, True) for t in ADAPTIVE]
    runs = {k: [] for k in choices}
    for t, adapt in choices:
        model.predict(cases.examples[0], cases.question[0], t, adapt)
    for i, (examples, query) in enumerate(
        zip(cases.examples, cases.question, strict=True)
    ):
        offset = i % len(choices)
        for config in choices[offset:] + choices[:offset]:
            # Rotate timing order. No target or generator parameters are passed.
            wall = time.perf_counter_ns()
            cpu = time.process_time_ns()
            prediction, steps, confidence, accepted, checks = model.predict(
                examples, query, *config
            )
            cpu_us = (time.process_time_ns() - cpu) / 1000
            wall_us = (time.perf_counter_ns() - wall) / 1000
            runs[config].append(
                (prediction, steps, confidence, accepted, checks, cpu_us, wall_us)
            )
    return runs


def evaluate(model, control, keys, side, count, seed):
    cases = generate(np.random.default_rng(seed), np.tile(keys, count), side)
    _check_generator(cases)
    runs = _measure(model, cases)
    expected = cases.answer
    active = expected == 3
    total = len(expected)
    results = {
        "side": side,
        "seed": seed,
        "tasks": total,
        "distinct_direction_masks": list(keys),
        "copy_exact": int((expected == cases.question).all(axis=(1, 2)).sum()),
        "steps_to_fill": _percentiles(cases.depth) | {"max": int(cases.depth.max())},
        "steps_to_fill_histogram": dict(sorted(Counter(cases.depth.tolist()).items())),
        "fixed": {},
        "adaptive": {},
    }
    for (budget, adaptive), observations in runs.items():
        proposed, steps, conf, ready, checks, cpu, wall = zip(
            *observations, strict=True
        )
        proposed = np.stack(proposed)
        steps = np.asarray(steps)
        ready = np.asarray(ready)
        conf = np.asarray(conf)
        equal = proposed == expected
        exact = equal.all(axis=(1, 2))
        early = steps < budget
        if np.any(early & ~ready):
            raise ValueError("Unqualified early exit")
        filled = proposed == 3
        f1 = (
            2
            * np.count_nonzero(filled & active)
            / max(1, np.count_nonzero(filled) + np.count_nonzero(active))
        )
        row = {
            "exact": int(exact.sum()),
            "accuracy": round(float(exact.mean()), 5),
            "cell_accuracy": round(float(equal.mean()), 5),
            "filled_cell_f1": round(float(f1), 5),
            "within_budget_by_distance": int((cases.depth <= budget).sum()),
            "ready": int(ready.sum()),
            "incorrect_ready": int((~exact & ready).sum()),
            "mean_confidence": round(float(conf.mean()), 5),
            "confidence_mse": round(float(((conf - exact) ** 2).mean()), 6),
            "cpu_us": _percentiles(cpu),
            "wall_us": _percentiles(wall),
            "steps_mean": round(float(steps.mean()), 3),
            "head_checks_mean": round(float(np.mean(checks)), 3),
            "dense_macs_mean": round(float(_cost(side, steps.mean(), np.mean(checks)))),
        }
        if adaptive:
            row.update(
                early=int(early.sum()),
                wrong_early=int((~exact & early).sum()),
                uncertain_at_budget=int((~ready & ~early).sum()),
                steps_histogram=dict(sorted(Counter(steps.tolist()).items())),
            )
        if budget == STEPS and not adaptive:
            row["by_mask"] = {
                str(mask): int(exact[cases.rules == mask].sum()) for mask in keys
            }
        results["adaptive" if adaptive else "fixed"][str(budget)] = row
    if control is not None:
        results["without_trace_supervision_exact"] = _control(
            control, cases.examples, cases.question, expected
        )
    # Matched distribution and query. The support is shifted to another rule.
    mismatched = np.roll(cases.examples, 1, axis=0)
    results["other_demonstrations_exact"] = _control(
        model, mismatched, cases.question, expected
    )
    return results


def stress_test(model):
    """Deterministic long paths expose the finite range of a recursion budget."""
    rows = []
    for side in (9, 11):
        sample = generate(np.random.default_rng(201910 + side), [15], side)
        path = np.zeros((side, side), np.uint8)
        path[1::2, :] = 1
        # Switch ends at each successive wall, leaving a single-cell opening.
        path[1::4, -1] = 0
        path[3::4, 0] = 0
        path[0, 0] = 2
        answer = np.where(path == 0, 3, path)
        length = int(np.count_nonzero(path != 1)) - 1
        for cap in (8, 32, 64):
            prediction, steps, score, ready, _ = model.predict(
                sample.examples[0], path, cap, True
            )
            rows.append(
                {
                    "side": side,
                    "distance": length,
                    "budget": cap,
                    "steps": steps,
                    "ready": ready,
                    "confidence": round(score, 5),
                    "missing": int(np.count_nonzero(prediction != answer)),
                    "exact": bool(np.array_equal(prediction, answer)),
                }
            )
    return rows


def symmetry_test(model):
    """The same source and demonstrations are rotated and reflected together."""
    cases = generate(np.random.default_rng(147831), np.arange(1, 16), 9)
    total = parity = exact = 0
    for examples, q, truth in zip(
        cases.examples, cases.question, cases.answer, strict=True
    ):
        original = None
        for mirror in (False, True):
            for k in range(4):
                support = np.rot90(examples, k, axes=(1, 2))
                query = np.rot90(q, k)
                answer = np.rot90(truth, k)
                if mirror:
                    support = support[:, :, ::-1]
                    query = query[:, ::-1]
                    answer = answer[:, ::-1]
                predicted, steps, _, _, _ = model.predict(support, query, 32, True)
                if original is None:
                    original = steps
                parity += int(steps == original)
                exact += int(np.array_equal(predicted, answer))
                total += 1
    return {
        "base_tasks": 15,
        "transformed": total,
        "side": 9,
        "budget": 32,
        "equal_steps": parity,
        "exact": exact,
    }


def run(args):
    model = Recursor(args.model)
    control = Recursor(args.control) if args.control else None
    if set(SEEN) & set(COMBINED):
        raise ValueError("Overlapping rule sets")
    report = {
        "scope": "Synthetic coloured propagation only. No ARC-AGI tasks were read.",
        "protocol": "Two examples and one query per task. New random instances, equal counts per rule. A second renderer validates all targets. Inputs to inference exclude the mask, distance and answer. Exact means all cells match.",
        "timing": "One CPU thread. Batch 1 with warmed weights, observations and readiness computation included, generation, reference checks and file reads excluded. Dense MACs count linear layers only.",
        "python": platform.python_version(),
        "numpy": np.__version__,
        "platform": platform.system(),
        "parameter_count": model.size,
        "model_bytes": args.model.stat().st_size,
        "model_sha256": _digest(args.model),
        "training_unroll": STEPS,
        "latent_width": D,
        "shared_hidden": HIDDEN,
        "threshold": HALT_THRESHOLD,
        "early_exit": "No changed cells since previous proposed answer and readiness score at or above threshold. Initial answer copies the input.",
        "cases_per_mask": args.per_mask,
        "groups": {},
    }
    if args.training:
        metadata = json.loads(args.training.read_text("utf8"))
        if metadata["model"]["sha256"] != report["model_sha256"]:
            raise ValueError("Training log does not match model")
        if args.control and metadata["control"]["sha256"] != _digest(args.control):
            raise ValueError("Control model mismatch")
        report["training"] = metadata
    if args.control:
        report["control_sha256"] = _digest(args.control)
    for i, (name, keys, side) in enumerate(SETS):
        group = evaluate(model, control, keys, side, args.per_mask, SEED + i)
        print(
            name,
            group["tasks"],
            "fixed",
            [row["exact"] for row in group["fixed"].values()],
            "adaptive",
            [
                (row["exact"], row["wrong_early"], row["steps_mean"])
                for row in group["adaptive"].values()
            ],
            flush=True,
        )
        report["groups"][name] = group
    report["serpentine_corridors"] = stress_test(model)
    report["symmetries"] = symmetry_test(model)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=Path("models/recursion.npz"))
    parser.add_argument("--control", type=Path)
    parser.add_argument("--training", type=Path)
    parser.add_argument("--per-mask", type=int, default=64)
    parser.add_argument("--out", type=Path, default=Path("reports/recursion.json"))
    options = parser.parse_args()
    if not 1 <= options.per_mask <= 512:
        parser.error("Use 1 to 512 tasks per direction mask")
    output = run(options)
    options.out.parent.mkdir(exist_ok=True, parents=True)
    options.out.write_text(json.dumps(output, indent=2) + "\n", encoding="utf8")
