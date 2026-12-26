"""CPU training and evaluation for an optional within-operation ranker."""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from bench.deskwork import trajectory
from bench.deskwork.language import PHRASES
from shira.semantic import Meaning
from shira.work_meaning import (
    ROLE,
    WorkMeaning,
    _symbolic,
    clauses,
    encode,
    lexical,
    normalized,
    signature,
    unit,
)
from shira.work_policy import WorkPolicy

LABELS = tuple(f"{s}.{k}" for s, parts in PHRASES.items() for k in parts)
MODEL = Path(".local/models")
BASE = Path("models/desk.npz")
WEIGHTS = Path("models/work_meaning.npz")


def cases(wording, n=144, split="test"):
    options = {"train": (0, 1), "dev": (2,), "test": (3,)}[split]
    offset = {"train": 101, "dev": 310000, "test": 520000}[split]
    for i in range(n):
        scene = i % 6 * 4 + options[(i // 6) % len(options)]
        yield list(
            trajectory(scene, offset + i, rows=24 + (i * 37) % 1977, wording=wording)
        )


def observed_templates(count):
    """Mine associations from public training observations alone (wordings 0–2)."""
    stats = defaultdict(Counter)
    lines = set()
    for w in range(3):
        for path in cases(w, count, "train"):
            state = path[-1][0]
            sources = {
                k: set(
                    map(
                        normalized,
                        clauses(state["task"] if k == "task" else state["facts"][k]),
                    )
                )
                for k in set(ROLE.values())
            }
            for _, choice in path:
                _, op, *arg = choice.split(".")
                if op in ROLE:
                    for s in sources[ROLE[op]]:
                        stats[op, s][op + "." + arg[0]] += 1
                        lines.add(s)
    selected = defaultdict(list)
    for (_, s), counter in sorted(stats.items()):
        if len(counter) == 1 and sum(counter.values()) >= 8 and len(s.split()) > 1:
            selected[s].append(next(iter(counter)))
    return selected, lines


def calibrate(held, target, raw, seed=81):
    """Calibrate confidence for choices within a stage, with same-source distractors.

    The neural/lexical score is leave-one-out. The language features were
    developed on this dictionary. This is fitting data, not a test result.
    """
    owners = np.array([label.split(".", 1)[0] for label in LABELS])
    roles = owners[target.argmax(1)]
    rng = np.random.default_rng(seed)
    relations = []
    for text, stage in zip(raw, roles, strict=True):
        line = text.casefold().replace("ё", "е")
        rel = {
            s + "." + k: v
            for s in ROLE
            if ROLE[s] == ROLE[stage]
            for k, v in _symbolic(s, line).items()
        }
        relations.append([rel.get(label, 0) for label in LABELS])
    analytic = np.array(relations, dtype=np.float64)
    blocks = []
    for stage in ROLE:
        ids = np.flatnonzero(roles == stage)
        cols = np.flatnonzero(owners == stage)
        distractors = [
            np.flatnonzero(roles == st)
            for st in ROLE
            if st != stage and ROLE[st] == ROLE[stage]
        ]
        source = np.column_stack(
            [np.tile(ids, 12)] + [rng.choice(d, len(ids) * 12) for d in distractors]
        )
        goals = np.tile(target[np.ix_(ids, cols)].argmax(1), 12)
        blocks.append((held[source][:, :, cols], analytic[source][:, :, cols], goals))

    def pooled(learned, symbolic):
        scores = []
        truth = []
        for x, y, goals in blocks:
            values = (learned * x + symbolic * y).max(1)
            values -= values.max(1, keepdims=True)
            scores.append(
                np.pad(
                    values, ((0, 0), (0, 6 - values.shape[1])), constant_values=-500.0
                )
            )
            truth.append(goals)
        return np.vstack(scores), np.concatenate(truth)

    def fit(alpha):
        scores, truth = pooled(1, alpha)
        positives = scores[np.arange(len(scores)), truth]
        beta = 4.0
        for _ in range(20):
            prob = np.exp(beta * scores)
            prob /= prob.sum(1, keepdims=True)
            mean = (prob * scores).sum(1)
            grad = (mean - positives).sum() + beta * 0.1 * (1 + alpha**2)
            curvature = (prob * (scores - mean[:, None]) ** 2).sum() + 0.1 * (
                1 + alpha**2
            )
            step = grad / curvature
            beta = float(np.clip(beta - step, 0.2, 16.0))
            if abs(step) < 1e-6:
                break
        loss = (
            np.log(np.exp(beta * scores).sum(1)) - beta * positives
        ).sum() + 0.05 * beta**2 * (1 + alpha**2)
        return float(loss), beta, beta * alpha

    _, neural, symbolic = min(fit(float(alpha)) for alpha in np.linspace(0.2, 2.0, 19))
    weights = np.array([neural, symbolic], np.float32)
    stats = {}
    for name, (a, b) in {
        "learned": (1, 0),
        "analytic": (0, 1),
        "combined": weights,
    }.items():
        logits, gold = pooled(a, b)
        good = logits.argmax(1) == gold
        unique = (logits == 0).sum(1) == 1
        stats[name] = round(float(np.mean(good & unique)), 5)
    return weights, stats


def train(model, out, source_count=300):
    if out.exists() or out.is_symlink():
        raise FileExistsError(out)
    anchors, seen = observed_templates(source_count)
    raw = []
    sentences = []
    targets = []
    for stage, groups in PHRASES.items():
        for kind, examples in groups.items():
            for sentence in examples:
                sentences.append(normalized(sentence.casefold().replace("ё", "е")))
                raw.append(sentence)
                targets.append([stage + "." + kind])
    n = len(sentences)
    for sentence in sorted(seen):
        sentences.append(sentence)
        targets.append(anchors.get(sentence, []))
    Y = np.zeros((len(sentences), len(LABELS)), dtype="f4")
    for i, keys in enumerate(targets):
        for label in keys:
            Y[i, LABELS.index(label)] = 1
    vectors = encode(model, sentences)
    center = vectors.mean(0)
    dense = unit(vectors - center)
    codes = [lexical(t) for t in sentences]
    vocabulary = np.array(sorted(set().union(*codes)), dtype=np.uint32)
    lexical_mat = np.zeros((len(sentences), len(vocabulary)), dtype="f4")
    for i, keys in enumerate(codes):
        lexical_mat[i, np.searchsorted(vocabulary, keys)] = 1.0
    idf = np.log((len(sentences) + 1) / (1 + lexical_mat.sum(0))) + 1
    lexical_mat = unit(lexical_mat * idf)
    K = 0.46 * (dense @ dense.T) + 0.54 * (lexical_mat @ lexical_mat.T)
    K.flat[:: len(K) + 1] += 0.24
    inv = np.linalg.inv(K)
    A = inv @ Y
    held = Y - A / np.diag(inv)[:, None]
    loo = float(np.mean(held[:n].argmax(1) == Y[:n].argmax(1)))
    scale, fit_acc = calibrate(held[:n], Y[:n], raw)
    bank = [
        (signature(s), LABELS.index(label))
        for s, keys in sorted(anchors.items())
        for label in keys
    ]
    params = {
        "version": np.array(1, "u1"),
        "scale": scale,
        "labels": np.asarray(LABELS),
        "center": center,
        "terms": vocabulary,
        "idf": idf.astype("f2"),
        "meaning": (0.46 * dense.T @ A).astype("f2"),
        "lexical": (0.54 * lexical_mat.T @ A).astype("f2"),
        "known": np.asarray([k for k, _ in bank], "u8"),
        "columns": np.asarray([c for _, c in bank], "u1"),
    }
    with out.open("xb") as f:
        np.savez_compressed(f, **params)
    return {
        "examples": n,
        "actions": len(LABELS),
        "seen_clauses": len(seen),
        "known_associations": len(bank),
        "vocabulary": len(vocabulary),
        "fit_scales": scale.tolist(),
        "fit_within_stage_top1": fit_acc,
        "linear_loo_top1": round(loo, 5),
        "bytes": out.stat().st_size,
        "training_cases_per_wording": source_count,
    }


def evaluate(policy, paths, *, threshold=0.65):
    errors = Counter()
    changes = Counter()
    below = Counter()
    accepted_wrong = Counter()
    stage_errors = Counter()
    abstained = 0
    total = 0
    times = []
    exact = 0
    certain = 0
    correct = 0
    all_steps = 0
    for path in paths:
        policy.reset()
        perfect = accepted = True
        start = time.process_time_ns()
        for state, gold in path:
            suggestion = policy.suggest(state)
            candidate = suggestion["candidate"] if suggestion else None
            score = suggestion["confidence"] if suggestion else 0.0
            stage = gold.split(".")[1]
            total += 1
            if candidate != gold:
                errors[stage] += 1
                perfect = False
                changes[(gold, candidate)] += 1
                if score >= threshold:
                    accepted_wrong[stage] += 1
                if not candidate:
                    abstained += 1
                elif candidate.split(".")[1] != stage:
                    stage_errors[stage] += 1
            elif score >= threshold:
                correct += 1
            if score < threshold:
                accepted = False
                below[stage] += 1
            all_steps += int(candidate == gold)
        times.append((time.process_time_ns() - start) / 1e6)
        exact += int(perfect)
        certain += int(perfect and accepted)
    return {
        "total": total,
        "correct": all_steps,
        "accepted_correct": correct,
        "accuracy": round(all_steps / total, 5),
        "accepted_wrong": sum(accepted_wrong.values()),
        "wrong_by_stage": dict(errors),
        "stage_switch_errors": sum(stage_errors.values()),
        "abstained": abstained,
        "below_gate": sum(below.values()),
        "below_by_stage": dict(below),
        "traces": len(times),
        "exact_traces": exact,
        "accepted_traces": certain,
        "cpu_ms_median": round(statistics.median(times), 3),
        "cpu_ms_p95": round(float(np.percentile(times, 95)), 3),
        "confusions": [[a, b, count] for (a, b), count in changes.most_common(12)],
    }


def checksum(file):
    with file.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def file_sessions(policy, root, threshold=0.65):
    """Autonomous closed-loop test against synthetic files with a separate grader."""
    import tempfile

    from shira.deskwork import Deskwork, scenarios
    from shira.deskwork.folder import _directory

    root = _directory(root)
    timing = []
    steps = checks = passed = stopped = 0
    for index, spec in enumerate(scenarios()):
        policy.reset()
        with tempfile.TemporaryDirectory(dir=root, prefix="office-trial-") as workspace:
            start = time.process_time_ns()
            d = Deskwork.create(workspace, spec["id"], 790000 + index, 240, wording=3)
            obs = d.observe()
            while obs["status"] == "active" and obs["steps"] < 64:
                suggestion = policy.suggest(obs)
                if not suggestion or suggestion["confidence"] < threshold:
                    stopped += 1
                    break
                obs = d.step(suggestion["candidate"], revision=obs["revision"])
                steps += 1
                if not obs["ok"]:
                    break
            if obs["status"] == "done":
                review = d.check()
                passed += int(review["ok"])
                checks += sum(int(c["ok"]) for c in review["checks"])
            timing.append((time.process_time_ns() - start) / 1e6)
    policy.reset()
    return {
        "wording": 3,
        "rows": 240,
        "sessions": len(timing),
        "verified": passed,
        "passed_checks": checks,
        "operations": steps,
        "stopped": stopped,
        "cpu_ms_median": round(statistics.median(timing), 3),
        "cpu_ms_p95": round(float(np.percentile(timing, 95)), 3),
    }


def benchmark(model, base, weights, n=144, controls=48, root=None):
    policy = WorkMeaning(WorkPolicy(base), weights, model)
    report = {
        "gate": 0.65,
        "method": "Gold histories, 29 decisions per trace. All decisions must be correct and meet the gate for a trace to count as accepted.",
        "split": "bench.train_work test seeds 520000+i, six profiles. Public wording 3 was used in development. Counts measure generated examples, not unique linguistic variants.",
        "timing": "Process CPU milliseconds per trace, cache reset per trace, warm model, excludes trajectory generation.",
        "sha256": {"desk": checksum(base), "value_ranker": checksum(weights)},
        "base": {},
        "reranked": {},
    }
    for w in range(4):
        for method, policy0 in (("base", policy.policy), ("reranked", policy)):
            result = evaluate(policy0, cases(w, n))
            report[method][str(w)] = result
            print(
                f"{method} wording {w} accepted {result['accepted_traces']}/{n}",
                flush=True,
            )
    if root is not None:
        report["closed_loop"] = file_sessions(policy, root)
    if controls:
        report["controls"] = {
            "wording": 3,
            "split": "dev, seeds 310000+i",
            "results": {},
        }
        for part in (
            "embedding",
            "lexical",
            "learned",
            "analytic",
            "no-anchors",
            "full",
        ):
            policy.parts = part
            result = evaluate(policy, cases(3, controls, "dev"))
            report["controls"]["results"][part] = result
            print(f"{part} accepted {result['accepted_traces']}/{controls}", flush=True)
    policy.reset()
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--train",
        action="store_true",
        help="create fresh weights on phrasing 0 through 2",
    )
    p.add_argument("--base", type=Path, default=BASE)
    p.add_argument("--model", type=Path, default=MODEL)
    p.add_argument("--weights", type=Path, default=WEIGHTS)
    p.add_argument("--cases", type=int, default=144)
    p.add_argument("--controls", type=int, default=48)
    p.add_argument(
        "--root",
        type=Path,
        help="optional existing parent for temporary synthetic file sessions",
    )
    p.add_argument("--report", type=Path, help="fresh aggregate JSON report")
    a = p.parse_args()
    if a.cases < 1 or a.controls < 0:
        p.error("invalid test size")
    for out in (a.report, a.weights if a.train else None):
        if out and (out.exists() or out.is_symlink()):
            p.error("choose a new output path")
    if a.report and a.report.resolve() == a.weights.resolve():
        p.error("weights and report require different paths")
    model = Meaning(a.model)
    details = train(model, a.weights) if a.train else None
    report = benchmark(model, a.base, a.weights, a.cases, a.controls, a.root)
    if details:
        report["training"] = details
    for file in (
        a.model / "semantic.onnx",
        a.model / "ru_tokens.json",
        a.model / "ru_table.npy",
        a.model / "ru_scale.npy",
    ):
        report["sha256"][file.name] = checksum(file)
    from bench.deskwork import language
    from shira import work_meaning as runtime
    from shira import work_policy

    for file in (
        Path(__file__),
        Path(runtime.__file__),
        Path(work_policy.__file__),
        Path(language.__file__),
    ):
        report["sha256"][file.parent.name + "/" + file.name] = checksum(file)
    data = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)
    if a.report:
        with a.report.open("x", encoding="utf-8") as f:
            f.write(data + "\n")
    else:
        print(data)


if __name__ == "__main__":
    main()
