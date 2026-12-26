"""Public CPU benchmark for the contextual reader. All output is aggregate."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from bench.work_meaning import (
    BASE,
    MODEL,
    WEIGHTS,
    cases,
    checksum,
    evaluate,
    file_sessions,
)
from shira.semantic import Meaning
from shira.work_policy import WorkPolicy
from shira.work_transfer import WorkTransfer

READER = Path("models/work_transfer.onnx")


def synthetic_control(model, net):
    """Independent of the natural training subset. One instruction per decision."""
    from bench.train_work_transfer import GROUPS, LABELS, NUM_LABELS, data, predict

    metrics = {}
    for family in ("contrast", "numbers"):
        rows = [(s, label) for s, label, group in data() if group == family]
        text, expected = zip(*rows, strict=True)
        t = time.process_time_ns()
        result = predict(net, model, text)
        dt = (time.process_time_ns() - t) / 1e6
        truth = np.array(expected)
        role = GROUPS[truth]
        raw = result[:, :NUM_LABELS]
        conditional = np.where(role[:, None] == GROUPS[None, :], raw, -np.inf)
        assert len(LABELS) + 1 == NUM_LABELS
        metrics[family] = {
            "count": len(rows),
            "predicted_label": int((truth == raw.argmax(1)).sum()),
            "predicted_stage": int((role == result[:, NUM_LABELS:].argmax(1)).sum()),
            "correct_with_stage_given": int((truth == conditional.argmax(1)).sum()),
            "cpu_ms": round(dt, 3),
        }
    return metrics


def study(model, checkpoints=None):
    """Train four independent readers with identical data and optimizer schedule."""
    import torch

    from bench.train_work_transfer import Reader, corpus, train_model

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    output = {
        "method": "Eight epochs, mixed natural clauses. Contrast pairs and numeric templates are withheld. Neural predictions only, no symbolic features.",
        "readers": {},
    }
    rows = corpus("natural")
    for depth in (-1, 0, 1, 3):
        if checkpoints is None:
            net, report = train_model(model, depth, epochs=8, rows=rows)
        else:
            from safetensors.torch import load_file

            stem = checkpoints / f"natural{depth}"
            report = json.loads(stem.with_suffix(".json").read_text())
            assert report["examples"] == len(rows)
            net = Reader(depth)
            net.load_state_dict(load_file(str(stem.with_suffix(".safetensors"))))
            net.eval()
        output["readers"][str(depth)] = {
            "training": report,
            "controls": synthetic_control(model, net),
        }
    return output


def benchmark(model, weights, base, prior, *, n=144, controls=36, root=None):
    policy = WorkTransfer(WorkPolicy(base), weights, model, priors=prior)
    report = {
        "method": "Gold histories from bench.deskwork. Correct trace requires all 29 decisions. Accepted trace also requires all confidences >= 0.65.",
        "timing": "Warm 1-thread CPU process milliseconds per complete 29-step trace. Reset before each trace. Excludes time to generate the synthetic trajectory.",
        "split": "bench.train_work test profile identifiers and seeds. Phrasing 3 was used in development.",
        "sha256": {
            "desk": checksum(base),
            "prior": checksum(prior),
            "reader": checksum(weights),
        },
        "gate": 0.65,
        "base": {},
        "transfer": {},
    }
    for w in range(4):
        for tag, current in (("base", policy.policy), ("transfer", policy)):
            result = evaluate(current, cases(w, n))
            report[tag][str(w)] = result
            print(
                f"{tag} wording {w} accepted {result['accepted_traces']}/{n} exact {result['exact_traces']}",
                flush=True,
            )
    if root is not None:
        report["closed_loop"] = file_sessions(policy, root)
    if controls:
        report["controls"] = {"wording": 3, "split": "dev", "results": {}}
        for name in ("reader", "clauses", "no-anchors", "full"):
            policy.parts = name
            result = evaluate(policy, cases(3, controls, "dev"))
            report["controls"]["results"][name] = result
            print(f"{name} accepted {result['accepted_traces']}/{controls}", flush=True)
    policy.reset()
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, default=MODEL)
    p.add_argument("--prior", type=Path, default=WEIGHTS)
    p.add_argument("--reader", type=Path, default=READER)
    p.add_argument("--base", type=Path, default=BASE)
    p.add_argument("--report", type=Path, required=True)
    p.add_argument(
        "--root",
        type=Path,
        help="existing parent for temporary synthetic file sessions",
    )
    p.add_argument("--cases", type=int, default=144)
    p.add_argument("--controls", type=int, default=36)
    p.add_argument(
        "--study",
        action="store_true",
        help="train and compare four architectures rather than benchmark the deployed reader",
    )
    a = p.parse_args()
    if a.cases < 1 or a.controls < 0:
        p.error("invalid case count")
    if a.report.exists() or a.report.is_symlink():
        p.error("choose a fresh report destination")
    model = Meaning(a.model, threads=1)
    if a.study:
        report = study(model)
    else:
        report = benchmark(
            model,
            a.reader,
            a.base,
            a.prior,
            n=a.cases,
            controls=a.controls,
            root=a.root,
        )
    from bench.deskwork import language, transfer
    from shira import work_meaning, work_policy, work_transfer

    scripts = [Path(__file__), Path(__file__).with_name("train_work_transfer.py")]
    scripts.extend(
        Path(mod.__file__)
        for mod in (work_transfer, work_meaning, work_policy, language, transfer)
    )
    report.setdefault("sha256", {}).update(
        {f"{f.parent.name}/{f.name}": checksum(f) for f in scripts}
    )
    for name in ("ru_tokens.json", "ru_table.npy", "ru_scale.npy"):
        report["sha256"][name] = checksum(a.model / name)
    with a.report.open("x", encoding="utf8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    main()
