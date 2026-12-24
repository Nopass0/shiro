"""Promote trained inference artifacts by validation, never by test performance."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import shutil
from pathlib import Path

import numpy as np

from . import pod
from .collect import git

FILES = {"draft": "draft.npz", "detector": "detector.onnx"}


def validate(kind, report, path=None):
    if kind not in FILES:
        raise ValueError(kind)
    history = report["history"]
    initial = history[0]
    if initial["step"] != 0 or not 0 < report["best_step"] <= history[-1]["step"]:
        raise ValueError("missing baseline or improvement")
    if kind == "draft":
        metric = lambda row: -row["score"]
        identity = [report[k] for k in ["train", "seed", "vocab"]]
        for split in ("own", "web"):
            count = initial[split]["all"]["n"]
            identity.append(count)
            if count < 300 or any(x[split]["all"]["n"] != count for x in history):
                raise ValueError("changed validation split")
        for row in history:
            expected = sum(
                w * (row[k]["all"]["nll"] - 2 * row[k]["matched"]["two"]["mean_extra"])
                for k, w in [("own", 0.25), ("web", 0.75)]
            )
            if not math.isclose(-metric(row), expected, abs_tol=1.0e-5):
                raise ValueError("invalid denoising score")
    else:
        metric = lambda row: row["f1"]
        identity = [report[k] for k in ["samples", "seed"]] + [initial["targets"]]
        if initial["targets"] < 300 or any(
            row["targets"] != initial["targets"] for row in history
        ):
            raise ValueError("changed validation split")
        for row in history:
            f1 = 2 * row["iou50"] / (row["targets"] + row["predicted"])
            if not math.isclose(metric(row), f1, abs_tol=0.00002):
                raise ValueError("invalid detection score")
    best = max(history, key=metric)
    if (
        not all(math.isfinite(metric(row)) for row in history)
        or best["step"] != report["best_step"]
        or metric(best) <= metric(initial)
    ):
        raise ValueError("checkpoint selection failed")
    if path:
        if hashlib.sha256(path.read_bytes()).hexdigest() != report["sha256"]:
            raise ValueError("wrong checksum")
        if kind == "draft":
            from shira.draft import Draft

            model = Draft(path)
            if sum(v.size for v in model.w.values()) != report["parameters"]:
                raise ValueError("truncated weights")
            logits = np.linspace(-1.0, 1.0, 248320, dtype=np.float32)
            model.propose([3, 5, 7], logits, 24)
        else:
            import onnx
            from onnx.numpy_helper import to_array

            from shira.detector import HEIGHT, WIDTH, Detector

            graph = onnx.load(path, load_external_data=False)
            onnx.checker.check_model(graph)
            if any(
                a.external_data or not np.isfinite(to_array(a)).all()
                for a in graph.graph.initializer
            ):
                raise ValueError("invalid model")
            det = Detector(path, 1)
            probe = det.net.run(
                None, {"image": np.zeros((1, 3, HEIGHT, WIDTH), np.float32)}
            )[0]
            if not np.isfinite(probe).all() or probe.shape != (
                1,
                12,
                HEIGHT // 4,
                WIDTH // 4,
            ):
                raise ValueError("bad detector output")
    return metric(best), identity


def collect(kind, names, publish=False, local=False):
    root = Path("runs/pod")
    candidates = []
    for name in names:
        if not re.fullmatch("[a-z0-9_-]+", name):
            raise ValueError(name)
        p = root / name / "training.json"
        if not local:
            if pod.job_status(name)["exit"] != 0:
                raise RuntimeError("job incomplete: " + name)
            pod.retrieve(name + "/training.json", p)
        report = json.loads(p.read_text(encoding="utf8"))
        score, identity = validate(kind, report)
        candidates.append((score, identity, name, report))
    src = FILES[kind]
    dst = Path("models") / src
    info = Path("reports") / (kind + ".json")
    best, identity, name, report = max(candidates, key=lambda item: item[0])
    if any(i != identity for _, i, _, _ in candidates):
        raise ValueError("incompatible candidates")
    if info.is_file():
        previous, prev_identity = validate(
            kind, json.loads(info.read_text(encoding="utf8")), dst
        )
        if prev_identity != identity:
            raise ValueError("incompatible validation")
        if previous >= best:
            print("keep previous", previous)
            return False
    path = root / name / src
    if not local:
        pod.retrieve(name + "/" + src, path, report["sha256"])
    validate(kind, report, path)
    for dest in [dst, info]:
        dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(".tmp")
    shutil.copyfile(path, tmp)
    os.replace(tmp, dst)
    tmp = info.with_suffix(".tmp")
    tmp.write_text(
        json.dumps(report, indent=1, ensure_ascii=False) + "\n", encoding="utf8"
    )
    os.replace(tmp, info)
    print("verified", kind, name, report["best_step"], best)
    if publish:
        paths = list(map(str, [dst, info]))
        git("add", "--", *paths)
        git(
            "commit",
            "--only",
            "-m",
            f"Promote validated {kind} weights from step {report['best_step']}",
            "--",
            *paths,
        )
        git("push", "origin", "HEAD:main")
    return True


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("kind", choices=FILES)
    p.add_argument("names", nargs="+")
    p.add_argument("--publish", action="store_true")
    p.add_argument("--local", action="store_true")
    collect(**vars(p.parse_args()))
