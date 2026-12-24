"""Collect a completed experiment and optionally publish only a verified improvement."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
from pathlib import Path

from . import pod


def validate(path, report):
    import torch

    from shira.diffusion import Adapter

    if report["sha256"] != hashlib.sha256(path.read_bytes()).hexdigest():
        raise ValueError("Bad digest")
    weights = Adapter.open(path, block=report.get("mode") == "shifted")
    if not all(torch.isfinite(v).all().item() for v in weights.parameters()):
        raise ValueError("Non-finite adapter")
    if not any(
        p.abs().sum().item() > 0
        for n, p in weights.named_parameters()
        if n.endswith("_b")
    ):
        raise ValueError("Weights unchanged")
    if sum(v.numel() for v in weights.parameters()) != report["trainable"]:
        raise ValueError("shape mismatch")
    hist = report["history"]
    step = min(hist, key=lambda v: v["score"])
    if step["step"] != report["best_step"] or not 0 < step["score"] < hist[0]["score"]:
        raise ValueError("No measured improvement")
    for metric in ["own", "web"]:
        if not math.isfinite(step[metric]["nll"]) or step[metric]["tokens"] < 100:
            raise ValueError("insufficient validation")
    return step["score"]


def git(*args):
    subprocess.run(
        [
            "git",
            "-c",
            "user.name=Codex",
            "-c",
            "user.email=codex@users.noreply.github.com",
            *args,
        ],
        check=True,
    )


def promote(weights, report, dest, reportfile, publish=False):
    score = validate(weights, report)
    if reportfile.exists():
        prev = json.loads(reportfile.read_text(encoding="utf8"))
        if (
            prev.get("mode") != report.get("mode")
            or prev.get("k") != report.get("k")
            or prev["data"] != report["data"]
            or prev["history"][0]["web"]["tokens"]
            != report["history"][0]["web"]["tokens"]
        ):
            raise ValueError("cannot compare different validation sets")
        if score >= min(x["score"] for x in prev["history"]):
            return False
    for f in [dest, reportfile]:
        f.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".tmp")
    shutil.copyfile(weights, tmp)
    os.replace(tmp, dest)
    tmp = reportfile.with_suffix(".tmp")
    tmp.write_text(
        json.dumps(report, indent=1, ensure_ascii=False) + "\n", encoding="utf8"
    )
    os.replace(tmp, reportfile)
    print("verified improvement", score, dest, flush=True)
    if publish:
        paths = [str(dest), str(reportfile)]
        git("add", "--", *paths)
        git(
            "commit",
            "--only",
            "-m",
            f"Update verified Shira adapter, validation NLL {score:.4f}",
            "--",
            *paths,
        )
        git("push", "origin", "HEAD:main")
    return True


def collect(names, publish=False):
    root = Path("runs/pod")
    reports = {}
    for name in names:
        if not re.fullmatch("[a-z0-9_-]+", name):
            raise ValueError(name)
        for f in ["training.json", "examples.json"]:
            pod.retrieve(name + "/" + f, root / name / f)
        report = json.loads((root / name / "training.json").read_text(encoding="utf8"))
        best = min(x["score"] for x in report["history"])
        print(name, best, report["best_step"], flush=True)
        if report["best_step"] > 0:
            reports[name] = report
    if not reports:
        raise RuntimeError("no improved checkpoint")
    if (
        len(
            {
                (
                    r.get("mode"),
                    r.get("k"),
                    json.dumps(r["data"], sort_keys=True),
                    r["history"][0]["web"]["tokens"],
                )
                for r in reports.values()
            }
        )
        != 1
    ):
        raise ValueError("validators differ between candidates")
    name = min(
        reports, key=lambda name: min(x["score"] for x in reports[name]["history"])
    )
    report = reports[name]
    target = root / name / "best.safetensors"
    pod.retrieve(name + "/best.safetensors", target, report["sha256"])
    stem = "block" if report.get("mode") == "shifted" else "dialogue"
    return promote(
        target,
        report,
        Path(f"models/{stem}.safetensors"),
        Path(f"reports/{stem}.json"),
        publish,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("names", nargs="+")
    p.add_argument("--publish", action="store_true")
    a = p.parse_args()
    collect(a.names, a.publish)
