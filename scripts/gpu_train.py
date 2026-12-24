"""Runs inside a disposable GPU container. Does not need private credentials."""

from __future__ import annotations
import sys, subprocess, json, shutil, time, os
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor


def run(*args):
    subprocess.run([sys.executable, "-u", "-m", *map(str, args)], check=True)


def prepare():
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("no CUDA")
    print(
        "device",
        torch.cuda.get_device_name(0),
        torch.__version__,
        "python",
        sys.version,
    )
    run(
        "pip",
        "install",
        "--no-cache-dir",
        "--disable-pip-version-check",
        "requests>=2.32,<3",
        "zstandard>=0.23,<1",
        "tokenizers==0.22.2",
        "safetensors>=0.5,<1",
        "numpy>=1.26,<3",
    )
    with ThreadPoolExecutor(2) as pool:
        base = pool.submit(run, "scripts.fetch_base")
        web = pool.submit(run, "scripts.get_data", "text", "qa", "dialog")
        web.result()
        base.result()
    run("shira.corpus")
    print("prepared", flush=True)


def train(
    name,
    optimizer,
    lr,
    steps,
    every,
    rank=12,
    own=0.12,
    batch=12,
    init=None,
    modules=("qkv", "out", "down"),
):
    out = Path("runs") / name
    out.mkdir(parents=True, exist_ok=True)
    args = [
        "--device",
        "cuda",
        "--steps",
        steps,
        "--lr",
        lr,
        "--batch",
        batch,
        "--val-rounds",
        12,
        "--rank",
        rank,
        "--optimizer",
        optimizer,
        "--out",
        out,
        "--own",
        own,
        "--every",
        every,
        "--modules",
        *modules,
        "--demo",
    ]
    if init:
        args += ["--init", init]
    run("shira.train_text", *args)
    report = json.loads((out / "training.json").read_text())
    score = min(h["score"] for h in report["history"])
    print(
        "DONE", name, report["best_step"], score, "allocated", report["max_allocated"]
    )
    return score


def main():
    if len(sys.argv) == 1 or sys.argv[1] == "prepare":
        prepare()
        if len(sys.argv) > 1:
            return
    if len(sys.argv) == 1 or sys.argv[1] == "trials":
        scores = {}
        for name, opt, lr in [
            ("proj", "shira", 0.00016),
            ("adam", "adamw", 0.00016),
            ("fact", "adafactor", 0.008),
        ]:
            scores[name] = train(name, opt, lr, 800, 200)
        print("TRIALS", scores)
        Path("runs/scores.json").write_text(json.dumps(scores))
    elif sys.argv[1] == "fit":
        scores = json.loads(Path("runs/scores.json").read_text())
        best = min(scores, key=scores.get)
        opt, lr = {
            "proj": ("shira", 0.00016),
            "adam": ("adamw", 0.00016),
            "fact": ("adafactor", 0.008),
        }[best]
        train("fit", opt, lr, 16300, 500, own=0.095)
    else:
        raise ValueError(sys.argv[1])


if __name__ == "__main__":
    main()
