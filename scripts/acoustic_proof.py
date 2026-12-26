"""Build a public receipt for completed runs and publish only the selected adapter.

No signed URLs, raw audio files, cloud machine IDs, or private dataset paths are
included. The receipt includes per-step losses so the selection is auditable.
"""

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def collect(root, selected, dest, report, pattern=("*",)):
    paths = sorted({p for key in pattern for p in root.glob(key + "/report.json")})
    runs = {}
    for p in paths:
        job = p.parent.name
        doc = json.loads(p.read_text("utf8"))
        if "trainable" not in doc or "corpus" not in doc:
            continue
        cfg = doc["config"]
        sha = doc.get("sha256")
        if not sha:
            # The base model can win. In that case no delta should be used.
            if doc["best"]["step"] or (p.parent / "delta.npz").is_file():
                raise ValueError(job + " missing receipt")
        elif digest(p.parent / "delta.npz") != sha:
            raise ValueError(job + " digest")
        opt = (
            "optimizer",
            "steps",
            "every",
            "patience",
            "batch",
            "lr",
            "depth",
            "rank",
            "books",
            "styles",
            "local",
            "jitter",
            "dropout",
            "reference",
            "limit",
            "stride",
            "seed",
            "paired",
            "coarse_weight",
            "warm",
            "resume",
            "consistency",
        )
        runs[job] = {
            "settings": {k: v for k, v in cfg.items() if k in opt},
            "training_examples": doc["train"],
            "validation_examples": doc["valid"],
            "secondary_examples": doc.get("valid_extra", 0),
            "metric": doc.get("metric", "batch-mean-v1"),
            "trainable": doc["trainable"],
            "data_sha256": doc["corpus"],
            "weights_sha256": sha,
            "base": doc["scores"][0],
            "best": doc["best"],
            "last_step": doc["scores"][-1]["step"],
            "trace_columns": ["step", "objective", "coarse", "end", "errors", "fit"],
            "trace": [
                [
                    row[k]
                    for k in ("step", "objective", "coarse", "end", "errors", "fit")
                ]
                for row in doc["scores"]
            ],
        }
    run = runs[selected]
    delta = root / selected / "delta.npz"
    with np.load(delta, allow_pickle=False) as pack:
        names = pack.files
        if not all(name == "styles" or name.startswith("layers.") for name in names):
            raise ValueError("invalid delta names")
        n = sum(pack[key].size for key in names)
        if n != run["trainable"] or not all(
            np.isfinite(pack[key]).all() for key in names
        ):
            raise ValueError("invalid parameter count or non-finite values")
        if not any(np.any(pack[k]) for k in names if k.endswith(".b")):
            raise ValueError("no update")
    dest.parent.mkdir(exist_ok=True, parents=True)
    tmp = dest.with_suffix(".part")
    shutil.copyfile(delta, tmp)
    if digest(tmp) != run["weights_sha256"]:
        raise ValueError("copy error")
    tmp.replace(dest)
    data = {
        "base_model": "OpenMOSS MOSS-TTS-Nano",
        "selected": selected,
        "count": len(runs),
        "description": "Teacher-forced objective on held-out sequences, lower is better within the same corpus, loss weights and evaluation protocol. This is separate from free-running speech quality.",
        "checkpoint": dest.name,
        "sha256": digest(dest),
        "runs": runs,
    }
    report.parent.mkdir(exist_ok=True, parents=True)
    report.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", "utf8")
    print(
        selected,
        len(runs),
        n,
        run["base"]["objective"],
        run["best"]["objective"],
        digest(dest),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path("runs/pod"))
    p.add_argument("--selected", required=True)
    p.add_argument("--dest", type=Path, default=Path("models/nano.npz"))
    p.add_argument("--report", type=Path, default=Path("reports/acoustic_v1.json"))
    p.add_argument("--pattern", nargs="+", default=["*"])
    collect(**vars(p.parse_args()))
