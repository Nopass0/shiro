"""Train a second refresh detector on unstructured and scattered nuisance motion."""

from __future__ import annotations

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from bench import motion_still_fit as pair
from bench.personal_timing_report import dump
from scripts import minecraft as fabric

SOURCE = Path("bench/FleckPairs.java")
WEIGHTS = Path("models/motion/fleck.bin")
REPORT = Path("reports/motion-fleck-fit.json")
SEED = 19107


def key(directory, row):
    digest = pair.sha(
        b"".join(
            p.read_bytes().replace(b"\r\n", b"\n") for p in [*pair.CLASSES, SOURCE]
        )
    )
    return directory / f"{digest[:12]}-{row['sha256'][:16]}-{SEED}.npz"


def load(directory, row):
    with np.load(key(directory, row), allow_pickle=False) as f:
        z = f["pairs"]
        if str(f["source"]) != row["sha256"] or str(f["sha256"]) != pair.sha(
            z.tobytes()
        ):
            raise ValueError("pair identity")
    if z.dtype != pair.DTYPE or z.shape != (
        row["count"] // pair.TICKS,
        pair.TICKS - 1,
        3,
    ):
        raise ValueError("layout")
    if (
        not np.isfinite(z["x"]).all()
        or z["mode"][..., 0].any()
        or (z["mode"] > 6).any()
        or (z["mode"][..., 1] != z["mode"][..., 2]).any()
        or z["live"][..., 2].any()
        or (z["live"][..., 0] != z["live"][..., 1]).any()
        or (z["live"][..., 0] != z["diff"][..., 0]).any()
    ):
        raise ValueError("counterfactual")
    return z


def collect(directory):
    directory.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=directory) as scratch:
        root = Path(scratch)
        fabric.compile_sources([*pair.CLASSES, SOURCE], root, [])
        for row in pair.rows("train") + pair.rows("dev"):
            path = key(directory, row)
            if not path.exists():
                print("observe", row["episode"], flush=True)
                with TemporaryDirectory(dir=directory) as tmp:
                    movie = Path(tmp) / "one.mp4"
                    pair.video(row, movie)
                    args = pair.jvm(
                        root,
                        "FleckPairs",
                        row["count"],
                        SEED + int(row["sha256"][:6], 16),
                    )
                    blob = pair.pipe(movie, args)
                z = np.frombuffer(blob, pair.DTYPE).reshape(-1, pair.TICKS - 1, 3)
                with path.open("xb") as out:
                    np.savez_compressed(
                        out, pairs=z, source=row["sha256"], sha256=pair.sha(blob)
                    )
            print("verified", row["episode"], load(directory, row).size, flush=True)


def read(directory, part):
    return np.concatenate(
        [load(directory, r) for r in pair.rows(part)], dtype=pair.DTYPE
    )


def benchmark(vectors, parameters, q):
    raw = pair.probability(vectors["x"].astype("f"), parameters)
    return score(raw, vectors, q)


def score(raw, vectors, q):
    pred = (vectors["diff"] == 1) & (raw >= q)
    ref = vectors["live"] == 1
    old = pred[..., 2]
    clean = ref[..., 0]
    live = ref[..., 1]
    return {
        "false_pass": int(old.sum()),
        "held": old.size,
        "lost_clean": int((clean & ~pred[..., 0]).sum()),
        "clean": int(clean.sum()),
        "lost_changed": int((live & ~pred[..., 1]).sum()),
        "changed": int(live.sum()),
        "by_family_false_pass": [
            int((old & (vectors["mode"][..., 2] == i)).sum()) for i in range(1, 7)
        ],
        "by_family_lost": [
            int(((live & ~pred[..., 1]) & (vectors["mode"][..., 1] == i)).sum())
            for i in range(1, 7)
        ],
    }


def select(directory, out):
    before = pair.data(directory, "train")
    after = read(directory, "train")
    samples = np.concatenate([before, after], dtype=pair.DTYPE)
    dev = [pair.data(directory, "dev"), read(directory, "dev")]
    base, threshold = pair.decode(pair.WEIGHTS.read_bytes())
    earlier = [benchmark(z, base, threshold) for z in dev]
    results = []
    models = []
    for hidden in (16, 32):
        for penalty in (1.0, 4.0, 16.0):
            params, loss = pair.training(samples, penalty, hidden)
            raw = [pair.probability(v["x"].astype("f"), params) for v in dev]
            for q in (0.025, 0.05, 0.10, 0.2, 0.35, 0.5, 0.7, 0.9):
                stats = [score(r, v, q) for r, v in zip(raw, dev, strict=True)]
                eligible = all(
                    s["lost_clean"] <= 0.003 * s["clean"]
                    and s["lost_changed"] <= 0.02 * s["changed"]
                    and s["false_pass"] <= 0.01 * s["held"]
                    for s in stats
                )
                cost = sum(
                    4 * s["false_pass"] / s["held"]
                    + s["lost_changed"] / s["changed"]
                    + 4 * s["lost_clean"] / s["clean"]
                    for s in stats
                )
                results.append(
                    {
                        "hidden": hidden,
                        "penalty": penalty,
                        "threshold": q,
                        "loss": loss,
                        "stats": stats,
                        "eligible": eligible,
                        "cost": cost,
                    }
                )
                models.append(params)
            print(hidden, penalty, loss[-1], flush=True)
    choices = [i for i, z in enumerate(results) if z["eligible"]]
    if not choices:
        raise ValueError("failed development gate")
    selected = min(choices, key=lambda i: results[i]["cost"])
    best = results[selected]
    weights = pair.encode(models[selected], best["threshold"])
    if pair.encode(*pair.decode(weights)) != weights:
        raise ValueError("weights")
    report = {
        "earlier": earlier,
        "results": results,
        "selected": selected,
        "train_pairs": int(samples.size),
        "training_samples": int(samples["diff"].sum()),
        "dev_pairs": int(sum(z.size for z in dev)),
        "parameters": sum(p.size for p in models[selected][2:]),
        "bytes": len(weights),
        "sha256": pair.sha(weights),
    }
    dump(out.with_suffix(".json"), report)
    with out.with_suffix(".bin").open("xb") as f:
        f.write(weights)
    print("best", selected, best, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--fit", type=Path)
    a = p.parse_args()
    if a.fit is None:
        collect(a.folder)
    else:
        select(a.folder, a.fit)
