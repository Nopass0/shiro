"""Frozen transfer check for one-lesson, same-session lateral calibration."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from bench import motion_imprint as net
from bench import motion_imprint_fit as fit
from bench import motion_imprint_pairs as pairs

# Chosen by public test split and TAR headers, before viewing actions or RGB.
# episode, shard, labels header, start of video, length of video
TEST = (
    ("c09/01325", 32, 0, 845312, 158728089),
    ("c09/06033", 118, 2551983616, 2552873984, 150303544),
    ("c07/17297", 260, 1448865792, 1449684992, 95332132),
    ("c09/03197", 62, 2978264576, 2979078144, 144434161),
    ("c07/05797", 98, 1871589888, 1872342016, 62232040),
    ("c07/15281", 227, 2788352512, 2789114368, 58067288),
    ("c07/03657", 62, 3233366016, 3234173952, 101039495),
    ("c07/11145", 168, 3699043328, 3699854336, 96581384),
)
LOCK = Path("reports/motion-imprint-freeze.json")
REPORT = Path("reports/motion-imprint-held.json")
REPLICATES = 4096
SEED = 921435
CONDITIONS = (
    "20 Hz held vs v3.1 lesson: positive exact seven keys, exact seven keys plus both camera signs, exact active movement with turn.",
    "Do not decrease exact multiple-key turns or forward-jump turns. No additional idle commands, stale changes or lateral press edges.",
    "Directional lateral F1 no more than 0.005 lower; remove at least twice as many invalid lateral ticks as valid ones.",
    "Lower 2.5% paired episode bootstrap for full matches vs current lesson strictly above zero.",
    "Exact keys with angles higher than with the fixed model on the lesson, crossed support features, and fixed filter without lesson.",
    "10, 5, mixed: no more than 0.001 reduction in overall full rate and 0.005 directional lateral F1.",
    "4 Hz: no nonzero commands following age-out. All gates required for promotion.",
)


def protocol():
    previous = {r["episode"] for series in pairs.known().values() for r in series}
    held = {row[0] for row in TEST}
    if len(held) != 8 or held & previous or len({(s[:3], i) for s, i, *_ in TEST}) != 8:
        raise ValueError("Test allocation")
    files = (
        Path(__file__),
        Path(net.__file__),
        Path(fit.__file__),
        Path(pairs.__file__),
        pairs.JAVA,
        Path(pairs.vpt.__file__),
        Path(pairs.replay.__file__),
        net.PARAMETERS,
    )
    dev = json.loads(net.PARAMETERS.read_bytes())
    if dev["source"] != pairs.source() or dev["controller"] != pairs.OLD:
        raise ValueError("Model mismatch")
    return {
        "revision": pairs.vpt.REV,
        "split": pairs.vpt.SPLIT,
        "test": list(map(list, TEST)),
        "sha256": {p.name: pairs.sha(p) for p in files},
        "demonstration": pairs.T,
        "gap": pairs.GAP,
        "query": pairs.T,
        "bootstrap": {"seed": SEED, "replicates": REPLICATES, "unit": "recording"},
        "criteria": list(CONDITIONS),
    }


def lock():
    if LOCK.exists() or REPORT.exists():
        raise ValueError("Already frozen")
    for pattern in ("data/*vpt*.json", "reports/*motion*.json", "reports/*vpt*.json"):
        for path in Path(".").glob(pattern):
            raw = path.read_bytes()
            if any(s.encode() in raw for s, *_ in TEST):
                raise ValueError(f"Previously used episode in {path}")
    net.dump(LOCK, protocol())


def check(row, case):
    if (
        row["fold"] != "test"
        or tuple(row[k] for k in ("episode", "shard", "offset", "start", "bytes"))
        != case
    ):
        raise ValueError("Changed test record")


def materialize(folder, storage, jar):
    folder.mkdir(exist_ok=True, parents=True)
    if not folder.resolve().is_relative_to(storage.resolve()):
        raise ValueError("Storage")
    folds = pairs.vpt.split()
    rows = []
    with TemporaryDirectory(dir=folder) as tmp:
        cp = pairs.compile_at(Path(tmp), jar)
        for case in TEST:
            episode, shard, offset, _, _ = case
            output = pairs.path(folder, {"episode": episode})
            if output.exists():
                with np.load(output, allow_pickle=False) as item:
                    meta = json.loads(str(item["meta"]))
                    check(meta, case)
                pairs.read(folder, meta)
            else:
                row, raw = pairs.vpt.scan(episode[:3], shard, folds, offset)
                del raw
                check(row, case)
                print("start", episode, row["bytes"], flush=True)
                data, demo, query, meta = pairs.obtain(row, folds, folder, storage, cp)
                temporary = Path(tmp) / "next.npz"
                np.savez_compressed(
                    temporary,
                    signature=pairs.source(),
                    data=data,
                    demo=demo,
                    query=query,
                    meta=json.dumps(meta),
                )
                temporary.replace(output)
            print(
                "ready",
                episode,
                meta["count"] // pairs.N,
                "pairs",
                pairs.used(storage) // 2**20,
                "MiB",
                flush=True,
            )
            rows.append(meta)
    return rows


def contrast(ids, per_window, control):
    """Correlated blocks from one recording always move together."""
    strata = int(ids.max()) + 1
    rng = np.random.default_rng(SEED)
    sample = rng.integers(0, strata, (REPLICATES, strata))

    def clusters(values):
        return np.bincount(ids, weights=values, minlength=strata).astype("i8")

    table = {}
    for key, denom in (
        ("keys", "ticks"),
        ("full", "ticks"),
        ("active_exact", "active"),
        ("joint_exact", "joint"),
        ("compound_exact", "compound"),
        ("jump_exact", "jump"),
    ):
        diff = clusters(per_window[key] - control[key])
        count = clusters(control[denom])
        num = diff[sample].sum(1)
        den = count[sample].sum(1)
        ok = den > 0
        table[key] = {
            "episode_deltas": diff.tolist(),
            "episode_denominators": count.tolist(),
            "pp": round(100 * int(diff.sum()) / max(1, int(count.sum())), 6),
            "interval_pp": np.quantile(100 * num[ok] / den[ok], [0.025, 0.975])
            .round(6)
            .tolist()
            if ok.any()
            else None,
            "valid_replicates": int(ok.sum()),
        }
    return table


def assess(data, model):
    z, d, y, ids = data
    summary = fit.summary(data, model)
    lesson = z[:, 2]
    cold = z[:, 1]
    hist = net.demo(z[:, 0], d)
    new = net.change(lesson, hist, model)
    now = net.counts(y, new, lesson["angle"])
    controls = {
        "lesson": (lesson, lesson["guard"]),
        "fixed": (lesson, net.change(lesson, hist, model["base"])),
        "static": (cold, net.change(cold, hist, model["base"])),
        "other": (lesson, net.change(lesson, hist[net.different(ids)], model)),
        "cold": (cold, cold["guard"]),
    }
    estimates = {
        n: contrast(ids, now, net.counts(y, k, u["angle"]))
        for n, (u, k) in controls.items()
    }
    if any(
        net.totals(net.counts(y, k, u["angle"])) != summary["20"][n]
        for n, (u, k) in controls.items()
    ):
        raise ValueError("Control mismatch")
    reasons = {
        "joint_improvement": fit.useful(summary["20"]["delta"]),
        "cluster_support": estimates["lesson"]["full"]["interval_pp"][0] > 0,
        "personalization": all(
            estimates[n]["full"]["pp"] > 0 for n in ("fixed", "static", "other")
        ),
        "sparse_cameras": all(
            summary[k]["delta"]["full"] >= -0.001 * summary[k]["lesson"]["ticks"]
            and summary[k]["delta"]["side_f1"] >= -0.005
            for k in ("10", "5", "mixed")
        ),
        "four_hz_stop": bool(
            (z[:, 9:, 4:]["age"] == -1).all()
            and not z[:, 9:, 4:]["guard"].any()
            and not z[:, 9:, 4:]["angle"].any()
            and not net.change(z[:, 10], hist, model)[:, 4:].any()
        ),
    }
    return {
        "pairs_per_recording": np.bincount(ids).tolist(),
        "summary": summary,
        "paired_20hz": estimates,
        "gates": reasons,
        "promote": all(reasons.values()),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--freeze", action="store_true")
    p.add_argument("--work", type=Path)
    p.add_argument("--storage", type=Path)
    p.add_argument("--jar", type=Path)
    p.add_argument("--report", type=Path, default=REPORT)
    a = p.parse_args()
    if a.freeze:
        lock()
        return
    if not a.work or not a.jar:
        p.error("--work and --jar are required")
    if a.report.exists() or json.loads(LOCK.read_bytes()) != protocol():
        raise ValueError("Report exists or protocol changed")
    rows = materialize(a.work, a.storage or a.work, a.jar)
    series = [pairs.read(a.work, r) for r in rows]
    ids = np.repeat(np.arange(len(series)), [len(k[0]) for k in series])
    data = (*map(np.concatenate, zip(*series, strict=True)), ids)
    model = json.loads(net.PARAMETERS.read_bytes())["selected"]
    results = assess(data, model)
    net.dump(a.report, {"lock": pairs.sha(LOCK), "episodes": rows, **results})
    print("held", results["gates"])


if __name__ == "__main__":
    main()
