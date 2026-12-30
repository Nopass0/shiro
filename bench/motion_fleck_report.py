"""Freeze and evaluate an RGB freshness correction after the initial control failed."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from bench import motion_fleck_fit as fit
from bench import motion_still_eval as replay
from bench import motion_still_report as previous
from bench.motion_cadence import as_keys
from bench.motion_coach import summarize
from bench.motion_lease import sha
from bench.personal_timing_report import dump
from scripts import vpt_stream as source

LOCK = Path("reports/motion-fleck-freeze.json")
FINAL = Path("reports/motion-fleck-held.json")
PARITY = Path("reports/motion-fleck-parity.json")
PROBE = Path("bench/FleckReplay.java")
TARGETS = [
    ("c06/43259", 113, 149418496, 149568000, 23281540),
    ("c06/53921", 119, 54106624, 54281728, 29876381),
    ("c06/58552", 121, 528159744, 528307712, 20111346),
    ("c07/03385", 58, 807749120, 808595968, 88517413),
    ("c07/13685", 204, 986233856, 986503680, 26255872),
]
WINDOW = replay.TICKS
CAP = 6
SALT = 544391
PANEL = replay.panel(True)
TRACE = np.dtype([("age", "u1"), ("shift", "u1"), ("arm", replay.ARM, (3,))])


def old():
    return json.loads(previous.FINAL.read_bytes())["rows"]


def targets():
    records = [
        {
            "episode": e,
            "group": e[:3],
            "fold": "test",
            "shard": s,
            "offset": o,
            "start": t,
            "bytes": n,
        }
        for e, s, o, t, n in TARGETS
    ]
    seen = {r["episode"] for r in [*previous.prior_records(), *old()]}
    if (
        len(records) != 5
        or len({r["episode"] for r in records}) != 5
        or len({(r["group"], r["shard"]) for r in records}) != 5
        or any(r["episode"] in seen or r["bytes"] > 90_000_000 for r in records)
    ):
        raise ValueError("holdout")
    return records


def spec():
    if previous.protocol() != json.loads(previous.LOCK.read_bytes()):
        raise ValueError("previous controls")
    earlier = json.loads(previous.FINAL.read_bytes())
    verify = json.loads(PARITY.read_bytes())
    weights = replay.sha(fit.WEIGHTS.read_bytes())
    if (
        earlier["freeze_sha256"] != sha(previous.LOCK)
        or json.loads(fit.REPORT.read_bytes())["sha256"] != weights
        or verify["sha256"] != weights
        or verify["disagreements"]
    ):
        raise ValueError("weight or parity binding")
    paths = [
        previous.LOCK,
        previous.FINAL,
        PARITY,
        fit.REPORT,
        fit.SOURCE,
        PROBE,
        Path("bench/motion_fleck_fit.py"),
        Path("bench/motion_fleck_report.py"),
        Path("bench/motion_cadence.py"),
        Path("bench/motion_coach.py"),
        Path("bench/train_motion.py"),
        Path("bench/motion_early.py"),
    ]
    return {
        "files": {p.as_posix(): sha(p) for p in paths},
        "veto": weights,
        "initial": replay.sha(fit.pair.WEIGHTS.read_bytes()),
        "controller": replay.TIMING,
        "targets": targets(),
        "seed": SALT,
        "window": WINDOW,
        "max_windows_per_movie": CAP,
        "panel": replay.string(PANEL),
        "acceptance": previous.RULE,
        "scope": "Independent videos, same prior nuisance families (including the four previously failed or withheld types). No claim of fresh overlay transfer. Simulated 50 ms cadence, no game or GL.",
        "criteria": "Apply every earlier replay criterion to the new detector. Also require at least 90% fewer nonzero stale proposals than exact and strictly fewer than the first detector. No more than 0.01 absolute utility drop versus exact on clean 20 Hz human actions. Report human imitation separately at all clean rates.",
    }


def as_pair(trace, index):
    if trace.dtype != TRACE or index not in (1, 2) or (trace["shift"] > 2).any():
        raise ValueError("trace or arm")
    z = np.zeros(trace.shape, replay.TRACE)
    z["age"] = trace["age"]
    z["arm"] = trace["arm"][..., [0, index]]
    replay.verify(z)
    return z


def unpack(blob, n):
    z = np.frombuffer(blob, TRACE).reshape(n, len(PANEL), WINDOW).copy()
    for shift in range(1, 3):
        use = z["shift"] == shift
        z["arm"][use] = np.roll(z["arm"][use], shift, axis=1)
    for index in (1, 2):
        as_pair(z, index)
    return z


def collect(cp, work, folds, row):
    saved = work / (sha(LOCK)[:12] + "-" + row["episode"].replace("/", "-") + ".npz")
    if not saved.exists():
        meta, raw = source.scan(row["group"], row["shard"], folds, row["offset"])
        if (
            any(meta[k] != v for k, v in row.items())
            or not 3 * WINDOW <= meta["count"] <= 20000
        ):
            raise ValueError("source")
        n = min(meta["count"] // WINDOW, CAP)
        with TemporaryDirectory(dir=work) as tmp:
            movie = Path(tmp) / "movie.mp4"
            meta["sha256"] = source.video(meta, movie)
            seed = SALT + int(meta["sha256"][:6], 16)
            cmd = replay.jvm(
                cp, "FleckReplay", meta["count"], n, seed, replay.string(PANEL)
            )
            z = unpack(replay.pipe(movie, cmd), n)
        with saved.open("xb") as file:
            np.savez_compressed(
                file,
                trace=z,
                sha256=replay.sha(z.tobytes()),
                data=json.dumps(meta),
                raw=np.frombuffer(raw, "u1"),
            )
    with np.load(saved, allow_pickle=False) as f:
        meta = json.loads(str(f["data"]))
        z = f["trace"]
        raw = f["raw"].tobytes()
        if (
            replay.sha(z.tobytes()) != str(f["sha256"])
            or replay.sha(raw) != meta["actions_sha256"]
        ):
            raise ValueError("digest")
    if any(meta[k] != v for k, v in row.items()) or z.shape != (
        min(meta["count"] // WINDOW, CAP),
        len(PANEL),
        WINDOW,
    ):
        raise ValueError("cache identity")
    for idx in (1, 2):
        as_pair(z, idx)
    return meta, z, raw


def intervals(meta, n):
    total = meta["count"] // WINDOW
    if n != min(total, CAP):
        raise ValueError("wrong number of windows")
    return np.arange(n) * total // n


def truth(meta, n, raw):
    labels, axis = source.actions(raw)
    if len(labels) != meta["count"]:
        raise ValueError("labels")
    starts = intervals(meta, n)
    meta.update(axis_agreement=axis, segments=starts.tolist())
    return np.stack([labels[j * WINDOW : (j + 1) * WINDOW] for j in starts])


def clean(data, y, ids):
    results = {}
    for rate in range(len(replay.RATES)):
        v = data[:, PANEL.index((rate, 0, 0))]
        entry = {}
        for index, name in enumerate(("exact", "still", "fleck")):
            obs = v["arm"][..., index]
            entry[name] = summarize(
                as_keys(obs["mask"]), obs["look"].astype("f"), y, ids
            )
            entry[name]["changed_vs_exact"] = int(
                (
                    (obs["mask"] != v["arm"][..., 0]["mask"])
                    | (obs["look"] != v["arm"][..., 0]["look"]).any(-1)
                ).sum()
            )
            entry[name]["distinct_sources_used"] = int((obs["age"] == 0).sum())
        results[replay.RATES[rate]] = entry
    return results


def scores(traces):
    conditions = {}
    results = {}
    latency = {}
    for i, key in enumerate(("still", "fleck"), 1):
        rows = [as_pair(z, i) for z in traces]
        detail = replay.evaluate(np.concatenate(rows, dtype=replay.TRACE), PANEL)
        results[key] = previous.assess(detail)
        latency[key] = previous.latency(rows, PANEL)
        for k, r in detail.items():
            if k not in conditions:
                conditions[k] = {"windows": r["windows"], "exact": r["exact"]}
            if conditions[k]["exact"] != r["exact"]:
                raise ValueError("baseline mismatch")
            conditions[k][key] = r["learned"]
    return conditions, results, latency


def acceptance(summary, baseline):
    def counts(method, policy):
        return sum(
            summary[method][group][policy][kind]
            for group in ("known", "novel")
            for kind in ("held_any_nonzero", "nonzero_while_frozen")
        )

    old = counts("still", "exact")
    prior = counts("still", "learned")
    now = counts("fleck", "learned")
    r = baseline["20"]
    checks = {
        "original_criteria": summary["fleck"]["pass_all"],
        "any_stale": old > 0 and now * 10 <= old and now < prior,
        "clean_utility": r["fleck"]["utility"] >= r["exact"]["utility"] - 0.01,
    }
    return {
        "nonzero_stale": [old, prior, now],
        "checks": checks,
        "pass": all(checks.values()),
    }


def held(work, out):
    if out.exists() or spec() != json.loads(LOCK.read_bytes()):
        raise ValueError("output or protocol")
    work.mkdir(parents=True, exist_ok=True)
    folds = source.split()
    traces, metadata, labels = [], [], []
    with TemporaryDirectory(dir=work) as folder:
        cp = Path(folder)
        replay.build(cp, fit.pair.WEIGHTS)
        replay.compile_sources([PROBE], cp, [cp, replay.MOD])
        (cp / "shiro/fleck.bin").write_bytes(fit.WEIGHTS.read_bytes())
        for row in targets():
            print("observe", row["episode"], flush=True)
            meta, z, raw = collect(cp, work, folds, row)
            metadata.append(meta)
            previous.check_distinct([*old(), *metadata])
            traces.append(z)
            labels.append(raw)
    # Human labels are opened only after all methods and episodes have completed.
    ys = []
    episode = []
    for meta, z, raw in zip(metadata, traces, labels, strict=True):
        ys.append(truth(meta, len(z), raw))
        episode.extend([meta["episode"]] * len(z))
    corpus = np.concatenate(traces, dtype=TRACE)
    estimates = clean(corpus, np.concatenate(ys), episode)
    conditions, results, latency = scores(traces)
    report = {
        "lock": sha(LOCK),
        "rows": metadata,
        "windows": len(corpus),
        "per_arm_ticks": corpus.size,
        "assessment": results,
        "acceptance": acceptance(results, estimates),
        "clean_imitations": estimates,
        "latency": latency,
        "conditions": conditions,
        "per_movie": {
            m["episode"]: scores([z])[1] for m, z in zip(metadata, traces, strict=True)
        },
    }
    dump(out, report)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("parity", "freeze", "held"))
    p.add_argument("--work", type=Path)
    p.add_argument("--out", type=Path, default=FINAL)
    a = p.parse_args()
    if a.mode == "freeze":
        dump(LOCK, spec())
    elif a.work is None:
        p.error("--work required")
    elif a.mode == "parity":
        dump(PARITY, previous.parity(a.work, fit.WEIGHTS))
    else:
        held(a.work, a.out)
