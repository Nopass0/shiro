"""Sealed sparse jump timing trial. Unpack labels after all RGB decisions."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from bench import motion_fleck_report as previous
from bench import motion_impulse_cache as source
from bench import motion_impulse_jvm as jvm
from bench.motion_cadence import as_keys
from bench.motion_coach import summarize
from bench.motion_lease import sha, timings
from bench.personal_timing_report import compare, dump, paired_counts
from scripts.vpt_stream import REV, SPLIT, actions, scan, split

LOCK = Path("reports/motion-impulse-freeze.json")
REPORT = Path("reports/motion-impulse-held.json")
# Novel archives. Only the publisher split and the TAR headers were consulted.
HELD = [
    ("c07/06027", 102, 934249472, 934851584, 80158173),
    ("c09/06485", 128, 829865984, 830379008, 76382526),
    ("c07/05250", 89, 135776768, 136526336, 72859319),
    ("c07/13959", 208, 509358080, 510215680, 51124001),
    ("c07/05191", 88, 188801536, 189364736, 33321386),
]
CANDIDATES = ("10", "5", "mixed")
SUPPORT = ("static", "stable")
METHODS = jvm.M
TICKS = source.cache.TICKS


def history():
    return [
        *previous.previous.prior_records(),
        *previous.old(),
        *json.loads(previous.FINAL.read_bytes())["rows"],
    ]


def targets():
    rows = [
        {
            "episode": e,
            "group": e[:3],
            "fold": "test",
            "shard": s,
            "offset": o,
            "start": p,
            "bytes": b,
        }
        for e, s, o, p, b in HELD
    ]
    prior = history()
    ids = {row["episode"] for row in prior}
    shards = {(row["group"], row["shard"]) for row in prior}
    if (
        len(rows) != 5
        or {row["episode"] for row in rows} & ids
        or {(r["group"], r["shard"]) for r in rows} & shards
        or len({(r["group"], r["shard"]) for r in rows}) != len(rows)
        or len({r["episode"] for r in rows}) != len(rows)
        or any(r["bytes"] > 90_000_000 for r in rows)
        or not set(source.cache.TRAIN + source.cache.DEV).issubset(ids)
    ):
        raise ValueError("Used or invalid recording")
    return rows


def protocol():
    pulse = jvm.pulse.protocol()
    check = json.loads(jvm.PARITY.read_bytes())
    study = json.loads(jvm.dev.DEVELOPMENT.read_bytes())
    if (
        check["episode"] not in source.cache.DEV
        or check["errors"]
        or check["weights"] != source.cache.sha(jvm.dev.OUTPUT.read_bytes())
        or check["weights"] != study["sha256"]
        or study["pulse"] != pulse["weights"]
        or pulse["pulse"] != jvm.release.PULSE
    ):
        raise ValueError("Unverified weights")
    files = [
        *previous.previous.RESERVED,
        previous.previous.FINAL,
        previous.FINAL,
        *[
            Path("bench/motion_" + name + ".py")
            for name in (
                "fleck_report",
                "still_report",
                "impulse_cache",
                "impulse_fit",
                "impulse_dev",
                "impulse_jvm",
                "impulse_report",
            )
        ],
        jvm.JAVA,
        jvm.PARITY,
        jvm.dev.DEVELOPMENT,
        Path("scripts/motion_impulse.py"),
        jvm.release.JAVA.relative_to(Path.cwd()),
    ]
    return {
        "base": pulse["base"],
        "fresh": pulse["fresh"],
        "pulse": pulse["pulse"],
        "impulse": check["jar"],
        "weights": check["weights"],
        "files": {**pulse["files"], **{str(p): sha(p) for p in files}},
        "revision": REV,
        "split": SPLIT,
        "train": pulse["train"],
        "dev": pulse["development"],
        "targets": targets(),
        "schedules": pulse["intervals"],
        "primary": "Compared to Fresh on separately scored 10, 5 and mixed image rates. After Trial with constant support, require better F1 of W+jump+signed turn, improvement in utility, jump F1 loss <=0.005 and no additional idle movement events, idle W or idle jump at any rate. At 4 all eligible methods stop by fourth repeat. Impulse only removes jump requests from Pulse on a fresh, already moving proposal. Never act on stale input.",
        "secondary": "Compare with prior Pulse and Timing. Independent sensitivity analysis with support defined as |y(t)-y(t-1)|<=1e-5 after all actions are fixed. At 10, 5, mixed require no added idle events, idle W or idle jumps and no more than 0.005 absolute joint F1 loss relative to Fresh for experimental promotion. Do not change the default unless both checks pass and all primary paired joint F1 lower endpoints are positive. Report raw proposals, actual post-guard masks, trigger timing, complete per-session counts and independent bootstrap over whole records.",
        "limits": "Public held videos. A response cannot change the next screenshot. No real game, server or external key presses. 20 simulated client ticks/s with separate image availability, real wall-clock latency observed in GL input through key proposal, no monitor or input device. Height of a person in a prior recording is not a collision signal for the agent. Distinct archive shards do not imply verified player identities.",
    }


def predict(work, root, cp, folds, row):
    cache = work / (sha(LOCK)[:12] + "-" + row["episode"].replace("/", "-") + ".npz")
    if not cache.exists():
        meta, raw = scan(row["group"], row["shard"], folds, row["offset"])
        if (
            any(meta[k] != v for k, v in row.items())
            or not TICKS <= meta["count"] <= 20000
        ):
            raise ValueError("Unexpected source")
        if source.space(work) + meta["bytes"] + 8_000_000 > source.BOUND:
            raise ValueError("Temporary storage cap")
        z = jvm.observe(root, cp, meta)
        with TemporaryDirectory(dir=work) as temp:
            out = Path(temp) / cache.name
            np.savez_compressed(
                out,
                trace=z,
                digest=source.cache.sha(z.tobytes()),
                meta=json.dumps(meta),
                raw=np.frombuffer(raw, "B"),
            )
            out.rename(cache)
    with np.load(cache, allow_pickle=False) as f:
        z = f["trace"]
        raw = f["raw"].tobytes()
        meta = json.loads(str(f["meta"]))
        if (
            str(f["digest"]) != source.cache.sha(z.tobytes())
            or source.cache.sha(raw) != meta["actions_sha256"]
            or any(meta[k] != v for k, v in row.items())
            or len(z) != meta["count"] // TICKS
        ):
            raise ValueError("Unbound telemetry")
    jvm.verify(z)
    return z, raw, meta


def criteria(a, b, primary):
    success = {
        "idle": a["idle"][0] <= b["idle"][0],
        "idle_w": a["idle_w"] <= b["idle_w"],
        "idle_jump": a["idle_jump"] <= b["idle_jump"],
    }
    if primary:
        success.update(
            triple=a["triple"][0] > b["triple"][0],
            jump=a["jump"][0] >= b["jump"][0] - 0.005,
            utility=a["utility"] > b["utility"],
        )
    else:
        success["triple"] = a["triple"][0] >= b["triple"][0] - 0.005
    return success


def assess(z, stable, y, ids, lengths):
    warm = np.concatenate([np.arange(n) >= 2 for n in lengths])
    if (
        len(ids) != len(z)
        or y.shape != (len(z), TICKS, 11)
        or stable.shape != z["guard"].shape
        or len(warm) != len(z)
    ):
        raise ValueError("Corrupt order")
    schedule = np.concatenate([jvm.pulse.schedule(n) for n in lengths])
    results = {}
    passed = {s: True for s in SUPPORT}
    intervals = True
    for i, rate in enumerate(source.cache.RATES):
        row = z[:, i]
        methods = {}
        per = {}
        counts = {s: {} for s in SUPPORT}
        for j, name in enumerate(METHODS):
            angle = row["look" if not j else "camera"].astype("f")
            on = (row["live"] & (1 << j)) != 0
            sample = on & warm[:, None]
            t = row["ns"][..., j]
            detail = {
                "cancelled": int((~on).any(axis=1).sum()),
                "latency": {
                    "all": timings(t[sample]),
                    "changed": timings(t[sample & (row["age"] == 0)]),
                    "repeat": timings(t[sample & (row["age"] > 0)]),
                },
            }
            for condition, key in [
                ("requested", row[name]),
                ("static", row["guard"][..., j]),
                ("stable", stable[:, i, :, j]),
            ]:
                keys = as_keys(key)
                score = summarize(keys, angle, y, ids)
                score.update(jvm.pulse.extra(key, y))
                detail[condition] = score
                if condition != "requested":
                    data = paired_counts(keys, angle, y, ids)
                    counts[condition][name] = data
                    if rate in CANDIDATES:
                        for episode, chunk in zip(np.unique(ids), data, strict=True):
                            per.setdefault(str(episode), {}).setdefault(condition, {})[
                                name
                            ] = {
                                field: chunk[n].tolist()
                                for field, n in (
                                    ("triple", 9),
                                    ("jump", 4),
                                    ("idle", 10),
                                )
                            }
            methods[name] = detail
        info = {
            "scheduled_hz": float((schedule[:, i] == 0).mean() * 20),
            "changed_hz": float((row["age"] == 0).mean() * 20),
            "veto": int((row["pulse"] != row["impulse"]).sum()),
            "changed_static": int((row["guard"][..., 2] != row["guard"][..., 3]).sum()),
            "changed_stable": int((stable[:, i, :, 2] != stable[:, i, :, 3]).sum()),
            "methods": methods,
        }
        if rate in CANDIDATES:
            info["per_episode"] = per
            for key in SUPPORT:
                tests = criteria(
                    methods["impulse"][key], methods["fresh"][key], key == "static"
                )
                interval = compare(counts[key]["impulse"], counts[key]["fresh"])
                info[key] = {
                    "checks": tests,
                    "paired_vs_fresh": interval,
                    "paired_vs_pulse": compare(
                        counts[key]["impulse"], counts[key]["pulse"]
                    ),
                }
                passed[key] &= all(tests.values())
                if key == "static":
                    intervals &= interval["triple"][0] > 0
        results[rate] = info
    return {
        "checks": passed,
        "intervals_positive": intervals,
        "passed": all(passed.values()) and intervals,
        "results": results,
    }


def held(work, sdk, out):
    declared = json.loads(LOCK.read_bytes())
    if protocol() != declared:
        raise ValueError("Study changed since the lock")
    work.mkdir(parents=True, exist_ok=True)
    folds = split()
    with TemporaryDirectory(dir=work) as temp:
        root = Path(temp)
        digest, cp = jvm.compile_at(root, sdk)
        if digest != declared["impulse"]:
            raise ValueError("Jar hash changed")
        observations = []
        for row in declared["targets"]:
            print("read", row["episode"], row["bytes"], flush=True)
            observations.append(predict(work, root, cp, folds, row))
            print("stored", len(observations[-1][0]), source.space(work), flush=True)
        metadata = [v[2] for v in observations]
        for field in ("sha256", "actions_sha256", "episode"):
            prior = {r[field] for r in history() if field in r}
            current = {r[field] for r in metadata}
            if len(current) != len(metadata) or current & prior:
                raise ValueError("Repeated source", field)
        # All proposals above are now fixed. Only now unpack human actions and
        # condition a separate executor process on the optional support proxy.
        by_id = []
        labels = []
        traces = []
        ground = []
        for z, raw, meta in observations:
            y, axis = actions(raw)
            if len(y) != meta["count"]:
                raise ValueError("Label alignment")
            meta["axis_agreement"] = axis
            labels.append(y[: len(z) * TICKS].reshape(len(z), TICKS, 11))
            by_id.extend([meta["episode"]] * len(z))
            traces.append(z)
            ground.append(source.support(raw, len(y)))
        joined = np.concatenate(traces, dtype=jvm.RECORD)
        proxy = np.concatenate(ground)
        stable = jvm.support_probe(root, cp, joined, proxy)
    y = np.concatenate(labels)
    scored = assess(joined, stable, y, np.asarray(by_id), [len(r) for r in traces])
    dump(
        out,
        {
            "lock": sha(LOCK),
            "rows": metadata,
            "windows": len(y),
            "ticks": y.shape[0] * TICKS,
            "stable_ticks": int(proxy.sum()),
            "stable_jump_ticks": int((proxy & (y[..., 4] > 0)).sum()),
            "total_jump_ticks": int(y[..., 4].sum()),
            "verified_guards": int(stable.size * 2),
            **scored,
        },
    )
    print(
        "Results",
        scored["checks"],
        "Positive intervals",
        scored["intervals_positive"],
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("freeze", "held"))
    p.add_argument("--work", type=Path)
    p.add_argument("--sdk", type=Path)
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    if args.mode == "freeze":
        dump(LOCK, protocol())
    elif args.work and args.sdk and args.output:
        held(args.work, args.sdk, args.output)
    else:
        p.error("held needs --work, --sdk and --output")
