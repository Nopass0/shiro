"""Compare onset predictions on unseen recordings after pinning the full protocol."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from bench import motion_impulse_cache as data
from bench import motion_impulse_report as previous
from bench import motion_takeoff_jvm as jvm
from bench import personal_timing_report as paired
from bench.motion_cadence import as_keys
from bench.motion_coach import summarize
from bench.motion_lease import sha, timings
from scripts.vpt_stream import actions, scan, split

LOCK = Path("reports/motion-takeoff-freeze.json")
REPORT = Path("reports/motion-takeoff-held.json")
TARGETS = (
    ("c07/05301", 90, 0, 678400, 52102661),
    ("c09/05345", 105, 1006254080, 1007048192, 81944481),
    ("c07/03005", 53, 607302656, 607491584, 32641126),
    ("c07/17541", 264, 580335104, 581193216, 69931927),
    ("c07/05588", 95, 400158208, 400673792, 65342840),
    ("c09/00211", 5, 417636352, 418180608, 53424239),
)
TICKS = data.cache.TICKS
fit = jvm.dev.fit


def prior():
    return previous.history() + json.loads(previous.REPORT.read_bytes())["rows"]


def targets():
    rows = [
        {
            "episode": e,
            "group": e[:3],
            "fold": "test",
            "shard": s,
            "offset": o,
            "start": p,
            "bytes": n,
        }
        for e, s, o, p, n in TARGETS
    ]
    prev = prior()
    for fields in (("episode",), ("group", "shard")):
        old = {tuple(r[k] for k in fields) for r in prev}
        fresh = {tuple(r[k] for k in fields) for r in rows}
        if old & fresh or len(fresh) != len(rows):
            raise ValueError("Reused target", fields)
    if len(rows) != 6 or any(r["bytes"] > 90_000_000 for r in rows):
        raise ValueError("Source limits")
    return rows


def protocol():
    base = previous.protocol()
    if base != json.loads(previous.LOCK.read_bytes()):
        raise ValueError("Old protocol changed")
    checked = json.loads(jvm.PARITY.read_bytes())
    if (
        checked["errors"] != 0
        or checked["weights"] != sha(jvm.dev.WEIGHTS)
        or not all(
            entry["episode"] in data.cache.DEV and entry["restored"] > 0
            for entry in checked["verified"]
        )
    ):
        raise ValueError("Weights not verified")
    extra = [
        previous.LOCK,
        previous.REPORT,
        Path("bench/motion_impulse_report.py"),
        *jvm.JAVA,
        fit.SOURCE,
        jvm.PARITY,
        jvm.dev.REPORT,
        jvm.dev.WEIGHTS,
        *[
            Path("bench/motion_takeoff_" + name + ".py")
            for name in ("fit", "dev", "jvm", "report")
        ],
    ]
    return {
        "files": {**base["files"], **{str(path): sha(path) for path in extra}},
        "source_digest": checked["source_digest"],
        "controllers": {
            **{k: base[k] for k in ("base", "fresh", "pulse", "impulse")},
            "takeoff": checked["weights"],
        },
        "revision": base["revision"],
        "split": base["split"],
        "train": base["train"],
        "development": base["dev"],
        "targets": targets(),
        "schedules": base["schedules"],
        "primary": "Apply the exact Trial jump guard with ground always available. A correct launch is a one-to-one match of an executed key start to a human start at the same tick or one or two ticks later, never earlier. Ignore left-censored starts at tick zero in both streams. Score complete windows including stops. At 10, 5 and mixed frequencies independently require higher causal onset F1 and joint F1 than Fresh, exact start and held jump F1 loss at most 0.005, no extra idle motion, forward or jump. Require no stale motion and a stop by fourth duplicate.",
        "secondary": "Repeat with support inferred from stable height in the recording, only after every proposal is final. Require no idle regression or over 0.005 loss in causal onset or joint F1. Report paired intervals against Impulse and Fresh. Adoption also requires positive 95% paired lower endpoints for causal onset vs both, joint vs Fresh, no extra idle jumps vs Impulse and actual intervention at each sparse frequency. No change to the default in this offline study.",
        "resampling": {
            "episodes": len(TARGETS),
            "draws": paired.REPLICATIONS,
            "seed": paired.SEED,
        },
        "limits": base["limits"],
    }


def predict(work, root, cp, folds, row):
    path = work / (sha(LOCK)[:12] + "-" + row["episode"].replace("/", "-") + ".npz")
    if not path.exists():
        meta, raw = scan(row["group"], row["shard"], folds, row["offset"])
        if (
            any(meta[k] != v for k, v in row.items())
            or not TICKS <= meta["count"] <= 20000
        ):
            raise ValueError("Unexpected source")
        if data.space(work) + meta["bytes"] + 8_000_000 > data.BOUND:
            raise ValueError("Storage limit")
        z = jvm.observe(root, cp, meta)
        with TemporaryDirectory(dir=work) as d:
            out = Path(d) / path.name
            np.savez_compressed(
                out,
                trace=z,
                digest=data.cache.sha(z.tobytes()),
                meta=json.dumps(meta),
                raw=np.frombuffer(raw, "B"),
            )
            out.rename(path)
    with np.load(path, allow_pickle=False) as f:
        z = f["trace"]
        raw = f["raw"].tobytes()
        meta = json.loads(str(f["meta"]))
        if (
            str(f["digest"]) != data.cache.sha(z.tobytes())
            or data.cache.sha(raw) != meta["actions_sha256"]
            or any(meta[k] != v for k, v in row.items())
            or len(z) != meta["count"] // TICKS
        ):
            raise ValueError("Unbound telemetry")
    jvm.verify(z)
    return z, raw, meta


def edges(keys, y):
    """One true start per predicted start, no crossing reset boundaries.

    Pair the earliest prediction still in the queue with the earliest available
    start no more than two ticks in its future. The exchange argument for sorted
    intervals gives a maximum-cardinality matching, including before the guard.
    """
    starts = fit.onset((keys & 16) != 0)
    gold = fit.onset(y[..., 4] > 0)
    if starts.shape != gold.shape or starts.ndim != 2:
        raise ValueError("Unaligned windows")
    counts = np.zeros((len(keys), 6), dtype=np.int32)
    counts[:, 0] = starts.sum(1)
    counts[:, 1] = gold.sum(1)
    counts[:, 2] = (starts & gold).sum(1)
    for i, (pred, expected) in enumerate(zip(starts, gold, strict=True)):
        events = np.flatnonzero(expected)
        cursor = 0
        for t in np.flatnonzero(pred):
            while cursor < len(events) and events[cursor] < t:
                cursor += 1
            if cursor == len(events):
                break
            lag = events[cursor] - t
            if lag <= 2:
                counts[i, 3 + lag] += 1
                cursor += 1
    return counts


def summary(c):
    total = c.sum(axis=0)
    den = max(1, int(total[0] + total[1]))
    return {
        "predicted": int(total[0]),
        "target": int(total[1]),
        "exact": int(total[2]),
        "matched_by_lead": total[3:].tolist(),
        "exact_f1": round(float(2 * total[2]) / den, 7),
        "lead_f1": round(float(2 * total[3:].sum()) / den, 7),
    }


def interval(a, b):
    if a.shape != b.shape or a.ndim != 2 or a.shape[1] != 6 or len(a) < 2:
        raise ValueError("Paired episodes required")
    draws = np.random.default_rng(paired.SEED).integers(
        len(a), size=(paired.REPLICATIONS, len(a))
    )

    def score(c):
        temp = c[draws].sum(1)
        return (
            2
            * np.stack([temp[:, 2], temp[:, 3:].sum(1)], axis=1)
            / np.maximum(1, temp[:, :2].sum(1, keepdims=True))
        )

    values = np.quantile(score(a) - score(b), [0.025, 0.5, 0.975], axis=0).round(6)
    return {"exact_start": values[:, 0].tolist(), "causal_start": values[:, 1].tolist()}


def criteria(a, b, primary):
    result = previous.criteria(a, b, False)
    lead = a["jump_onsets"]["lead_f1"] - b["jump_onsets"]["lead_f1"]
    if primary:
        result.update(
            causal=lead > 0,
            triple=a["triple"][0] > b["triple"][0],
            exact=a["jump_onsets"]["exact_f1"] >= b["jump_onsets"]["exact_f1"] - 0.005,
            jump=a["jump"][0] >= b["jump"][0] - 0.005,
        )
    else:
        result["causal"] = lead >= -0.005
    return result


def assess(z, stable, y, ids, lengths):
    if (
        stable.shape != z["guard"].shape
        or y.shape != (len(z), TICKS, 11)
        or sum(lengths) != len(z)
    ):
        raise ValueError("Mismatched paired trajectory")
    warm = np.concatenate([np.arange(n) >= 2 for n in lengths])
    success = {"static": True, "stable": True, "promotion": True}
    results = {}
    for i, rate in enumerate(data.cache.RATES):
        row = z[:, i]
        reported = {}
        by_arm = {}
        per = {}
        for j, name in enumerate(jvm.M):
            angle = row["look" if not j else "camera"].astype("f")
            on = (row["live"] & (1 << j)) != 0
            sample = on & warm[:, None]
            t = row["ns"][..., j]
            reported[name] = {
                "cancelled": int((~on).any(axis=1).sum()),
                "latency": {
                    "all": timings(t[sample]),
                    "changed": timings(t[sample & (row["age"] == 0)]),
                    "repeat": timings(t[sample & (row["age"] > 0)]),
                },
            }
            for condition, key in (
                ("requested", row[name]),
                ("static", row["guard"][..., j]),
                ("stable", stable[:, i, :, j]),
            ):
                keys = as_keys(key)
                metrics = summarize(keys, angle, y, ids)
                metrics.update(jvm.frozen.pulse.extra(key, y))
                edge = edges(key, y)
                metrics["jump_onsets"] = summary(edge)
                reported[name][condition] = metrics
                if condition == "requested" or rate not in previous.CANDIDATES:
                    continue
                standard = paired.paired_counts(keys, angle, y, ids)
                counts = np.stack([edge[ids == ep].sum(0) for ep in np.unique(ids)])
                by_arm[condition, name] = (standard, counts)
                for ep, group, events in zip(
                    np.unique(ids), standard, counts, strict=True
                ):
                    per.setdefault(str(ep), {}).setdefault(condition, {})[name] = {
                        "triple": group[9].tolist(),
                        "jump": group[4].tolist(),
                        "idle": group[10].tolist(),
                        "onsets": events.tolist(),
                    }
        changes = int((row["takeoff"] != row["impulse"]).sum())
        detail = {
            "changed_hz": round(float((row["age"] == 0).mean() * 20), 6),
            "restored": changes,
            "changed_static": int((row["guard"][..., 4] != row["guard"][..., 3]).sum()),
            "changed_stable": int((stable[:, i, :, 4] != stable[:, i, :, 3]).sum()),
            "methods": reported,
        }
        if rate in previous.CANDIDATES:
            detail["per_episode"] = per
            for condition in previous.SUPPORT:
                trials = {}
                item = reported["takeoff"][condition]
                checks = criteria(
                    item, reported["fresh"][condition], condition == "static"
                )
                success[condition] &= all(checks.values())
                a, ea = by_arm[condition, "takeoff"]
                for name in ("fresh", "impulse"):
                    b, eb = by_arm[condition, name]
                    trials[name] = {**paired.compare(a, b), **interval(ea, eb)}
                detail[condition] = {"checks": checks, "paired": trials}
                if condition == "static":
                    success["promotion"] &= bool(
                        changes
                        and trials["fresh"]["triple"][0] > 0
                        and all(v["causal_start"][0] > 0 for v in trials.values())
                        and item["idle_jump"]
                        <= reported["impulse"][condition]["idle_jump"]
                    )
        results[rate] = detail
    return {"checks": success, "passed": all(success.values()), "results": results}


def held(work, sdk, out):
    declared = json.loads(LOCK.read_bytes())
    if declared != protocol():
        raise ValueError("Frozen protocol changed")
    work.mkdir(parents=True, exist_ok=True)
    folds = split()
    with TemporaryDirectory(dir=work) as d:
        root = Path(d)
        digest, cp = jvm.compile_at(root, sdk)
        if digest != declared["source_digest"]:
            raise ValueError("Controller mismatch")
        observations = []
        for row in declared["targets"]:
            print("read", row["episode"], row["bytes"], flush=True)
            observations.append(predict(work, root, cp, folds, row))
            print("stored", len(observations[-1][0]), data.space(work), flush=True)
        metadata = [v[2] for v in observations]
        for field in ("sha256", "actions_sha256", "episode"):
            used = {r[field] for r in prior() if field in r}
            present = {r[field] for r in metadata}
            if len(present) != len(metadata) or used & present:
                raise ValueError("Reused record", field)
        # Only now unpack labels, after all methods have committed to every request.
        ids = []
        labels = []
        traces = []
        support = []
        for z, raw, meta in observations:
            y, axis = actions(raw)
            if len(y) != meta["count"]:
                raise ValueError("Label alignment")
            meta["axis_agreement"] = axis
            ids.extend([meta["episode"]] * len(z))
            labels.append(y[: len(z) * TICKS].reshape(len(z), TICKS, 11))
            traces.append(z)
            support.append(data.support(raw, len(y)))
        joined = np.concatenate(traces, dtype=jvm.RECORD)
        proxy = np.concatenate(support)
        stable = jvm.support_probe(root, cp, joined, proxy)
    gold = np.concatenate(labels)
    scores = assess(joined, stable, gold, np.asarray(ids), [len(v) for v in traces])
    dump = {
        "lock": sha(LOCK),
        "rows": metadata,
        "windows": len(gold),
        "ticks": len(gold) * TICKS,
        "verified_guards": int(stable.size * 2),
        "stable_ticks": int(proxy.sum()),
        **scores,
    }
    paired.dump(out, dump)
    print(scores["checks"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--freeze", action="store_true")
    for label in ("work", "sdk", "output"):
        p.add_argument("--" + label, type=Path)
    a = p.parse_args()
    if a.freeze:
        paired.dump(LOCK, protocol())
    elif a.work and a.sdk and a.output:
        held(a.work, a.sdk, a.output)
    else:
        p.error("--freeze or --work, --sdk and --output")
