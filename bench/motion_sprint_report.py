"""New publisher worlds, one-shot 160+20+160 demonstration and test blocks."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from bench import motion_drift as drift
from bench import motion_drift_report as previous
from bench import motion_sprint as fit
from bench import motion_sprint_jvm as jvm
from bench.motion_impulse_cache import cache, space
from bench.motion_lease import timings
from bench.personal_timing_report import dump
from scripts.vpt_stream import REV, SPLIT, actions, scan, split

LOCK = Path("reports/motion-sprint-freeze.json")
HELD = Path("reports/motion-sprint-held.json")
LIMIT = 159 * (1 << 20)
T = cache.TICKS
WIDTH = jvm.WIDTH
# Chosen by archive offsets, byte count and public split only.
TARGETS = (
    ("c09/00930", 22, 1245279744, 1246033408, 130116128),
    ("c07/14450", 215, 598813696, 599643136, 107935163),
    ("c07/13899", 207, 1226888704, 1227730432, 117402438),
    ("c07/00794", 15, 1240957440, 1241797632, 113461573),
    ("c09/01494", 36, 2263603712, 2264480256, 117965131),
    ("c07/16183", 243, 1923991040, 1924846592, 113942565),
    ("c07/13761", 205, 1338281984, 1339130880, 121144856),
    ("c07/15581", 232, 1637685248, 1638514688, 108880200),
    ("c07/13844", 206, 1812746752, 1813608448, 121917723),
    ("c09/03382", 66, 2172845056, 2173612032, 99769534),
)
RATES = cache.RATES[:4]
METHODS = ("cold", "drift", "fixed", "sprint")
EXTRA = ("sprint", "multi", "run_jump", "run_turn")
GROUPS = ("no_forward", "used_sprint", "weak_evidence", "walk_only")
SEED = 781655
REPEATS = 4096


def prior():
    return previous.prior() + json.loads(drift.HELD.read_bytes())["rows"]


def targets():
    rows = [
        {
            "group": name[:3],
            "shard": shard,
            "episode": name,
            "fold": "test",
            "offset": offset,
            "start": start,
            "bytes": size,
        }
        for name, shard, offset, start, size in TARGETS
    ]
    known = prior()
    if len(rows) != 10 or sum(row["bytes"] for row in rows) > 1_155_000_000:
        raise ValueError("Episode count or byte budget")
    for fields in (("episode",), ("group", "shard")):
        seen = {tuple(r[k] for k in fields) for r in known}
        new = {tuple(r[k] for k in fields) for r in rows}
        if len(new) != len(rows) or seen & new:
            raise ValueError("Recording overlap", fields)
    return rows


def protocol():
    pilot = json.loads(fit.DEV.read_bytes())
    parity = json.loads(jvm.PARITY.read_bytes())
    demo = pilot["dev"]
    if (
        parity["jar"] != jvm.MODEL
        or parity["drift"] != jvm.release.v3.KNOWN
        or parity["python_gate_mismatches"]
        or parity["cold_changes"]
        or tuple(parity["test"]) != jvm.KNOWN
        or len(demo["episodes"]) != 40
        or not set(demo["episodes"]) <= {row["episode"] for row in prior()}
    ):
        raise ValueError("Unexpected study")
    files = [
        *jvm.JAVA,
        fit.DEV,
        jvm.PARITY,
        drift.HELD,
        drift.FREEZE,
        *map(
            Path,
            (
                "bench/SprintTest.java",
                "bench/motion_sprint.py",
                "bench/motion_sprint_jvm.py",
                "bench/motion_sprint_report.py",
                "scripts/motion_sprint.py",
                "scripts/motion_drift_zip.py",
                "bench/motion_drift_report.py",
                "bench/motion_drift.py",
                "bench/motion_drift_fit.py",
                "bench/motion_drift_jvm.py",
                "scripts/vpt_stream.py",
                "bench/motion_coach.py",
                "bench/motion_pulse_cache.py",
                "bench/motion_impulse_fit.py",
                "bench/motion_lease.py",
                "integrations/motion/sprint/SprintGate.java",
            ),
        ),
    ]
    return {
        "revision": REV,
        "split": SPLIT,
        "files": {str(p): previous.code_hash(p) for p in files},
        "jar": jvm.MODEL,
        "reference": jvm.release.v3.KNOWN,
        "training": pilot["train"]["episodes"],
        "development": demo["episodes"],
        "episodes": targets(),
        "bound": LIMIT,
        "groups": list(GROUPS),
        "protocol": "Test every complete block of 340 recorded ticks. First 160 RGB and seven keys teach each fresh copy; skip 20 ticks and use only the following 160 RGB. Reset model state between intervals. One independent query replay per condition. No overlap between pairs. Camera signs count from 0.75 degrees. Same jump guard as Drift. All query ticks, including released controls and cancellations, count.",
        "transfer": "Alternate arrival gaps 1, 2 or 4 client ticks and PulseReplay mixed gaps. Support stays full-rate. At gap 5 require stop after at most four duplicates. Same input clips as the main condition, no additional independent samples.",
        "methods": "Cold Drift, original one-use Drift, fixed cut, trained Sprint. The fixed alternative raises the adjusted logit cutoff by 1.25 if the lesson has forward and no sprint. Do not change supported sprints or a no-forward lesson. All methods use the same camera for the given lesson condition.",
        "primary": "At 20Hz require a positive lower endpoint for seven-button exact vs prior lesson, positive overall exact point, no lower sprint or simultaneous-key F1, no loss above 0.005 in forward+jump+sprint F1 and at least two false removed for every true lost. Quantify results against both cold and fixed rehearsal comparators.",
        "other": "At 10Hz, 5Hz and mixed allow no loss above 0.001 in seven-button or overall exact, 0.005 in sprint and simultaneous-key F1. Every rate requires unchanged camera, jump, non-sprint controls and no new actions; no increase in false actions on idle ticks. No change without a demonstration. Propose an opt-in build only when all conditions hold.",
        "bootstrap": {
            "cluster": "episode",
            "draws": REPEATS,
            "seed": SEED,
            "limits": [0.025, 0.975],
        },
    }


def bind(work, root, cp, folds, row, lock):
    path = work / (lock[:12] + "-" + row["episode"].replace("/", "-") + ".npz")
    if not path.exists():
        meta, raw = scan(row["group"], row["shard"], folds, row["offset"])
        if (
            any(meta.get(k) != v for k, v in row.items())
            or not WIDTH <= meta["count"] <= 20000
        ):
            raise ValueError("Unpinned demonstration")
        if space(work) + row["bytes"] + 10_000_000 > LIMIT:
            raise ValueError("Cache size")
        z = jvm.observe(root, cp, meta, raw)
        with TemporaryDirectory(dir=work) as tmp:
            p = Path(tmp) / path.name
            np.savez_compressed(
                p,
                z=z,
                meta=json.dumps(meta),
                raw=np.frombuffer(raw, "u1"),
                lock=lock,
                digest=cache.sha(z.tobytes()),
            )
            p.rename(path)
    with np.load(path, allow_pickle=False) as f:
        z = f["z"]
        meta = json.loads(str(f["meta"]))
        raw = f["raw"].tobytes()
        if (
            str(f["lock"]) != lock
            or any(meta[k] != v for k, v in row.items())
            or cache.sha(raw) != meta["actions_sha256"]
            or cache.sha(z.tobytes()) != str(f["digest"])
            or len(z) != meta["count"] // WIDTH
        ):
            raise ValueError("Stale data")
    keys = jvm.baseline.support(raw, meta["count"])
    jvm.check(z, keys)
    return meta, raw, z


def collect(work, sdk):
    if protocol() != json.loads(LOCK.read_bytes()):
        raise ValueError("Study changed")
    work.mkdir(exist_ok=True, parents=True)
    lock = previous.code_hash(LOCK)
    folds = split()
    runs = []
    with TemporaryDirectory(dir=work) as folder:
        root = Path(folder)
        cp = jvm.compile_at(root, sdk)
        for row in targets():
            runs.append(bind(work, root, cp, folds, row, lock))
            print("Replayed", row["episode"], len(runs), space(work), flush=True)
    return runs


def unpack(runs):
    seen = {r[k] for r in prior() for k in ("actions_sha256", "sha256") if k in r}
    rows = []
    controls = []
    labels = []
    for row, raw, z in runs:
        for k in ("actions_sha256", "sha256"):
            if row[k] in seen:
                raise ValueError("Duplicate recording")
            seen.add(row[k])
        y, audit = actions(raw)
        if len(y) != row["count"]:
            raise ValueError("Frame alignment")
        rows.append({**row, "axis_agreement": audit})
        controls.append(z)
        labels.append(y[: len(z) * WIDTH].reshape(len(z), WIDTH, 11))
    groups = np.repeat(np.arange(len(rows)), [len(z) for z in controls])
    return (
        rows,
        np.concatenate(controls, dtype=jvm.RECORD),
        np.concatenate(labels),
        groups,
    )


def categorize(z, labels):
    f = labels[:, 1:T, 0].sum(1)
    r = labels[:, :T, 5].sum(1)
    mass = z[:, 0, 1, 0]["mass"]
    return np.where(r > 0, 1, np.where(f == 0, 0, np.where(mass < 2, 2, 3)))


def decisions(z, group):
    off = z[:, 0]
    on = z[:, 1]
    active = group >= 2
    alt = on["base"].copy()
    alt[active[:, None] & (on["score"] < fit.FLOOR + 1.25)] &= 95
    if not np.array_equal(on["new"][~active], on["base"][~active]):
        raise ValueError("Changed ineligible lesson")
    return {
        "cold": (off["base"], off["camera"]),
        "drift": (on["base"], on["camera"]),
        "fixed": (alt, on["camera"]),
        "sprint": (on["new"], on["camera"]),
    }


def counts(k, c, y):
    kb = drift.bits(k).astype(bool)
    gt = y[..., :7].astype(bool)
    exact = (kb == gt).all(-1)
    dirs = drift.sign(c)
    truth = drift.sign(y[..., -2:])
    s = kb[..., 5]
    t = gt[..., 5]
    entries = [
        (s & t, s, t),
        (exact & (kb.sum(-1) >= 2), kb.sum(-1) >= 2, gt.sum(-1) >= 2),
    ]
    a = s & kb[..., 0] & kb[..., 4]
    b = t & gt[..., 0] & gt[..., 4]
    entries.append((a & b, a, b))
    a = s & kb[..., 0] & (dirs[..., 1] != 0)
    b = t & gt[..., 0] & (truth[..., 1] != 0)
    entries.append((a & b & (dirs[..., 1] == truth[..., 1]), a, b))
    details = np.stack([part.sum(1) for task in entries for part in task], axis=-1)
    return np.concatenate([drift.counts(y, k, c), details], axis=-1)


def scores(stat):
    data = drift.scores(stat[..., :-12])
    result = {
        k: data[k]
        for k in (
            "exact",
            "active_exact",
            "buttons_exact",
            "idle_false",
            "triple_f1",
            "both_f1",
        )
    }
    for ix, metric in enumerate(EXTRA):
        match, a, b = np.moveaxis(
            stat[..., stat.shape[-1] - 12 + ix * 3 : stat.shape[-1] - 9 + ix * 3], -1, 0
        )
        result[metric + "_f1"] = 2 * match / np.maximum(a + b, 1)
    return result


def summary(x):
    s = x.sum(0)
    return {
        "ticks": int(s[0]),
        "scores": {k: round(float(v), 7) for k, v in scores(s).items()},
        "counts": {
            k: int(s[drift.FIELDS.index(k)])
            for k in ("active", "exact", "buttons_exact", "idle_false")
        },
        "f1_counts_match_pred_true": {
            k: row.astype(int).tolist()
            for k, row in zip(EXTRA, s[-12:].reshape(4, 3), strict=True)
        },
    }


def paired(a, b, ids):
    n = int(ids.max()) + 1
    pick = np.random.default_rng(SEED).integers(n, size=(REPEATS, n))

    def evaluate(stat):
        x = np.stack([stat[ids == i].sum(0) for i in range(n)])
        return scores(x.sum(0)), scores(x[pick].sum(1))

    x, p = evaluate(a)
    y, q = evaluate(b)
    return {
        k: [
            round(float(x[k] - y[k]), 7),
            *np.quantile(p[k] - q[k], [0.025, 0.975]).round(7).tolist(),
        ]
        for k in x
    }


def effects(methods, y, stats, rows):
    old = methods["drift"][0][rows]
    new = methods["sprint"][0][rows]
    truth = y[rows, :, 5].astype(bool)
    changed = old != new
    return {
        "pairs": int(rows.sum()),
        "removed": int(changed.sum()),
        "lost_true": int((changed & truth).sum()),
        "corrected_false": int((changed & ~truth).sum()),
        "net_exact": int((stats["sprint"][rows, 1] - stats["drift"][rows, 1]).sum()),
        "net_key_exact": int(
            (stats["sprint"][rows, 5] - stats["drift"][rows, 5]).sum()
        ),
    }


def evaluate(z, y, group, ids):
    methods = decisions(z, group)
    normal = y[:, -T:]
    stats = {k: counts(a, b, normal) for k, (a, b) in methods.items()}
    live = z[:, 1]["age"] == 0
    runs = [
        effects(methods, normal, stats, ids == n) for n in range(int(ids.max()) + 1)
    ]
    return {
        "totals": {k: summary(s) for k, s in stats.items()},
        "paired": {k: paired(stats["sprint"], stats[k], ids) for k in METHODS[:-1]},
        "effect": effects(methods, normal, stats, np.ones(len(ids), bool)),
        "by_support": {
            k: effects(methods, normal, stats, group == j) for j, k in enumerate(GROUPS)
        },
        "recording_effects": runs,
        "updated": int(live.sum()),
        "stopped": int((z[:, 1, -1]["age"] < 0).sum()),
        "latency_on_new_images": {
            k: timings(z[:, 1]["ns"][live][:, j])
            for j, k in enumerate(("drift", "sprint"))
        },
    }


def criteria(rates, cancelled, n):
    tests = {"4": bool(cancelled == n)}
    for rate, section in rates.items():
        d = section["paired"]["drift"]
        if rate == "20":
            effect = section["effect"]
            passed = (
                d["buttons_exact"][1] > 0
                and d["exact"][0] > 0
                and d["sprint_f1"][0] >= 0
                and d["multi_f1"][0] >= 0
                and d["run_jump_f1"][0] >= -0.005
                and effect["corrected_false"] >= 2 * effect["lost_true"]
            )
        else:
            passed = (
                d["buttons_exact"][0] >= -0.001
                and d["exact"][0] >= -0.001
                and d["sprint_f1"][0] >= -0.005
                and d["multi_f1"][0] >= -0.005
            )
        tests[rate] = bool(passed and d["idle_false"][0] <= 0)
    return tests


def report(runs):
    rows, z, y, ids = unpack(runs)
    group = categorize(z, y)
    rates = {rate: evaluate(z[:, i], y, group, ids) for i, rate in enumerate(RATES)}
    cancelled = int((z[:, 4, 1, 4]["age"] < 0).sum())
    checks = criteria(rates, cancelled, len(z))
    return {
        "lock": previous.code_hash(LOCK),
        "rows": rows,
        "frames": sum(row["count"] for row in rows),
        "pairs": len(z),
        "query_ticks": len(z) * T,
        "rates": rates,
        "cancelled_at_4hz": cancelled,
        "cold_changes": 0,
        "camera_changes": 0,
        "criteria": checks,
        "passed": all(checks.values()),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--freeze", action="store_true")
    p.add_argument("--work", type=Path)
    p.add_argument("--sdk", type=Path)
    p.add_argument("--out", type=Path, default=HELD)
    args = p.parse_args()
    if args.freeze:
        dump(LOCK, protocol())
    else:
        if not args.work or not args.sdk or args.out.exists():
            p.error("Use a new output path, --sdk and --work")
        result = report(collect(args.work, args.sdk))
        dump(args.out, result)
        print(result["criteria"], flush=True)
