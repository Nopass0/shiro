"""Prospective GL replay. Infer before unpacking labels. Require a frozen protocol."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from bench import motion_fresh as prior
from bench import motion_pulse_cache as cache
from bench import motion_pulse_fit as fit
from bench.motion_cadence import as_keys, dump
from bench.motion_coach import summarize
from bench.motion_lease import sha, timings
from bench.motion_pulse_cache import RATES, TICKS
from bench.personal_timing_report import compare, paired_counts
from scripts import motion_pulse as release
from scripts.motion_fresh import java_command
from scripts.vpt_stream import actions, scan, split, video

PROBES = [Path("bench/PulseCheck.java"), cache.JAVA, prior.HELPER]
FREEZE = Path("reports/motion-pulse-freeze.json")
CHECK = Path("reports/motion-pulse-parity.json")
RESULT = Path("reports/motion-pulse-held.json")
# Selected by publisher test split, TAR offsets and lengths only.
HELD = [
    ("c07/03384", 58, 730578432, 731400704, 75730979),
    ("c07/11274", 171, 908471808, 909263360, 83062504),
    ("c08/02000", 30, 899329536, 899579904, 33353429),
    ("c08/03475", 48, 365101056, 365897216, 87418008),
    ("c09/02284", 48, 359333888, 360061440, 88986944),
    ("c10/01527", 14, 81375744, 82152960, 25599520),
]
MASKS = ("base", "fresh", "pulse")
RECORD = np.dtype(
    [
        ("age", "u1"),
        ("live", "u1"),
        ("base", "u1"),
        ("look", ">f4", (2,)),
        ("fresh", "u1"),
        ("camera", ">f4", (2,)),
        ("pulse", "u1"),
        ("guard", "u1", (3,)),
        ("ns", ">i4", (3,)),
    ]
)


def seen():
    return prior.previous() + json.loads(prior.REPORT.read_bytes())["rows"]


def targets():
    ids = {e for e, *_ in HELD}
    if len(ids) != 6 or ids & {row["episode"] for row in seen()}:
        raise ValueError("reused test recording")
    if ids.intersection(cache.TRAIN + cache.DEV):
        raise ValueError("training overlap")
    if any(n > 90_000_000 for *_, n in HELD):
        raise ValueError("video size")
    return [
        {
            "episode": e,
            "group": e[:3],
            "fold": "test",
            "shard": s,
            "offset": o,
            "start": t,
            "bytes": n,
        }
        for e, s, o, t, n in HELD
    ]


def schedule(n):
    a = prior.expected(n)
    return a[:, [list(prior.RATES).index(k) for k in RATES]]


def verify(z):
    if z.dtype != RECORD or not len(z) or z.shape != (len(z), len(RATES), TICKS):
        raise ValueError("recording layout")
    if (
        not all(np.isfinite(z[name]).all() for name in RECORD.names)
        or (z["ns"] < 0).any()
    ):
        raise ValueError("numeric error")
    age = z["age"].astype("i")
    if (age < schedule(len(z))).any() or (age[..., 0] != 0).any():
        raise ValueError("observation")
    if ((age[..., 1:] > 0) & (age[..., 1:] != age[..., :-1] + 1)).any():
        raise ValueError("repeat age")
    live = z["live"]
    if (live > 7).any() or (live[..., 1:] & ~live[..., :-1]).any():
        raise ValueError("unexpected reactivation")
    if ((live & 6) == 2).any() or ((live & 6) == 4).any() or (live[age >= 4] & 6).any():
        raise ValueError("freeze stop")
    for j, k in enumerate(MASKS):
        cam = z["look" if j == 0 else "camera"]
        empty = (live & (1 << j)) == 0
        empty[..., 0] = True
        if j:
            empty |= age > 0
        key = z[k]
        if (key > 127).any() or key[empty].any() or cam[empty].any():
            raise ValueError("motion on duplicate, cancelled tick or initial frame")
        if ((key & 3) == 3).any() or ((key & 12) == 12).any():
            raise ValueError("opposite keys")
        if (key[((key & 1) == 0) | ((key & 64) != 0)] & 32).any():
            raise ValueError("sprint")
        allowed = z["guard"][..., j]
        if ((allowed ^ key) & (127 - 16)).any() or (allowed & ~key).any():
            raise ValueError("unexpected guard change")
        jump = allowed & 16
        start = (jump != 0) & (np.roll(jump, 1, axis=-1) == 0)
        if start[..., :8].any() or any(
            (start[..., d:] & start[..., :-d]).any() for d in range(1, 9)
        ):
            raise ValueError("jump cooldown")
    # A new key is valid only on an exposed turn. No added sprint, direction,
    # camera edit or activation from rest is ever permitted.
    old = z["fresh"]
    new = z["pulse"]
    turn = np.abs(z["camera"][..., 1]) >= 0.75
    diff = old ^ new
    if (diff & (2 | 4 | 8 | 64)).any() or ((new & ~old) & 32).any():
        raise ValueError("unrelated action")
    if ((new & ~old)[~turn]).any() or (new[((new & ~old) & 16) != 0] & 1 == 0).any():
        raise ValueError("unexpected new key")
    total = np.cumsum(age == 0, axis=-1)
    total[..., 8:] -= total[..., :-8].copy()
    width = np.minimum(np.arange(1, TICKS + 1), 8)
    if diff[(8 * total >= 7 * width) | (age != 0)].any():
        raise ValueError("frequency gate")
    before = (np.cumsum(age > 0, axis=-1) == 0) & (live == 7)
    if (old[before] != z["base"][before]).any() or (
        z["camera"][before] != z["look"][before]
    ).any():
        raise ValueError("changed baseline")


def touch(root, sdk):
    jar, cp = release.compile_at(root, sdk, egl=True, scenarios=PROBES)
    return cache.sha(jar.read_bytes()), cp


def observe(root, cp, meta):
    with TemporaryDirectory(dir=root) as folder:
        movie = Path(folder) / "one.mp4"
        out = Path(folder) / "ticks.bin"
        meta["sha256"] = video(meta, movie)
        if movie.stat().st_size != meta["bytes"]:
            raise ValueError("movie length")
        cmd, env = java_command(root, cp, "PulseCheck", meta["count"], out, egl=True)
        cache.pipe(movie, cmd, env)
        z = np.fromfile(out, RECORD).reshape(meta["count"] // TICKS, len(RATES), TICKS)
    verify(z)
    return z


def parity(root, cp, digest, dev):
    row = min(cache.known("dev"), key=lambda i: i["bytes"])
    previous, _ = cache.load(dev, row)
    weights, opts = fit.decode(fit.WEIGHTS.read_bytes())
    raw = fit.predict(previous, weights)
    keys, turn = fit.decisions(raw, opts)
    mask = (keys @ (1 << np.arange(7))).astype("B")
    z = observe(root, cp, row)
    for left, right in (
        ("base", "repeat"),
        ("look", "look"),
        ("fresh", "fresh"),
        ("camera", "camera"),
    ):
        if not np.array_equal(z[left], previous[right]):
            raise ValueError("GL parity", left)
    if not np.array_equal(turn, raw[2]) or not np.array_equal(mask, z["pulse"]):
        raise ValueError("Python/JVM", int((mask != z["pulse"]).sum()))
    n = int(raw[0].sum())
    changes = int((mask != z["fresh"]).sum())
    if not n or not changes:
        raise ValueError("vacuous check")
    return {
        "jar": digest,
        "sha256": cache.sha(fit.WEIGHTS.read_bytes()),
        "episode": row["episode"],
        "windows": len(z),
        "scheduled_ticks": z.size,
        "corrected_domain": n,
        "changed": changes,
        "unequal": 0,
    }


def protocol():
    base = prior.protocol()
    check = json.loads(CHECK.read_bytes())
    training = json.loads(fit.REPORT.read_bytes())
    if check["unequal"] != 0 or check["episode"] not in cache.DEV:
        raise ValueError("development smoke check")
    if training["sha256"] != check["sha256"] or check["sha256"] != cache.sha(
        fit.WEIGHTS.read_bytes()
    ):
        raise ValueError("incompatible weights")
    paths = [
        Path("bench/motion_pulse_cache.py"),
        Path("bench/motion_pulse_fit.py"),
        Path("bench/motion_pulse_eval.py"),
        Path("scripts/motion_pulse.py"),
        Path("bench/motion_cadence.py"),
        Path("shira/optim.py"),
        fit.REPORT,
        CHECK,
        prior.REPORT,
        *PROBES,
        *(p.relative_to(Path.cwd()) for p in release.SOURCES),
    ]
    files = {**base["files"], **{p.as_posix(): sha(p) for p in paths}}
    return {
        "base": base["base"],
        "fresh": base["fresh"],
        "pulse": check["jar"],
        "weights": check["sha256"],
        "files": files,
        "split": base["split"],
        "publisher_revision": base["publisher_revision"],
        "train": list(cache.TRAIN),
        "development": list(cache.DEV),
        "targets": targets(),
        "intervals": {r: prior.RATES[r] for r in RATES},
        "rule": "At 10, 5 and mixed Hz separately, require higher utility, W+turn F1 and W+jump+turn F1 than Fresh. No rate may add idle events, idle W or idle jump in the aggregate. A 4 Hz feed must cancel within four duplicates. Compare an unconditional W-on-existing-turn rule and Timing as secondary controls.",
        "scope": "Before Trial. Secondary mask through the shipped creative-mode jump guard assumes uninterrupted ground contact, with 20 Hz virtual emissions. Latencies cover GL through proposal. No game or outcome simulation.",
    }


def collect(root, cp, work, folds, row):
    name = row["episode"]
    saved = work / (sha(FREEZE)[:12] + "-" + name.replace("/", "-") + ".npz")
    if not saved.exists():
        info, raw = scan(row["group"], row["shard"], folds, row["offset"])
        if (
            any(info[k] != v for k, v in row.items())
            or not TICKS <= info["count"] <= 20000
        ):
            raise ValueError("recording mismatch")
        z = observe(root, cp, info)
        with saved.open("xb") as out:
            np.savez_compressed(
                out,
                z=z,
                trace=cache.sha(z.tobytes()),
                meta=json.dumps(info),
                raw=np.frombuffer(raw, "B"),
            )
    with np.load(saved, allow_pickle=False) as f:
        z = f["z"]
        info = json.loads(str(f["meta"]))
        raw = f["raw"].tobytes()
        if (
            str(f["trace"]) != cache.sha(z.tobytes())
            or cache.sha(raw) != info["actions_sha256"]
        ):
            raise ValueError("cache corruption")
    if any(info[k] != v for k, v in row.items()) or len(z) != info["count"] // TICKS:
        raise ValueError("cache identity")
    verify(z)
    return info, z, raw


def extra(key, y):
    a = abs(y[..., -1]) < 0.75
    paused = a & ((y[..., 0] + y[..., 4]) == 0)
    strict = (np.abs(y[..., 9:]) < 0.75).all(-1) & (y[..., :7] == 0).all(-1)
    return {
        "idle_w": int((paused & ((key & 1) != 0)).sum()),
        "idle_jump": int((paused & ((key & 16) != 0)).sum()),
        "fully_idle_key": int((strict & (key != 0)).sum()),
        "fully_idle_ticks": int(strict.sum()),
    }


def naive(m):
    """Control for apparent gains from simply pressing W on every existing turn."""
    baseline = m["fresh"]
    samples = np.cumsum(m["age"] == 0, axis=-1)
    samples[..., 8:] -= samples[..., :-8].copy()
    gate = (8 * samples < 7 * np.minimum(8, np.arange(TICKS) + 1)) & (m["age"] == 0)
    add = gate & ((baseline & 2) == 0) & (abs(m["camera"][..., 1]) >= 0.75)
    return baseline | add.astype("B")


def evaluate(data, ys, ids):
    for sample in data:
        verify(sample)
    truth = np.concatenate(ys)
    z = np.concatenate(data, dtype=RECORD)
    mask = np.concatenate([schedule(len(z)) for z in data])
    warm = np.concatenate([np.arange(len(z)) >= 2 for z in data])
    if truth.shape != (len(z), TICKS, 11) or len(ids) != len(z):
        raise ValueError("truth length")
    results = {}
    for i, label in enumerate(RATES):
        m = z[:, i]
        report = {
            "scheduled_hz": round(float((mask[:, i] == 0).mean() * 20), 6),
            "distinct_hz": round(float((m["age"] == 0).mean() * 20), 6),
            "repeated": int((m["age"] > 0).sum()),
            "changes": int((m["fresh"] != m["pulse"]).sum()),
        }
        counts = {}
        for j, name in enumerate((*MASKS, "add_w")):
            key = m[name] if name in MASKS else naive(m)
            keys = as_keys(key)
            cam = m["look" if not j else "camera"].astype("f")
            detail = summarize(keys, cam, truth, ids)
            detail.update(extra(key, truth))
            counts[name] = paired_counts(keys, cam, truth, ids)
            report[name] = detail
            if name in MASKS:
                live = (m["live"] & (1 << j)) != 0
                timed = live & warm[:, None]
                detail["cancelled"] = int((~live).any(1).sum())
                detail["latency"] = {
                    "all": timings(m["ns"][..., j][timed]),
                    "new": timings(m["ns"][..., j][timed & (m["age"] == 0)]),
                    "repeat": timings(m["ns"][..., j][timed & (m["age"] > 0)]),
                }
                guarded = m["guard"][..., j]
                after = summarize(as_keys(guarded), cam, truth, ids)
                detail["grounded_guard"] = {
                    k: after[k] for k in ("triple", "jump", "utility", "idle")
                }
                detail["grounded_guard"].update(extra(guarded, truth))
        report["paired"] = compare(counts["pulse"], counts["fresh"])
        a, b = report["pulse"], report["fresh"]
        if label == "4":
            report["cancel_pass"] = a["cancelled"] == len(z)
        elif label in fit.BASE:
            report["pass"] = bool(
                a["utility"] > b["utility"]
                and a["turn"][0] > b["turn"][0]
                and a["triple"][0] > b["triple"][0]
                and a["idle"][0] <= b["idle"][0]
                and a["idle_w"] <= b["idle_w"]
                and a["idle_jump"] <= b["idle_jump"]
            )
        results[label] = report
    return results


def run(work, sdk):
    if protocol() != json.loads(FREEZE.read_bytes()):
        raise ValueError("protocol changed")
    work.mkdir(parents=True, exist_ok=True)
    folds = split()
    data = []
    rows = []
    tags = []
    with TemporaryDirectory(dir=work) as folder:
        root = Path(folder)
        digest, cp = touch(root, sdk)
        if digest != protocol()["pulse"]:
            raise ValueError("packaged build changed")
        for row in targets():
            print("Reading", row["episode"], flush=True)
            if folds[row["episode"]] != "test":
                raise ValueError("publisher split")
            info, z, raw = collect(root, cp, work, folds, row)
            rows.append(info)
            data.append(z)
            tags.append(raw)
    audit = seen() + rows
    if any(
        len({r[k] for r in audit}) != len(audit)
        for k in ("episode", "sha256", "actions_sha256")
    ):
        raise ValueError("reused held clip")
    ys = []
    for meta, raw in zip(rows, tags, strict=True):
        y, agreement = actions(raw)
        if len(y) != meta["count"]:
            raise ValueError("label count")
        n = len(y) // TICKS
        meta.update(axis_agreement=agreement, windows=n)
        ys.append(y[: n * TICKS].reshape(n, TICKS, -1))
    ids = np.repeat([r["episode"] for r in rows], list(map(len, ys)))
    rates = evaluate(data, ys, ids)
    return {
        "freeze": sha(FREEZE),
        "ticks": len(ids) * TICKS,
        "windows": len(ids),
        "rows": rows,
        "rates": rates,
        "primary_pass": all(rates[k]["pass"] for k in fit.BASE)
        and rates["4"]["cancel_pass"],
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=("parity", "freeze", "held"))
    p.add_argument("--sdk", type=Path)
    p.add_argument("--work", type=Path)
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    if args.phase == "freeze":
        dump(args.out or FREEZE, protocol())
    else:
        if args.work is None or args.sdk is None:
            p.error("both --work and --sdk are required")
        if args.phase == "parity":
            with TemporaryDirectory(dir=args.work) as folder:
                root = Path(folder)
                h, cp = touch(root, args.sdk)
                dump(args.out or CHECK, parity(root, cp, h, args.work))
        else:
            dump(args.out or RESULT, run(args.work, args.sdk))


if __name__ == "__main__":
    main()
