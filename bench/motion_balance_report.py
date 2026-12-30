"""Offline comparison of the frozen VPT policies on unseen complete episodes.

The optional sprint and jump correction operates on RGB telemetry only.
Never pass actions, support labels or future poses to a controller.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from bench import motion_balance as model
from bench import motion_drift as drift
from bench import motion_pulse_cache as vpt
from scripts import vpt_stream

WEIGHTS = Path("models/motion/balance.bin")
FREEZE = Path("reports/motion-balance-freeze.json")
DEV = Path("reports/motion-balance-dev.json")
HELD = Path("reports/motion-balance-held.json")
VETO = Path("reports/motion-veto-dev.json")
# New publisher test identities. Inspected only TAR entry headers for these rows.
EPISODES = (
    ("c09/06234", 122, 3397039104, 3397879808, 148488523),
    ("c07/13264", 198, 3176367616, 3177139712, 70733136),
    ("c09/00635", 14, 4674566144, 4675425792, 142382446),
    ("c07/16837", 253, 4221264384, 4222066688, 64089216),
    ("c07/01225", 22, 4578119680, 4579059200, 126704277),
    ("c07/16899", 254, 4242201600, 4243095040, 95502870),
    ("c07/01733", 30, 4543389184, 4544325632, 102101737),
    ("c09/08628", 153, 4352937984, 4353670656, 123641244),
)
SOURCES = [
    WEIGHTS,
    drift.WEIGHTS,
    vpt.JAVA,
    *vpt.SOURCES,
    Path(__file__).relative_to(Path.cwd()),
    *[
        Path(f"bench/motion_{name}.py")
        for name in (
            "pulse_cache",
            "balance",
            "balance_fit",
            "veto",
            "veto_fit",
            "drift",
        )
    ],
    Path("scripts/vpt_stream.py"),
    Path("shira/optim.py"),
    DEV,
    VETO,
]
SEED = 728245
DRAWS = 16000
PARAMETERS = {
    "new_controls": ["jump", "sprint"],
    "eligible": "8 consecutive new RGB, W already held, Shift not held",
    "jump_on": 0.38,
    "sprint_on": 0.62,
    "release": 0.1,
    "cooldown_ticks": 9,
    "arm_ticks": 160,
    "ground_estimate": "constant support for all policies",
}
METHODS = ("drift", "raw_hysteresis", "sprint", "jump", "balance")
EXTRA = ("sprint", "jump", "lateral", "multi", "multi_turn")


def save(file, obj):
    with file.open("x", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write("\n")


def simulate(z, weights):
    key, _, c, _ = model.read(z, weights)
    raw = 1 / (1 + np.exp(-np.clip(z["raw"][..., :7].astype("f"), -50, 50)))
    keys = {
        "drift": model.filter_jump(z["fresh"]),
        "raw_hysteresis": model.rectify(z, raw),
        "sprint": model.rectify(z, key, jump=False),
        "jump": model.rectify(z, key, sprint=False),
        "balance": model.rectify(z, key),
    }
    for k in keys.values():
        if (k[z["age"] != 0] != 0).any() or (c[z["age"] != 0] != 0).any():
            raise ValueError("Late movement")
        if ((k ^ keys["drift"]) & 79).any() or ((k & 32 != 0) & (k & 65 != 1)).any():
            raise ValueError("Axis or sprint invariant violated")
    return keys, c


def counts(y, k, c):
    n = drift.counts(y, k, c).sum(0)
    truth = y[..., :7].astype("u1") @ (1 << np.arange(7, dtype="u1"))
    turn = drift.sign(c)
    camera = drift.sign(y[..., -2:])
    extra = []
    for bit in [32, 16, 12]:
        p = k & bit
        a = truth & bit
        edges = (np.diff((p != 0).astype("i"), axis=-1, prepend=0) > 0).sum()
        extra.extend(
            [((p == a) & (a != 0)).sum(), (p != 0).sum(), (a != 0).sum(), edges]
        )
    m = (k & (k - 1)) != 0
    g = (truth & (truth - 1)) != 0
    both = (k == truth) & g
    exact = both & (turn == camera).all(-1)
    extra.extend([both.sum(), m.sum(), g.sum(), 0])
    extra.extend(
        [
            (exact & camera.any(-1)).sum(),
            (m & turn.any(-1)).sum(),
            (g & camera.any(-1)).sum(),
            0,
        ]
    )
    return np.r_[n, extra]


def metrics(ns):
    n = ns[..., :-20]
    m = drift.scores(n)
    out = {
        name: m[name]
        for name in (
            "exact",
            "buttons_exact",
            "active_exact",
            "idle_false",
            "both_f1",
            "triple_f1",
            "forward_turn_f1",
            "yaw_f1",
            "pitch_f1",
            "mae_pitch",
            "mae_yaw",
        )
    }
    for field in ("ticks", "active", "both_match", "both_guess", "both_true"):
        out[field] = n[..., drift.FIELDS.index(field)]
    out["exact_count"] = n[..., drift.FIELDS.index("exact")]
    for i, name in enumerate(EXTRA):
        tp, p, q, edges = np.moveaxis(ns[..., -20 + i * 4 :][..., :4], -1, 0)
        out[name + "_f1"] = 2 * tp / np.maximum(1, p + q)
        if name in ("jump", "sprint", "lateral"):
            out[name + "_presses"] = edges
        else:
            out[name + "_matches"] = tp
    return out


def score(z, y, w):
    rows = []
    for rate in range(len(vpt.RATES)):
        keys, c = simulate(z[:, rate], w)
        rows.append([counts(y, keys[name], c) for name in METHODS])
    return np.asarray(rows)


def compact(m):
    return {
        k: (
            int(v)
            if k.endswith(
                ("_count", "_matches", "_presses", "_guess", "_true", "_match")
            )
            or k in ("ticks", "active")
            else round(float(v), 7)
        )
        for k, v in m.items()
    }


def report(data):
    aggregate = data.sum(axis=0)
    result = {}
    for r, rate in enumerate(vpt.RATES):
        row = {
            name: compact(metrics(aggregate[r, i])) for i, name in enumerate(METHODS)
        }
        result[rate] = (
            row
            if r == 0 or any(v != row["drift"] for v in row.values())
            else {"drift": row["drift"], "all_equal": True}
        )
    return result


def criteria(data):
    """Paired sampling unit is a complete episode, never an individual frame."""
    rng = np.random.default_rng(SEED)
    n = len(data)
    fast = data[:, 0]
    group = rng.multinomial(n, np.full(n, 1 / n), size=DRAWS)
    pools = group @ fast.reshape(n, -1)
    pools = pools.reshape(DRAWS, *fast.shape[1:])
    m = metrics(pools[:, 0])
    r = metrics(pools[:, -1])
    ci = {
        k: np.quantile(r[k] - m[k], [0.025, 0.975]).round(7).tolist()
        for k in (
            "exact",
            "active_exact",
            "both_f1",
            "multi_turn_f1",
            "sprint_f1",
            "jump_f1",
            "triple_f1",
        )
    }
    base = metrics(fast[:, 0].sum(0))
    final = metrics(fast[:, -1].sum(0))
    simple = metrics(fast[:, 1].sum(0))
    checks = {
        "exact_ci_above_zero": ci["exact"][0] > 0.0,
        "more_exact_simultaneous": final["both_match"] > base["both_match"]
        and final["both_f1"] > base["both_f1"],
        "beat_raw_hysteresis": final["exact"] > simple["exact"]
        and final["both_f1"] > simple["both_f1"],
        "other_actions": all(
            final[k] >= base[k]
            for k in ("forward_turn_f1", "triple_f1", "active_exact")
        ),
        "preserve_keys": all(
            final[k] + 0.005 >= base[k] for k in ("sprint_f1", "jump_f1")
        ),
        "no_more_idle_or_edges": all(
            final[k] <= base[k]
            for k in ("idle_false", "sprint_presses", "jump_presses")
        ),
        "unchanged_sparse": np.array_equal(data[:, 1:, 0], data[:, 1:, -1]),
    }
    return {
        "checks": {k: bool(v) for k, v in checks.items()},
        "paired_95_delta": ci,
        "pass": bool(all(checks.values())),
    }


def lockdata():
    if vpt.sha(vpt.MOD.read_bytes()) != vpt.TIMING:
        raise ValueError("Timing JAR mismatch")
    return {
        "revision": vpt_stream.REV,
        "split": vpt_stream.SPLIT,
        "jar": vpt.TIMING,
        "data": list(map(list, EPISODES)),
        "train": list(vpt.TRAIN),
        "development": list(vpt.DEV),
        "sha256": {str(p): vpt.sha(p.read_bytes()) for p in SOURCES},
        "parameters": PARAMETERS,
        "methods": list(METHODS),
        "schedules": list(vpt.RATES),
        "acceptance": "All seven criteria() checks. 20 Hz primary. Other streams must equal baseline. No tuning from held episodes.",
        "draws": DRAWS,
        "bootstrap_seed": SEED,
    }


def validate_episodes():
    """The split and identity list must be independent of rehearsal."""
    used = set(vpt.TRAIN + vpt.DEV)
    shards = set()
    for path in vpt.SOURCES:
        for row in json.loads(path.read_bytes()):
            used.add(row["episode"])
            shards.add((row["group"], row["shard"]))
    for uid, shard, _, _, size in EPISODES:
        key = (uid.split("/")[0], shard)
        if uid in used or key in shards or size > 150_000_000:
            raise ValueError(f"Reused or oversize episode {uid}")
        used.add(uid)
        shards.add(key)


def freeze(cache, training):
    validate_episodes()
    model_data = WEIGHTS.read_bytes()
    train = json.loads(training.read_bytes())
    if vpt.sha(model_data) != train["model_sha256"]:
        raise ValueError("Model hash")
    weights = model.decode(model_data)
    data = np.stack([score(*vpt.load(cache, row), weights) for row in vpt.known("dev")])
    save(
        DEV, {"training": train, "development": report(data), "checks": criteria(data)}
    )
    save(FREEZE, lockdata())


def run(folder):
    validate_episodes()
    lock = lockdata()
    if lock != json.loads(FREEZE.read_bytes()) or HELD.exists():
        raise ValueError("Run requires a new report and frozen code, weights and data")
    folder.mkdir(parents=True, exist_ok=True)
    folds = vpt.split()
    w = model.decode(WEIGHTS.read_bytes())
    slug = vpt.sha(FREEZE.read_bytes())
    selected = []
    statistics = []
    with TemporaryDirectory(dir=folder) as temp:
        classes = Path(temp)
        vpt.compile_sources([vpt.JAVA], classes, [vpt.MOD])
        for uid, shard, offset, start, size in EPISODES:
            if folds[uid] != "test":
                raise ValueError(f"Not from test split: {uid}")
            result = folder / (uid.replace("/", "-") + ".json")
            if not result.exists():
                print("Downloading", uid, size, flush=True)
                row, raw = vpt.scan(uid.split("/")[0], shard, folds, offset)
                if (row["episode"], row["start"], row["bytes"], row["fold"]) != (
                    uid,
                    start,
                    size,
                    "test",
                ):
                    raise ValueError("Header changed")
                with TemporaryDirectory(dir=folder) as home:
                    source = Path(home) / "episode.mp4"
                    row["sha256"] = vpt.video(row, source)
                    output = vpt.pipe(
                        source, vpt.jvm(classes, "PulseReplay", row["count"])
                    )
                n = row["count"] // vpt.TICKS
                z = np.frombuffer(output, dtype=vpt.DTYPE).reshape(n, 5, vpt.TICKS)
                vpt.check(z)
                a, agreement = vpt.actions(raw)
                y = a[: n * vpt.TICKS].reshape(n, vpt.TICKS, 11)
                row.update(
                    axis_agreement=agreement,
                    windows=n,
                    telemetry_sha256=vpt.sha(output),
                )
                stats = score(z, y, w)
                save(result, {"frozen": slug, "source": row, "counts": stats.tolist()})
                del a, y, z, output, raw
            rec = json.loads(result.read_bytes())
            if rec["frozen"] != slug or rec["source"]["episode"] != uid:
                raise ValueError("Unexpected cached aggregate")
            selected.append(rec["source"])
            statistics.append(np.array(rec["counts"]))
            print("Scored", uid, selected[-1]["windows"], flush=True)
    data = np.stack(statistics)
    by_episode = {}
    for meta, v in zip(selected, data, strict=True):
        row = {}
        for method, i in [("drift", 0), ("balance", -1)]:
            m = compact(metrics(v[0, i]))
            row[method] = {
                k: m[k]
                for k in (
                    "ticks",
                    "exact",
                    "active_exact",
                    "both_match",
                    "both_f1",
                    "sprint_f1",
                    "jump_f1",
                    "triple_f1",
                )
            }
        by_episode[meta["episode"]] = row
    save(
        HELD,
        {
            "freeze_sha256": slug,
            "sources": selected,
            "results": report(data),
            "paired": criteria(data),
            "per_episode_20hz": by_episode,
        },
    )


if __name__ == "__main__":
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("cache", type=Path)
    args.add_argument(
        "--freeze", type=Path, help="Training log for a new development freeze"
    )
    opts = args.parse_args()
    if opts.freeze:
        freeze(opts.cache, opts.freeze)
    else:
        run(opts.cache)
