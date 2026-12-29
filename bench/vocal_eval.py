"""Compare runtime sound decisions on complete unseen clips and causal windows."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from collections import deque
from pathlib import Path

import numpy as np

from bench.vocal_frames import ESC, Data, encode
from bench.vocal_gate import CODE, ROOT, read
from scripts.get_noise import NAMES
from scripts.get_noise import ROOT as BACKGROUND
from scripts.get_vocal import CATS, GRAPH, SHA
from shira.events import SoundScene, choose
from shira.sound_tags import Tags

SOURCE = Path("models/events.npz")


def pack(tag):
    # Reuse the exact desktop methods, bypass only the already-cached graph.
    scene = SoundScene.__new__(SoundScene)
    scene.w = read(SOURCE)
    scene.tags = tag
    scene.names = [str(i) for i in range(521)]
    scene.history = {"mic": deque(maxlen=4), "desktop": deque(maxlen=4)}
    return scene


def grouped(hits, subjects):
    merged, group = np.unique(subjects, return_inverse=True)
    numerator = np.bincount(group, weights=hits)
    denominator = np.bincount(group)
    rng = np.random.default_rng(523611)
    draws = rng.integers(0, len(merged), size=(4096, len(merged)), dtype=np.int32)
    mean = numerator[draws].sum(1) / denominator[draws].sum(1)
    stats = np.quantile(mean, [0.025, 0.975])
    return {
        "speakers": len(merged),
        "mean": round(float(hits.mean()), 6),
        "interval_95": stats.round(6).tolist(),
    }


def recording(scene, x, truth, source, stamps):
    scene.reset()
    # Timeline reset on a new source fixture. No previous predictions leak.
    obs = []
    last = None
    for row, end in zip(x, stamps, strict=True):
        if last is not None and end - last > 0.50:
            scene.history[source].clear()
        last = end
        v = scene.observe(row[:521], row[521:], source)
        obs.append(
            (
                int(CODE[v["code"]]),
                float(v["confidence"]),
                round(float(end) * 1000, 3),
                v["basis"],
            )
        )
    peak = max(obs, key=lambda r: r[1], default=(-1, 0, 0, ""))
    event = max(
        (o for o in obs if 0 <= o[0] < 15 and o[1] >= 0.38),
        key=lambda r: r[1],
        default=(-1, 0, 0, ""),
    )
    any_hit = [o for o in obs if o[0] == truth and o[1] >= 0.38]
    return (
        peak[0],
        event[0],
        len(obs),
        sum(i == truth for i, *_ in obs),
        len(any_hit),
        any_hit[0][2] if any_hit else -1.0,
        sum(0 <= i < 15 and p >= 0.38 for i, p, *_ in obs),
        sum(0 <= i < 15 and i != truth and p >= 0.38 for i, p, *_ in obs),
        sum(0 <= i < 15 and p >= 0.38 and b == "specialist" for i, p, _, b in obs),
    )


def aggregate(rows, truth):
    a = np.asarray(rows)
    seen = a[:, 4] > 0
    first = a[seen, 5]
    return {
        "clips": len(a),
        "score_highest_including_general": int((a[:, 0] == truth).sum()),
        "highest_specialty_above_watch_threshold": int((a[:, 1] == truth).sum()),
        "any_matching_watch": int(seen.sum()),
        "wrong_watch_possible": int((a[:, 7] > 0).sum()),
        "first_matching_window_ms_p50": round(float(np.median(first)), 2)
        if len(first)
        else None,
        "frames": int(a[:, 2].sum()),
        "frames_right": int(a[:, 3].sum()),
        "watch_threshold_right": int(a[:, 4].sum()),
        "watch_threshold_wrong": int(a[:, 7].sum()),
        "watch_threshold_all": int(a[:, 6].sum()),
        "watch_threshold_by_new_head": int(a[:, 8].sum()),
    }


def closed(tag, d):
    p = tag.posterior(encode(d.mean))
    valid = p.argmax(-1) == d.labels
    out = {}
    for i, source in enumerate(["vocal", "esc10", "speech", "background"]):
        q = d.source == i
        out[source] = {"n": int(q.sum()), "correct": int(valid[q].sum())}
    return out


def run(d, split, tag):
    scene = pack(tag)
    x = d.mean
    clip = np.array([CODE[choose(r[:521], r[521:], scene.w, tag)[0]] for r in x])
    right = clip == d.labels
    pool = {}
    for i, name in enumerate(("vocal", "esc10", "speech")):
        q = d.source == i
        pool[name] = {
            "total": int(q.sum()),
            "correct": int(right[q].sum()),
            "specialty": int(((clip[q] >= 0) & (clip[q] < 15)).sum()),
        }
    q = d.source == 0
    dist = {}
    for i, name in enumerate(CATS):
        m = q & (d.labels == i)
        dist[name] = [int(right[m].sum()), int(m.sum())]
    pool["per_vocal_class"] = dist
    out = {"whole_clip": pool}
    rows = []
    vocal_ids = np.flatnonzero(q)
    t0 = time.monotonic()
    for j in vocal_ids:
        x = d.samples[d.starts[j] : d.starts[j] + d.count[j]].astype("f")
        stamps = 0.975 + 0.480 * np.arange(len(x))
        rows.append(recording(scene, x, d.labels[j], "mic", stamps))
    print("vocal seconds", round(time.monotonic() - t0, 2), flush=True)
    out["vocal_480ms"] = aggregate(rows, d.labels[q])
    vocal_results = np.array(rows)
    out["vocal_by_label"] = {
        k: aggregate(vocal_results[d.labels[q] == j], d.labels[q][d.labels[q] == j])
        for j, k in enumerate(CATS)
    }
    subset = Path("data/cache/streamed.npz")
    with np.load(subset, allow_pickle=False) as z:
        table = z["rows"]
        raw = z["x"]
    vals = []
    env_ids = []
    for fold, cat, lo, hi in table:
        if fold != 3 + split:
            continue
        env_ids.append(cat)
        vals.append(
            recording(scene, raw[lo:hi, 1:], ESC[cat], "desktop", raw[lo:hi, 0])
        )
    vals = np.array(vals)
    env_ids = np.array(env_ids)
    for i, source in enumerate(["esc10_320ms", "speech_320ms"]):
        q0 = (env_ids == 10) == i
        out[source] = aggregate(vals[q0], ESC[env_ids[q0]])
    out["esc10_peak_by_class"] = [
        int((vals[env_ids == j, 0] == ESC[j]).sum()) for j in range(10)
    ]
    rooms = []
    for name in NAMES[split]:
        with np.load(BACKGROUND / (name + ".npz"), allow_pickle=False) as z:
            x = z["data"].astype("f")
        vals0 = recording(scene, x, 16, "mic", 0.992 + np.arange(len(x)) * 0.32)
        rooms.append(
            {
                "scene": name,
                "frames": int(vals0[2]),
                "watch_threshold_all": int(vals0[6]),
                "by_new_head": int(vals0[8]),
            }
        )
    out["DEMAND_320ms"] = rooms
    out["room_watch_threshold"] = sum(v["watch_threshold_all"] for v in rooms)
    out["room_watch_threshold_by_new_head"] = sum(v["by_new_head"] for v in rooms)
    score = np.stack(
        [right[q], vocal_results[:, 0] == d.labels[q], vocal_results[:, 4] > 0]
    ).astype("i")
    return out, score


def log(tag):
    for subject in ("vocal_480ms", "esc10_320ms", "speech_320ms"):
        print(subject, tag[subject], flush=True)
    print(tag["whole_clip"], flush=True)
    print(
        "rooms",
        tag["room_watch_threshold"],
        tag["room_watch_threshold_by_new_head"],
        flush=True,
    )


def assess(path, out, split, folder):
    chosen = read(path)
    tag = Tags(chosen)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    spec = json.loads((folder / "gate.json").read_text())
    manifest = json.loads((folder / "summary.json").read_text())
    if split == 2 and (
        digest != spec["sha256"]
        or spec["run"] != manifest["top"]
        or len(manifest["runs"]) != 12
    ):
        raise ValueError("only the frozen model can see held-out examples")
    data = Data()
    d = data.view(split)
    old, a = run(d, split, None)
    new, b = run(d, split, tag)
    log(old)
    log(new)
    report = {
        "revision": 2,
        "split": ["fit", "development", "test"][split],
        "sources": {
            "VocalSound": SHA,
            "YAMNet": GRAPH,
            "speakers": data.speakers,
            "audio": data.distribution,
            "duplicate_records_removed": data.duplicate,
            "rates": data.rates,
            "before": hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
        },
        "gate_selection": spec,
        "tagging_weights_sha256": digest,
        "weight_count": int(sum(w.size for k, w in chosen.items() if k != "gate")),
        "weight_bytes_including_gate_and_container": path.stat().st_size,
        "training_choice": manifest["top"],
        "closed_specialist": closed(tag, d),
        "before": old,
        "after": new,
        "paired_vocal_clip_difference": {
            name: grouped(b[i] - a[i], d.subject[d.source == 0])
            for i, name in enumerate(["whole", "peak", "any_watch"])
        },
        "limits": [
            "Clip labels are weak. Frame labels refer to the original clip, not a hand-timed event.",
            "VocalSound cached windows are 975 ms long at a 480 ms hop including end padding.",
            "ESC-10 and FLEURS use the desktop 320 ms schedule and the sample gate, with no microphone, VAD, device delay or missed callbacks.",
            "DEMAND 5 minute scenes have no timestamped target annotations. Count activations as a background stress test, not labelled false positives.",
            "A watch threshold counts a potential notification. A real one-shot subscription is cancelled on first hit.",
            "General vocabulary includes sounds outside the specialist target set. This is not a detector for emergency or medical use.",
        ],
    }
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder", type=Path, default=ROOT)
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--test", action="store_true")
    a = p.parse_args()
    assess(a.weights, a.out, 2 if a.test else 1, a.folder)
