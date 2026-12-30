"""One-shot signal identification under time shift. No network, recording or playback."""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
from pathlib import Path
from time import thread_time_ns

import numpy as np

from bench.known_audio_fit import audit, counts, read, reference
from bench.known_audio_pairs import PARTS, ROOT, SHIFT, trials
from bench.known_rooms import NAMES, load
from shira.known_sound import EVERY, HOP, PACKET, SPAN, Head, Stream, enroll

PIN = "0b4cea77d6ae5ae86f9f77e478b44069bc8cbf7388ebb9b114e913f79b1b8f80"


def read_head():
    file = Path("models/known_audio.npz")
    if hashlib.sha256(file.read_bytes()).hexdigest() != PIN:
        raise ValueError("unregistered checkpoint")
    return Head(file)


def run_stream(ref, model, query, stats):
    stream = Stream(ref, model)
    times = []
    scores = []
    for packet in query[: len(query) // PACKET * PACKET].reshape(-1, PACKET):
        t = thread_time_ns()
        value = stream.step(packet)
        times.append(thread_time_ns() - t)
        if value is not None:
            scores.append(value)
    stats.extend(np.array(times[: len(times) // 4 * 4]).reshape(-1, 4).sum(1).tolist())
    return np.asarray(scores)


def long_test(home, split, model, stats):
    # Time and false alarms across continuous raw sound, one template at a time.
    refs = {}
    for c, num, rep, kind, _, _, _, sig, _, _ in trials(home, split, 2):
        if not rep and not kind and c not in refs:
            refs[c] = (num, sig)
    result = {}
    names = NAMES[PARTS.index(split)]
    for j, name in enumerate(names):
        pcm = np.rint(load(home, name) * 32768).astype("<i2")
        key = 12 + j if split == "test" and j < 4 else 2 * j + 1
        num, sig = refs[key]
        scores = run_stream(sig, model, pcm, stats)
        high = scores >= model.cut
        groups = int(np.sum(np.diff(np.r_[False, high].astype(int)) == 1))
        result[name] = {
            "ref": num,
            "hops": len(scores),
            "frames": int(high.sum()),
            "episodes": groups,
            "max": float(scores.max()),
        }
        print(name, groups, round(float(scores.max()), 4), flush=True)
    if split == "test":
        from bench.fleurs import recordings

        digest = hashlib.sha256()
        allwaves = []
        for _, _, wav in itertools.islice(recordings(), 96):
            digest.update(wav.tobytes())
            allwaves.append(wav)
        pcm = np.concatenate(allwaves)
        num, sig = refs[0]
        scores = run_stream(sig, model, pcm, stats)
        high = scores >= model.cut
        groups = int(np.sum(np.diff(np.r_[False, high].astype(int)) == 1))
        result["speech"] = {
            "ref": num,
            "hops": len(scores),
            "frames": int(high.sum()),
            "episodes": groups,
            "max": float(scores.max()),
            "seconds": len(pcm) / 16000,
            "count": len(allwaves),
            "sha": digest.hexdigest(),
        }
        print("speech", groups, round(float(scores.max()), 4), flush=True)
    return result


def check(home, root, split, dest):
    model = read_head()
    m, x = read(root, split)
    fit = json.loads(Path("reports/known_audio_fit.json").read_text())
    assert PIN == next(r for r in fit["models"] if r["path"] == fit["winner"])["sha"]
    totals = []
    ref_stats = []
    score = model.score(x)
    lead = 0
    delta = 0
    seen = 0
    for i, (c, num, rep, kind, step, end, base, sig, target, start) in enumerate(
        trials(home, split, 2)
    ):
        assert tuple(m[i]) == (c, num, rep, kind, step, end)
        if start >= 0 and score[i].max() >= model.cut:
            first = (np.argmax(score[i] >= model.cut) + SPAN // EVERY) * SHIFT
            lead += int(first < start)
        if rep == 0 and kind == 0:
            t = thread_time_ns()
            stored = enroll(base)
            ref_stats.append(thread_time_ns() - t)
            assert np.array_equal(stored.codes, sig.codes)
            live = run_stream(stored, model, target, totals)
            delta = max(delta, float(np.max(np.abs(score[i] - live))))
            assert np.array_equal(score[i] >= model.cut, live >= model.cut)
            seen += 1
    by_class = {}
    for c in np.unique(m[:, 0]):
        mask = m[:, 0] == c
        by_class[str(c)] = counts(m[mask], score[mask], model.cut)
    raw = counts(m, score, model.cut)
    unseen = m[:, 0] >= 12
    summary = {
        "weights": PIN,
        "cut": float(model.cut),
        "data": audit((m, x)),
        "result": raw,
        "before_query": lead,
        "baseline": reference((m, x), fit["baseline"]),
        "by_type": by_class,
        "unseen": counts(m[unseen], score[unseen], model.cut) if unseen.any() else {},
        "stream_verification": {"count": seen, "max_error": delta},
        "signature": sig.size,
    }
    print(raw, flush=True)
    summary["background"] = long_test(home, split, model, totals)
    summary["cost_us"] = {
        "hop_every_ms": HOP * EVERY / 16,
        "events": len(totals),
        "percentiles": [50, 95, 99, 100],
        "hop": np.round(np.percentile(totals, [50, 95, 99, 100]) / 1e3, 1).tolist(),
        "enroll": np.round(
            np.percentile(ref_stats, [50, 95, 99, 100]) / 1e3, 1
        ).tolist(),
    }
    print(summary["cost_us"], flush=True)
    dest.write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("split", choices=PARTS[1:])
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--home", type=Path, required=True)
    args = p.parse_args()
    check(
        args.home, args.root, args.split, Path(f"reports/known_audio_{args.split}.json")
    )
