"""Unseen natural speech. Spoken words define a retrieval problem with decoys.

The screen is represented by a known list of captions (3 to 48 in paired trials).
No speaker, audio, caption, or per-record identifier is in the report. Do not
train on any of these shards. Delete each verified partition before the next.
"""

from __future__ import annotations

import argparse
import functools
import hashlib
import io
import json
import random
import re
import tempfile
import time
from collections import Counter
from pathlib import Path

import numpy as np

from bench.far_audio import pcm
from bench.help_voice_data import Stream
from bench.one_rank import GRAPH
from bench.point_speech_data import SETS, captions
from bench.short_crowd import download
from bench.short_ru import FILES
from shira.one_value import edits, fold
from shira.point_speech import CUES, PointSpeech, decode, label, reply, request

PIN = "51a958d7e304a78e416b24a41bfaed840fc717cc425f697b0b0d0f5df059be93"
COMMANDS = frozenset(
    [
        "открой",
        "скажи",
        "поставь",
        "включи",
        "выключи",
        "нажми",
        "отправь",
        "перейди",
        "сохрани",
        "дай",
        "добавь",
        "запусти",
        "позвони",
        "откройте",
        "покажите",
        "смотреть",
        "напиши",
        "удали",
    ]
)


def normalize(text):
    return fold(" ".join(re.findall("[а-яё]+", text.lower())))


def category(key):
    if request(key):
        return request(key)
    cue, _, body = key.partition(" ")
    if cue in CUES:
        return "invalid", body
    if cue in COMMANDS:
        return "command", body
    return None


@functools.lru_cache(maxsize=1)
def base():
    return {w for part in SETS for row in captions(part) for w in row if label(w)}


def task(words, ref, group, i):
    """Label lists do not depend on the recognizer or its errors."""
    rng = random.Random(5142 + i)
    choices = sorted(words - {ref}, key=lambda w: (edits(ref, w), w))
    n = 13 if label(ref) else 14
    subset = choices[:5] + rng.sample(choices[5:], n - 5)
    if label(ref):
        subset.append(ref)
    rng.shuffle(subset)
    if group in CUES:
        yield "present", subset, subset.index(ref)
        absent = subset.copy()
        absent.remove(ref)
        yield "absent", absent, -1
        yield "duplicate", subset + [ref], -1
    else:
        yield group, subset, -1


def paired_tasks(words, ref, group, i):
    """Predetermine all alternatives before looking at the decoded transcripts."""
    rng = random.Random(630471 + i)
    choices = sorted(words - {ref}, key=lambda w: (edits(ref, w), w))
    for size in (3, 8, 14, 16, 23, 37, 48):
        near = min(size - 2, 5)
        slots = size - int(bool(label(ref)))
        names = choices[:near] + rng.sample(choices[near:], slots - near)
        if label(ref):
            names.append(ref)
        rng.shuffle(names)
        if group not in CUES:
            yield f"{size}_{group}", names, -1
            continue
        index = names.index(ref)
        yield f"{size}_present", names, index
        gone = names.copy()
        gone[index] = next(w for w in choices if w not in names)
        yield f"{size}_absent", gone, -1
        twins = names.copy()
        twins[(index + rng.randint(1, size - 1)) % size] = ref
        yield f"{size}_duplicate", twins, -1


def run(work, dest, graph, *, paired=False):
    import pyarrow.parquet as pq
    import soundfile as sf

    weights = Path("models/point_speech.npz")
    assert hashlib.sha256(weights.read_bytes()).hexdigest() == PIN
    assert hashlib.sha256(graph.read_bytes()).hexdigest() == GRAPH
    net = PointSpeech(weights)
    asr = Stream(graph)
    total = n = seconds = 0
    results = {}
    by_cue = {}
    timing = []
    if work is not None:
        Path(work).mkdir(parents=True, exist_ok=True)
    for i in range(len(FILES)):
        with tempfile.TemporaryDirectory(dir=work) as tmp:
            path = download(Path(tmp), i)
            with pq.ParquetFile(path) as src:
                text = src.read(columns=["text"]).column("text")
                pool = set(base())
                for value in text:
                    parsed = category(normalize(value.as_py()))
                    if parsed and label(parsed[1]):
                        pool.add(parsed[1])
                for batch in src.iter_batches(
                    batch_size=16, columns=["text", "audio"], use_threads=False
                ):
                    for item in batch.to_pylist():
                        total += 1
                        spec = category(normalize(item["text"]))
                        if spec is None:
                            continue
                        cue, ref = spec
                        n += 1
                        data = item["audio"]["bytes"]
                        if len(data) > 2**20:
                            raise ValueError("input size")
                        samples, rate = sf.read(io.BytesIO(data), dtype="float32")
                        assert samples.ndim == 1 and rate == 16000
                        seconds += len(samples) / rate
                        raw, logp = asr.process(pcm(samples))
                        message = reply(
                            n, 1, raw, list(logp.reshape(-1, 10, 35)), False
                        )
                        x = decode(raw, message.get("data"))
                        word = request(raw)
                        active = x is not None and word is not None
                        count = by_cue.setdefault(cue, Counter())
                        count["n"] += 1
                        count["signal"] += int(bool(raw))
                        count["cue"] += int(active)
                        count["guide"] += int("guide" in message)
                        form = paired_tasks if paired else task
                        for name, labels, target in form(pool, ref, cue, total):
                            stats = results.setdefault(name, Counter())
                            stats["n"] += 1
                            ix = exact = -1
                            if active:
                                start = time.thread_time_ns()
                                chosen = net.pick(raw, x, labels)
                                timing.append((time.thread_time_ns() - start) / 1e6)
                                if chosen:
                                    ix = chosen[0]
                                if labels.count(word[1]) == 1:
                                    exact = labels.index(word[1])
                            if target >= 0:
                                count["literal"] += int(target == exact)
                                count["learned"] += int(target == ix)
                                stats["gained"] += int(ix == target and exact != target)
                                stats["lost"] += int(ix != target and exact == target)
                            for mode, prediction in (
                                ("literal", exact),
                                ("learned", ix),
                            ):
                                key = (
                                    "correct"
                                    if prediction == target
                                    else "miss"
                                    if prediction < 0
                                    else "wrong"
                                )
                                stats[mode + "_" + key] += 1
        print(i, n, total, flush=True)
    out = {
        "sources": [digest for _, digest in FILES],
        "weights": PIN,
        "graph": GRAPH,
        "paired": paired,
        "count": total,
        "analyzed": n,
        "duration_s": round(seconds, 3),
        "by_cue": by_cue,
        "outcomes": results,
        "thread_ms": np.percentile(timing, [50, 95, 99, 100]).round(3).tolist(),
    }
    print(json.dumps(out, ensure_ascii=False))
    dest.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--graph", type=Path, default=Path(".local/models/tone.onnx"))
    p.add_argument("--work", type=Path)
    p.add_argument(
        "--report", type=Path, default=Path("reports/point_speech_twins_golos.json")
    )
    p.add_argument("--paired", action="store_true")
    a = p.parse_args()
    if a.paired and a.report == p.get_default("report"):
        a.report = a.report.with_name("point_speech_golos_sizes.json")
    run(a.work, a.report, a.graph, paired=a.paired)
