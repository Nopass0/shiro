"""Independent natural one-word Russian field benchmark (aggregate only).

Pre-register positives against a separate gazetteer, without requiring
membership in the model's own word list. Keep one partition at a time in
a temporary directory. Never persist utterances or speakers.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import re
import tempfile
import time
from collections import Counter
from pathlib import Path

import numpy as np

from bench.far_audio import pcm
from bench.help_voice_data import Stream
from bench.one_rank import DICT, GRAPH
from bench.one_test import WEIGHT
from bench.short_ru import FILES, ROOT
from shira.one_value import OneValue, fold, strip

LIST = "https://raw.githubusercontent.com/hflabs/city/ae661bffe572880472249097c9b29c42b09650ea/city.csv"
SHA = "aefd11fd133881c348e0138b273a300ec6b3909c8f61d8d1d5ffc5e85021ec0d"


def city_set(content):
    if hashlib.sha256(content).hexdigest() != SHA:
        raise ValueError("unrecognized gazetteer")
    out = set()
    for row in csv.DictReader(io.StringIO(content.decode("utf8"))):
        city = row["city"] or (row["region"] if row["region_type"] == "г" else "")
        if city and re.fullmatch("[а-яё]+", city.lower()):
            out.add(fold(city.lower()))
    if not 750 < len(out) < 1300:
        raise ValueError("check column names")
    return out


def gold(text, table, cities):
    seq = re.findall("[а-я]+", fold(text.lower()))
    if len(seq) != 1 or re.search("[a-z0-9]", text.lower()):
        return None
    word = seq[0]
    is_city = word in cities
    is_geo = word in table["город"].original
    is_name = word in table["имя"].original
    if is_city:
        return ("city", word, "город")
    if is_geo:
        return ("other_geo", word, "город")
    if is_name:
        return ("name_form", word, "имя")
    return ("outside", word, "")


def download(folder, i):
    import requests

    size, sha = FILES[i]
    url = ROOT + f"test-{i:05d}-of-00003.parquet"
    dest = folder / "partition.parquet"
    with requests.get(url, stream=True, timeout=(15, 60)) as r:
        if r.status_code != 200:
            raise ValueError(("HTTP status", r.status_code))
        h = hashlib.sha256()
        with dest.open("xb") as file:
            for chunk in r.iter_content(2**20):
                if file.tell() + len(chunk) > size:
                    raise ValueError("oversized input")
                h.update(chunk)
                file.write(chunk)
    if h.hexdigest() != sha or dest.stat().st_size != size:
        raise ValueError("unrecognized data")
    return dest


def run(work, output, graph):
    import pyarrow.parquet as pq
    import requests
    import soundfile as sf

    weights = Path("models/one_value.npz")
    table = Path("models/slot_words.tsv")
    assert hashlib.sha256(weights.read_bytes()).hexdigest() == WEIGHT
    assert hashlib.sha256(table.read_bytes()).hexdigest() == DICT
    assert hashlib.sha256(graph.read_bytes()).hexdigest() == GRAPH
    cities = city_set(requests.get(LIST, timeout=12).content)
    net = OneValue(weights, table)
    asr = Stream(graph)
    summary = {s: Counter() for s in ("city", "other_geo", "name_form", "outside")}
    t0 = time.monotonic()
    observations = total = 0
    costs = []
    for i in range(len(FILES)):
        with tempfile.TemporaryDirectory(dir=work) as tmp:
            path = download(Path(tmp), i)
            with pq.ParquetFile(path) as partition:
                for batch in partition.iter_batches(
                    batch_size=16, columns=["text", "audio"], use_threads=False
                ):
                    for item in batch.to_pylist():
                        total += 1
                        marked = gold(item["text"], net.book, cities)
                        if marked is None:
                            continue
                        group, ref, key = marked
                        co = summary[group]
                        buf = item["audio"]["bytes"]
                        if len(buf) > 2**20:
                            raise ValueError("unexpected file size")
                        samples, rate = sf.read(io.BytesIO(buf), dtype="float32")
                        if samples.ndim != 1 or rate != 16000:
                            raise ValueError("expected mono at 16000 Hz")
                        raw, x = asr.process(pcm(samples))
                        co["total"] += 1
                        co["direct_nonempty"] += int(bool(raw))
                        co["direct_correct"] += int(strip(fold(raw), key) == ref)
                        assert x.shape[0] % 10 == 0
                        blocks = list(x.reshape(-1, 10, 35))
                        if key:
                            start = time.thread_time_ns()
                            v = net.suggest(raw, [key], blocks)
                            costs.append((time.thread_time_ns() - start) / 1e6)
                            answer = fold(v["values"][0].lower()) if v else ""
                            co["in_lexicon"] += int(ref in net.book[key].original)
                            co["learned_correct"] += int(ref == answer)
                            co["learned_error"] += int(bool(answer) and ref != answer)
                            co["learned_abstain"] += int(not answer)
                            co["rescued"] += int(
                                answer == ref and strip(fold(raw), key) != ref
                            )
                        else:
                            name = net.suggest(raw, ["имя"], blocks)
                            city = net.suggest(raw, ["город"], blocks)
                            co["name_suggested"] += int(bool(name))
                            co["city_suggested"] += int(bool(city))
                            co["either"] += int(bool(name or city))
                        observations += 1
                        if observations % 100 == 0:
                            print(
                                "progress",
                                observations,
                                round(time.monotonic() - t0, 1),
                                flush=True,
                            )
            print("partition", i, observations, total, flush=True)
    if total != 9994:
        raise ValueError("unexpected count")
    report = {
        "population": total,
        "one_word": observations,
        "model": WEIGHT,
        "dict": DICT,
        "recognizer": GRAPH,
        "source": [h for _, h in FILES],
        "gazetteer": SHA,
        "catalog_size": len(cities),
        "outcomes": summary,
        "head_thread_p50_p95_ms": np.percentile(costs, [50, 95]).round(3).tolist(),
    }
    print(report["outcomes"])
    output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf8"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--work", type=Path, default=Path("runs"))
    p.add_argument("--output", type=Path, default=Path("reports/short_crowd.json"))
    p.add_argument("--graph", type=Path, default=Path(".local/models/tone.onnx"))
    run(**vars(p.parse_args()))
