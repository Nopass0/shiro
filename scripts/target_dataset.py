"""Build target choice groups from fixed camera-OCR output and OS-Atlas boxes."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

from shira.read_target import Candidates, normalized, similarity


def join(source, path):
    import ijson

    from scripts.get_data import CORPORA, digest

    if not digest(path, CORPORA["windows"][-1]):
        raise ValueError("Unexpected annotations")
    keep = set(json.loads((source / "frames.json").read_text("utf8")))
    data = {}
    with path.open("rb") as f:
        for r in ijson.items(f, "item", use_float=True):
            if r["img_filename"] in keep:
                data[r["img_filename"]] = r["elements"]
    if data.keys() != keep:
        raise ValueError("incomplete labels")
    (source / "labels.json").write_text(json.dumps(data, ensure_ascii=False), "utf8")


def day(file):
    return {"20240821": "dev", "20240827": "test"}.get(file[:8], "train")


def data(source, name="angled.npz"):
    labels = json.loads((source / "labels.json").read_text("utf8"))
    captures = json.loads((source / "frames.json").read_text("utf8"))
    seen = set()
    with gzip.open(source / name, "rt", encoding="utf8") as f:
        for line in f:
            fn, w, h, boxes = json.loads(line)
            sha = captures[fn][2]
            if sha in seen:
                raise ValueError("duplicate frame")
            seen.add(sha)
            parts = [(x / w, y / h, r / w, b / h, s, c) for x, y, r, b, s, c in boxes]
            proposals = Candidates(parts)
            ref = labels[fn]
            texts = [normalized(r["instruction"][:128]) for r in ref]
            for query, r in zip(texts, ref):
                yield day(fn), proposals, query, texts.count(query), r["bbox"]
            # Inject absent Cyrillic and Latin labels with a unique suffix.
            # These are much easier than confusable controls and reported separately.
            suffix = hashlib.sha256(fn.encode()).hexdigest()[:6]
            for extra in ["накладная " + suffix, "refund " + suffix]:
                yield day(fn), proposals, extra, -1, None
            for q in texts:
                if 5 <= len(q) <= 45:
                    hard = q + " 95"
                    if hard not in texts:
                        yield day(fn), proposals, hard, -2, None
                        break


def correct(part, box):
    if box is None:
        return False
    x, y, r, b = box
    return x <= (part[0] + part[2]) / 2 <= r and y <= (part[1] + part[3]) / 2 <= b


def russian(source):
    labels = json.loads(source.with_suffix(".json").read_text("utf8"))
    with gzip.open(source, "rt", encoding="utf8") as f:
        for line in f:
            name, w, h, boxes = json.loads(line)
            split = name.split("-")[0]
            items, missing, _, _ = labels[name]
            obs = Candidates(
                [(x / w, y / h, r / w, b / h, s, c) for x, y, r, b, s, c in boxes]
            )
            texts = [normalized(r["instruction"]) for r in items]
            for query, item in zip(texts, items):
                yield split, obs, query, texts.count(query), item["bbox"]
            for s in missing:
                yield split, obs, normalized(s), -2, None
            yield split, obs, "гипотеза и эксперимент", -1, None


def run(source, out, loader=data):
    out.mkdir(parents=True, exist_ok=True)
    groups = {s: [[], [], []] for s in ("train", "dev", "test")}
    for i, (split, obs, query, copies, box) in enumerate(loader(source)):
        if not i % 5000:
            print("requests", i, flush=True)
        a, y, groupspec = groups[split]
        first = len(a)
        exact = old = -1
        baseline = (0.0, 0.0)
        conf = 0.0
        oracle = 0
        for q, p in zip(obs.words, obs.parts):
            oracle = max(oracle, int(correct(p, box)))
            if p[5] < 0.60:
                continue
            if q.raw == query and p[5] > conf:
                exact = int(correct(p, box))
                conf = p[5]
            match = similarity(query, q.raw)
            if match >= 0.74 and (match, p[5]) > baseline:
                old = int(correct(p, box))
                baseline = (match, p[5])
        for idx, v in obs.compare(query):
            a.append(v)
            y.append(correct(obs.parts[idx], box))
        groupspec.append((first, len(a), copies, exact, old, oracle, len(query)))
    for s, (x, y, g) in groups.items():
        print(s, len(g), len(x), sum(y))
        np.savez(out / (s + ".npz"), x=np.float32(x), y=np.uint8(y), groups=np.int32(g))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--source", type=Path, default=Path("runs/atlas"))
    p.add_argument("--clean", action="store_true")
    p.add_argument("--russian", action="store_true")
    p.add_argument("--annotations", type=Path, default=Path("data/raw/windows.json"))
    p.add_argument("--out", type=Path, default=Path("runs/read-target"))
    a = p.parse_args()
    if a.russian:
        run(a.source, a.out, russian)
        raise SystemExit(0)
    if not (a.source / "labels.json").exists():
        join(a.source, a.annotations)
    run(a.source, a.out, (lambda src: data(src, "clear.npz")) if a.clean else data)
