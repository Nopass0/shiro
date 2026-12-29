"""Aggregate evaluation of frozen screen pointing models, never desktop input."""

from __future__ import annotations

import argparse
import json
import platform
import statistics
import time
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

from bench.glyph_window import load
from bench.window_set import (
    CACHE,
    DEV,
    TEST,
    TRAIN,
    additions,
    controls,
    frames,
    path_for,
    read,
)
from scripts.windesk import LABELS, REV, ROOT, SLUG, sha
from shira.glyphs import Glyphs
from shira.language import Element, clean, view, words
from shira.policy import Policy
from shira.quick_ocr import QuickReader
from shira.read_target import ReadTarget
from shira.window_features import Frame
from shira.window_point import WindowPoint
from shira.window_text import Cue

MODELS = Path("models")
REPORTS = Path("reports")
LOCK = REPORTS / "window-freeze.json"
WINE_HASH = "a692b83e3b09d910eed2ff9a908df2a561938a5f5f631332aaec3c82fdd0e870"
DEFAULT_TIERS = (0.0, 0.5, 0.6, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95)
FILES = (
    "scripts/windesk.py",
    "bench/window_eval.py",
    "bench/window_set.py",
    "bench/window_synthetic.py",
    "bench/window_train.py",
    "bench/glyph_window.py",
    "bench/screen_eval.py",
    "bench/quick_ocr.py",
    "shira/window_point.py",
    "shira/window_features.py",
    "shira/window_text.py",
    "shira/quick_ocr.py",
    "shira/printnet.py",
    "shira/language.py",
    "shira/glyphs.py",
    "shira/glyph_dense.py",
    "shira/glyph_vocab.py",
    "shira/glyph_contours.py",
    "shira/icons.py",
    "shira/read_target.py",
    "shira/ocr.py",
    "shira/policy.py",
    "shira/optim.py",
    "models/window_point.npz",
    "models/window_read.onnx",
    "models/glyphs.onnx",
    "models/glyph_check.onnx",
    "models/policy.npz",
    "models/read_target.npz",
)
DEFINITION = (
    "One screenshot and one request. First discrete pixel center in the answer "
    "rectangle, inclusive WinDeskGround edges. No desktop access, input or task "
    "completion. Top-k counts individual candidates. A proposal inside can be coincidental."
)


def snapshot():
    if TRAIN & DEV or TRAIN & TEST or DEV & TEST:
        raise ValueError("application domains must not overlap")
    return {
        "dataset": SLUG,
        "revision": REV,
        "annotation_sha256": LABELS,
        "protocol": DEFINITION,
        "domains": {
            k: sorted(v) for k, v in (("train", TRAIN), ("dev", DEV), ("test", TEST))
        },
        "files": {path: sha(Path(path).read_bytes()) for path in FILES},
        "wine_private_spec_sha256": WINE_HASH,
        "tiers": list(DEFAULT_TIERS),
        "probe_screens": 24,
    }


def require_lock():
    if not LOCK.exists() or json.loads(LOCK.read_text("utf8")) != snapshot():
        raise ValueError("Run the development benchmark and freeze all inputs first")
    return sha(LOCK.read_bytes())


def write(path, report, exclusive=False):
    data = json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
    with path.open("x" if exclusive else "w", encoding="utf8") as out:
        out.write(data)


def stats(values):
    if not len(values):
        return {}
    return {
        "n": len(values),
        "median": round(float(np.median(values)), 3),
        "p95": round(float(np.percentile(values, 95)), 3),
        "mean": round(float(np.mean(values)), 3),
    }


def accuracy(ok, n):
    return {"ok": int(ok), "n": int(n), "rate": round(float(ok / n), 5) if n else None}


def brief(records):
    n = len(records)
    return {
        "queries": n,
        "top1": accuracy(sum(r["hit"] for r in records), n),
        "top3": accuracy(sum(r["top3"] for r in records), n),
        "top5": accuracy(sum(r["top5"] for r in records), n),
        "no_candidate": accuracy(sum(not r["possible"] for r in records), n),
        "offered": accuracy(sum(r["default"] for r in records), n),
        "correct_if_offered": accuracy(
            sum(r["hit"] and r["default"] for r in records),
            sum(r["default"] for r in records),
        ),
    }


def bootstrap(records, baseline):
    """Cluster bootstrap: all queries on the same image stay together."""
    groups = defaultdict(lambda: np.zeros(4, np.int32))
    for r in records:
        groups[r["image"]] += np.array(
            [1, r["hit"], r["baselines"][baseline], r["possible"]]
        )
    rows = np.asarray(list(groups.values()))
    rng = np.random.default_rng(2279)
    samples = rows[rng.integers(0, len(rows), size=(3000, len(rows)))].sum(axis=1)
    n, ok, control, possible = samples.T

    def ci(x):
        return np.round(np.quantile(x, [0.025, 0.975]), 5).tolist()

    return {
        "unit": "image, sampled with replacement",
        "replicates": 3000,
        "top1_95": ci(ok / n),
        "difference_vs_" + baseline + "_95": ci((ok - control) / n),
        "proposal_recall_95": ci(possible / n),
    }


def summarize(records):
    n = len(records)
    result = brief(records)
    result["images"] = len({r["image"] for r in records})
    result["proposal_recall"] = {
        tag: accuracy(sum(r[tag] for r in records), n)
        for tag in ("original_text", "all_text", "icon", "field", "possible")
    }
    result["baselines"] = {}
    for tag in records[0]["baselines"]:
        right = sum(r["baselines"][tag] for r in records)
        gained = sum(r["hit"] and not r["baselines"][tag] for r in records)
        lost = sum(not r["hit"] and r["baselines"][tag] for r in records)
        result["baselines"][tag] = {
            **accuracy(right, n),
            "gained_vs_this": int(gained),
            "lost_vs_this": int(lost),
        }
    result["top1_if_possible"] = accuracy(
        sum(r["hit"] for r in records), sum(r["possible"] for r in records)
    )
    result["selective"] = {}
    for tier in DEFAULT_TIERS:
        retained = [r for r in records if r["confidence"] >= tier]
        correct = sum(r["hit"] for r in retained)
        result["selective"][str(tier)] = {
            "coverage": accuracy(len(retained), n),
            "correct_if_offered": accuracy(correct, len(retained)),
            "correct_of_total": accuracy(correct, n),
            "wrong_of_total": accuracy(len(retained) - correct, n),
        }
    result["brier_with_zeroed_guards"] = round(
        statistics.mean((r["confidence"] - r["hit"]) ** 2 for r in records), 6
    )
    result["bootstrap"] = bootstrap(records, "mixed")
    result["groups"] = {}
    for group in sorted({key for r in records for key in r["groups"]}):
        selected = [r for r in records if group in r["groups"]]
        result["groups"][group] = brief(selected)
    return result


class Baselines:
    def __init__(self):
        self.policy = Policy(MODELS / "policy.npz")
        self.reader = ReadTarget(MODELS / "read_target.npz")

    def score(self, query, cue, frame, parts, features):
        labels = parts
        text = [Element(row[4], "text", tuple(row[:4]), source="ocr") for row in labels]
        wide = text + [
            Element(g.label, "icon", g.box, source="glyph")
            for g in frame.items
            if g.label != "other"
        ]

        def center(row):
            edges = np.rint(
                np.array(row[:4]) * np.array([frame.width, frame.height] * 2)
            )
            return np.rint((edges[:2] + edges[2:]) * 0.5).astype(np.int32)

        out = {}
        for tag, phrase in (("raw", query), ("parsed", cue.phrase)):
            options = self.reader.rank(phrase, labels)
            out["ReadTarget_" + tag] = center(options[0][1]) if options else None
            glyphs = Glyphs.rank(phrase, frame.items)
            out["Glyphs_" + tag] = glyphs[0][1].point if glyphs else None
            idx, _ = self.policy.point(phrase, wide, query)
            out["Policy_" + tag] = center(wide[idx].box) if idx is not None else None
        lexical = features[: frame.n, 67]
        best = max(
            range(len(lexical)), key=lambda j: (lexical[j], labels[j][5]), default=None
        )
        out["lexical"] = frame.points[best] if best is not None else None
        out["mixed"] = (
            out["lexical"]
            if best is not None and lexical[best] > 0.59
            else out["Glyphs_parsed"]
        )
        return out


def evaluate_case(
    engine,
    baselines,
    frame,
    parts,
    old_count,
    query,
    answer,
    *,
    key,
    groups,
    mode="normalized",
):
    cue = Cue.parse(query)
    start = time.process_time_ns()
    hint, logits = engine.scorer.score(frame, cue)
    elapsed = (time.process_time_ns() - start) / 1e6
    x = frame.features(cue)
    prior = baselines.score(query, cue, frame, parts, x)
    # No proposed coordinates, scores or parsing functions above see the answer box.
    l, t, r, b = answer

    def hit(point):
        if point is None:
            return False
        px, py = point
        if mode == "normalized":
            return bool(l <= px / frame.width <= r and t <= py / frame.height <= b)
        return bool(l <= px < r and t <= py < b)

    ok = np.fromiter((hit(p) for p in frame.points), dtype=bool)
    order = np.argsort(-logits, kind="stable")
    confidence = hint.confidence if hint else -1.0
    original = bool(ok[:old_count].any())
    words_here = bool(ok[: frame.n].any())
    icon = bool(ok[frame.n : frame.end].any())
    field = bool(ok[frame.end :].any())
    groups = list(groups)
    if not words_here:
        groups.append("without_text_center")
    if cue.quoted:
        groups.append("quoted")
    roles = (
        "checkbox",
        "switch",
        "dropdown",
        "entry",
        "icon_request",
        "tab",
        "menu",
        "button",
        "link",
        "toolbar",
        "corner",
        "relation",
    )
    groups.extend(name for name, active in zip(roles, cue.roles, strict=True) if active)
    return {
        "image": key,
        "hit": hit(hint.point if hint else None),
        "top3": bool(ok[order[:3]].any()),
        "top5": bool(ok[order[:5]].any()),
        "confidence": max(0.0, confidence),
        "default": bool(confidence >= engine.scorer.threshold),
        "possible": bool(ok.any()),
        "original_text": original,
        "all_text": words_here,
        "icon": icon,
        "field": field,
        "groups": groups,
        "ms": elapsed,
        "baselines": {k: hit(v) for k, v in prior.items()},
    }


def windesk(part, engine, baselines):
    if part == "test":
        require_lock()
    records = []
    nlabels, nglyphs, nboxes = [], [], []
    prior = {clean(q) for name, qs in frames("train") for q, _ in qs}
    seen = {sha((ROOT / name).read_bytes()) for name, _ in frames("train")}
    reader = QuickReader(MODELS / "window_read.onnx", margin=12)
    repeats = 0
    for i, (name, qs, data) in enumerate(read(part)):
        digest = sha((ROOT / name).read_bytes())
        repeats += int(digest in seen)
        labels = [(*b, k, c) for k, s, role, b, c in data["nodes"] if s == "ocr"]
        old_count = len(labels)
        labels += additions(name, labels, reader)
        items = load(path_for(CACHE, name, "glyph"), visual=False)
        boxes = controls(name)
        frame = Frame(data["size"], labels, items, boxes)
        nlabels.append(len(labels))
        nglyphs.append(len(items))
        nboxes.append(len(boxes))
        for q, box in qs:
            tags = ["domain_" + name.split("/")[0]]
            tags.append("seen_query" if clean(q) in prior else "novel_query")
            records.append(
                evaluate_case(
                    engine,
                    baselines,
                    frame,
                    labels,
                    old_count,
                    q,
                    box,
                    key=digest,
                    groups=tags,
                )
            )
        words.cache_clear()
        view.cache_clear()
        if i % 50 == 49:
            print(part, i + 1, len(records), flush=True)
    report = summarize(records)
    report["png_digests_also_in_train"] = repeats
    report["per_frame"] = {
        "labels": stats(nlabels),
        "glyphs": stats(nglyphs),
        "control_frames": stats(nboxes),
    }
    report["rank_only_cpu_ms"] = stats([r["ms"] for r in records])
    return report


def screenspot(engine, baselines):
    from bench.screen_eval import read_image, tasks
    from shira.glyph_dense import dense_candidates
    from shira.window_features import field_boxes, small_captions

    raw = Path("data/raw")
    cases = defaultdict(list)
    for item in tasks(raw):
        cases[item["img_filename"]].append(item)
    records = []
    with zipfile.ZipFile(raw / "screenspot.zip") as images:
        for i, (name, rows) in enumerate(sorted(cases.items())):
            engine.clear()
            bgr = read_image(images, name)
            labels = engine.reader(bgr)
            old_count = len(labels)
            labels += small_captions(engine.reader.reader, bgr, labels)
            glyphs = dense_candidates(engine.glyphs, bgr)
            screen = Frame(bgr.shape[1::-1], labels, glyphs, field_boxes(bgr))
            for row in rows:
                x, y, w, h = row["bbox"]
                category = "image" if row["data_type"] == "icon" else "text"
                records.append(
                    evaluate_case(
                        engine,
                        baselines,
                        screen,
                        labels,
                        old_count,
                        row["instruction"],
                        (x, y, x + w, y + h),
                        key=i,
                        groups=[category],
                        mode="pixels",
                    )
                )
            words.cache_clear()
            view.cache_clear()
    result = summarize(records)
    result["scope"] = (
        "Familiar ScreenSpot-v2 Windows regression, first point. Excludes right and bottom edges per original benchmark."
    )
    return result


def probe_stream(part, base=Path("/dev/shm/windesk")):
    if part == "probe":
        from bench.window_synthetic import render

        for i in range(24):
            image, queries = render(i, "probe")
            yield image, queries
        return
    raw = (base / "wine-spec.json").read_bytes()
    if sha(raw) != WINE_HASH:
        raise ValueError("Wine labels changed since preregistration")
    for name, info in json.loads(raw).items():
        pixels = (base / "wine" / (name + ".png")).read_bytes()
        if sha(pixels) != info["sha256"]:
            raise ValueError("Expected original fictional Wine screenshots")
        bgr = cv2.imdecode(np.frombuffer(pixels, dtype=np.uint8), cv2.IMREAD_COLOR)
        height, width = bgr.shape[:2]
        tasks = [
            (kind, query, np.array(bounds) / np.array([width, height, width, height]))
            for kind, query, bounds in info["tasks"]
        ]
        tasks.extend(("absent", q, None) for q in info["missing"])
        yield bgr, tasks


def probe(part, engine):
    records = []
    missing = Counter()
    for i, (bgr, tasks) in enumerate(probe_stream(part)):
        engine.clear()
        h, w = bgr.shape[:2]
        for kind, query, bounds in tasks:
            hint = engine.suggest(bgr, query, threshold=0.0)
            if bounds is None:
                missing["trials"] += 1
                missing["offered"] += int(
                    bool(hint) and hint.confidence >= engine.scorer.threshold
                )
                continue
            frame = engine._cache[2]
            _, logits = engine.scorer.score(frame, Cue.parse(query))
            l, t, r, b = bounds
            px, py = (frame.points / [w, h]).T
            ok = (px >= l) & (px < r) & (py >= t) & (py < b)
            order = np.argsort(-logits, kind="stable")
            hit = False
            confidence = 0.0
            if hint:
                x, y = hint.point
                hit = bool(l <= x / w < r and t <= y / h < b)
                confidence = hint.confidence
            records.append(
                {
                    "image": i,
                    "group": kind,
                    "hit": hit,
                    "top3": bool(ok[order[:3]].any()),
                    "top5": bool(ok[order[:5]].any()),
                    "possible": bool(ok.any()),
                    "default": confidence >= engine.scorer.threshold,
                    "confidence": confidence,
                }
            )
    report = brief(records)
    report["frames"] = len({r["image"] for r in records})
    report["absent_false_hints"] = accuracy(missing["offered"], missing["trials"])
    report["groups"] = {
        g: brief([r for r in records if r["group"] == g])
        for g in sorted({r["group"] for r in records})
    }
    return report


def latency(engine, part="dev"):
    first, repeat, shifted = [], [], []
    cpu_first, cpu_repeat = [], []
    agree = Counter()
    reader = QuickReader(MODELS / "window_read.onnx", margin=12)
    for name, queries, data in read(part):
        engine.clear()
        bgr = cv2.imread(str(ROOT / name), 1)
        labels = [(*b, k, c) for k, s, role, b, c in data["nodes"] if s == "ocr"]
        labels += additions(name, labels, reader)
        archive = Frame(
            data["size"],
            labels,
            load(path_for(CACHE, name, "glyph"), visual=False),
            controls(name),
        )
        for j, (query, _) in enumerate([*queries, queries[0]]):
            start = time.perf_counter_ns()
            tic = time.process_time_ns()
            best = engine.suggest(bgr, query, threshold=0)
            cpu = (time.process_time_ns() - tic) * 1e-6
            duration = (time.perf_counter_ns() - start) * 1e-6
            (repeat if j else first).append(duration)
            (cpu_repeat if j else cpu_first).append(cpu)
            if j < len(queries):
                expected, _ = engine.scorer.score(archive, Cue.parse(query))
                agree["queries"] += 1
                agree["same_point"] += int(
                    (best.point if best else None)
                    == (expected.point if expected else None)
                )
                agree["same_advice"] += int(
                    (
                        best.point
                        if best and best.confidence >= engine.scorer.threshold
                        else None
                    )
                    == (
                        expected.point
                        if expected and expected.confidence >= engine.scorer.threshold
                        else None
                    )
                )
        moved = np.roll(bgr, 13, axis=0)
        start = time.perf_counter_ns()
        engine.suggest(moved, queries[0][0], threshold=0)
        shifted.append((time.perf_counter_ns() - start) * 1e-6)
    return {
        "unit": "ms on development, single CPU thread, excludes file decoding and model load",
        "first_wall": stats(first),
        "first_cpu": stats(cpu_first),
        "same_frame_wall": stats(repeat),
        "same_frame_cpu": stats(cpu_repeat),
        "roll_13px_wall": stats(shifted),
        "online_vs_cache": dict(agree),
    }


def artifact(engine):
    import onnxruntime as ort

    return {
        "platform": platform.system(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "opencv": cv2.__version__,
        "onnxruntime": ort.__version__,
        "threads": 1,
        "scope": DEFINITION,
        "threshold": engine.scorer.threshold,
        "weights_sha256": sha((MODELS / "window_point.npz").read_bytes()),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("part", choices=["dev", "freeze", "test"])
    p.add_argument(
        "--windesk-only",
        action="store_true",
        help="Skip optional private and legacy regression probes",
    )
    p.add_argument(
        "--output", type=Path, help="Alternate report location for a repeat evaluation"
    )
    args = p.parse_args()
    if args.part == "freeze":
        development = json.loads((REPORTS / "window-dev.json").read_text("utf8"))
        if development["snapshot"] != snapshot():
            raise ValueError("re-run development after edits")
        write(LOCK, snapshot(), exclusive=True)
        print("Frozen", require_lock())
        return
    if args.part == "test":
        require_lock()
    cv2.setNumThreads(1)
    engine = WindowPoint(MODELS)
    baselines = Baselines()
    report = {"environment": artifact(engine), "snapshot": snapshot()}
    result = windesk(args.part, engine, baselines)
    report[args.part] = result
    print(
        args.part,
        result["top1"],
        result["offered"],
        result["correct_if_offered"],
        flush=True,
    )
    if args.part == "test":
        report["freeze_sha256"] = require_lock()
        if args.windesk_only:
            write(args.output or REPORTS / "window-standalone.json", report)
            return
        report["wine_ru"] = probe("wine", engine)
        report["synthetic_ru"] = probe("probe", engine)
        report["screenspot_regression"] = screenspot(engine, baselines)
        print(
            "Independent probes",
            report["wine_ru"]["top1"],
            report["synthetic_ru"]["top1"],
            report["screenspot_regression"]["top1"],
            flush=True,
        )
    else:
        report["latency_full"] = latency(engine)
        report["latency_fast"] = latency(WindowPoint(MODELS, fast=True))
    write(args.output or REPORTS / f"window-{args.part}.json", report)


if __name__ == "__main__":
    main()
