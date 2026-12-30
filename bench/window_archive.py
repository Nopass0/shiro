"""Measure read-only caption retrieval on untouched public Windows screenshots.

No full-frame pixels, prompts, application names or OCR output are persisted.
A local-only run. The script has no input path to an operating system window.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from bench.window_archive_set import choose, image_bytes, stats
from scripts.get_vision import VISION
from shira.camera import Camera
from shira.read_target import Word
from shira.watch import LOGIN, Watch, dangerous, normalized, private
from shira.window_paper import WindowPaper

PIXELS = 2073600
ROOT = Path(__file__).resolve().parents[1]
LOCK = ROOT / "reports/window-archive-freeze.json"
SOURCES = (
    "bench/window_archive.py",
    "bench/window_archive_set.py",
    "scripts/atlas_stream.py",
    "scripts/get_data.py",
    "scripts/get_vision.py",
    "scripts/target_dataset.py",
    "shira/watch.py",
    "shira/camera.py",
    "shira/read_target.py",
    "shira/ground.py",
    "shira/memory.py",
    "shira/skills.py",
    "shira/ocr.py",
    "shira/printnet.py",
    "shira/quick_ocr.py",
    "shira/window_address.py",
    "shira/window_box.py",
    "shira/window_control.py",
    "shira/window_features.py",
    "shira/window_paper.py",
    "shira/window_point.py",
    "shira/window_row.py",
    "shira/window_select.py",
    "shira/window_text.py",
    "shira/window_units.py",
    "models/display.onnx",
    "models/read_target.npz",
    "models/window_box.npz",
    "models/window_caption.onnx",
    "models/window_control.npz",
    "models/window_point.npz",
    "models/window_select.npz",
)


def signature():
    hashes = {}
    for name in SOURCES:
        data = (ROOT / name).read_bytes()
        if name.endswith(".py"):
            data = data.replace(b"\r\n", b"\n")
        hashes[name] = sha256(data).hexdigest()
    for name, (_, expected) in VISION.items():
        full = ".local/models/" + name
        hashes[full] = sha256((ROOT / full).read_bytes()).hexdigest()
        if hashes[full] != expected:
            raise ValueError("OCR assets changed")
    return hashes


def frame(raw):
    image = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("Invalid Windows image")
    h, w = image.shape[:2]
    if w * h > PIXELS or max(w, h) > 3840:
        scale = min((PIXELS / (w * h)) ** 0.5, 3840 / max(w, h))
        image = cv2.resize(
            image, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA
        )
    return image


def counterfactual(q, known):
    """One deterministic character edit, never an existing annotated label."""
    for i in sorted(
        range(len(q)), key=lambda n: sha256((q + str(n)).encode()).digest()
    ):
        if not q[i].isalnum():
            continue
        candidates = []
        if i and q[i - 1].isalnum() and q[i] != q[i - 1]:
            candidates.append(q[: i - 1] + q[i] + q[i - 1] + q[i + 1 :])
        if q[i].isdigit():
            c = str((int(q[i]) + 1) % 10)
        else:
            c = {
                "m": "n",
                "w": "v",
                "i": "l",
                "a": "o",
                "e": "c",
                "p": "b",
                "t": "f",
                "u": "v",
            }.get(q[i], "e")
        candidates.append(q[:i] + c + q[i + 1 :])
        for other in candidates:
            if other != q and other not in known:
                return other
    raise ValueError("No unannotated decoy")


def probes(tasks, items):
    known = {s.casefold() for s, _ in items}
    for q, box, kind, _ in tasks:
        if box is None:
            yield q, None, "repeat", kind
            continue
        yield q, box, "target", kind
        other = counterfactual(q, known)
        known.add(other)
        yield other, None, "edit", kind


def grade(box, expected, shape, reason="skip"):
    if box is None:
        return reason
    l, t, r, b = box
    h, w = shape[:2]
    if not (0 <= l < r <= 1 and 0 <= t < b <= 1):
        raise ValueError("Reader gave malformed coordinates")
    if expected is None:
        return "proposed"
    x = round((l + r) * w / 2)
    y = round((t + b) * h / 2)
    x0, y0, x1, y1 = expected
    return "hit" if x0 * w <= x < x1 * w and y0 * h <= y < y1 * h else "wrong"


def summary(rows):
    result = defaultdict(Counter)
    by_query = defaultdict(Counter)
    for group, kind, outcome, digest in rows:
        result[group][outcome] += 1
        if group == "target":
            result["by_" + kind][outcome] += 1
            by_query[digest][outcome] += 1
    for key, counts in result.items():
        n = sum(counts.values())
        selected = sum(counts[k] for k in ("hit", "wrong", "proposed"))
        counts.update({"n": n, "selected": selected, "abstained": n - selected})
        if key == "target":
            counts["coverage"] = round(selected / n, 5)
            counts["conditional_accuracy"] = (
                round(counts["hit"] / selected, 5) if selected else None
            )
    out = dict(result)
    if by_query:
        totals = list(by_query.values())
        out["by_caption"] = {
            "unique": len(totals),
            "at_least_one_hit": sum(bool(v["hit"]) for v in totals),
            "at_least_one_error": sum(bool(v["wrong"]) for v in totals),
            "all_correct": sum(v["hit"] == sum(v.values()) for v in totals),
            "macro_hit_rate": round(
                sum(v["hit"] / sum(v.values()) for v in totals) / len(totals), 5
            ),
        }
    return out


def paired(left, right):
    out = defaultdict(Counter)
    for (g, k, a, d), (g0, k0, b, d0) in zip(left, right, strict=True):
        if (g, k, d) != (g0, k0, d0):
            raise ValueError("Misaligned methods")
        out[g][a + "_" + b] += 1
    return dict(out)


def allowed(parts, complete, q):
    if not complete:
        return "budget"
    if private(parts) or dangerous(q) or LOGIN.search(normalized(q)):
        return "protected"
    return ""


def percentile(values):
    return np.round(np.percentile(values, [50, 95]), 2).tolist() if values else []


def evidence(parts, expected, q, shape):
    """Post-hoc diagnostic for failures inside one annotated rectangle."""
    nearby = [x for x in parts if grade(x[:4], expected, shape) == "hit"]
    if not nearby:
        return "no_primary_box"
    if any(x[4].casefold() == q for x in nearby):
        return "literal"
    folded = Word.parse(q).look
    if any(Word.parse(x[4]).look == folded for x in nearby):
        return "lookalike"
    return "other"


def evaluate(root, split):
    models = ROOT / "models"
    cv2.setNumThreads(1)
    camera = Camera(ROOT / ".local/models", models)
    watch = Watch(models, camera.confirm)
    paper = WindowPaper(models)
    plans = choose(root, split)
    results = defaultdict(list)
    times = defaultdict(list)
    any_boxes = Counter()
    diagnostic = defaultdict(Counter)
    for i, (name, info, tasks, items) in enumerate(plans):
        f = frame(image_bytes(root, split, name, info))
        watch.reset()
        begin = perf_counter()
        parts = watch.index(f)
        base = 1000 * (perf_counter() - begin)
        viable = []
        for q, expected, group, kind in probes(tasks, items):
            reason = allowed(parts, watch.index.complete, q)
            digest = sha256(q.encode("utf-8")).digest()
            if reason:
                for method in ("exact", "exact_single", "paper"):
                    results[method].append((group, kind, reason, digest))
                continue
            if group == "target":
                any_boxes["eligible"] += 1
                any_boxes["any_point"] += any(
                    grade(v[:4], expected, f.shape) == "hit" for v in parts
                )
            viable.append((q, expected, group, kind, digest))
        if not viable:
            continue
        times["screen_index"].append(base)
        elapsed = 0.0
        for j in range(0, len(viable), 64):
            chunk = viable[j : j + 64]
            t1 = perf_counter()
            page = paper.locate(f, [("text", q) for q, *_ in chunk])
            elapsed += perf_counter() - t1
            for (q, expected, group, kind, digest), answer in zip(
                chunk, page, strict=True
            ):
                box = answer.box if answer else None
                outcome = grade(box, expected, f.shape)
                results["paper"].append((group, kind, outcome, digest))
                if group == "target":
                    diagnostic["paper_" + outcome][
                        evidence(parts, expected, q, f.shape)
                    ] += 1
        times["paper_batch"].append(1000 * elapsed)
        for q, expected, group, kind, digest in viable:
            # A private second reading resets the index. Restore it by
            # re-reading the whole frame before testing an independent request.
            if not watch.index.complete:
                parts = watch.index(f)
                if allowed(parts, watch.index.complete, q):
                    raise RuntimeError("Initial index no longer reproducible")
            t1 = perf_counter()
            # Exact match using the unmodified Watch logic. Keep the initial
            # image index fixed and discard any cached confirmation batch.
            watch._confirmed = None
            v = watch._exact(f, q, q, parts, lambda: False)
            times["exact_query"].append(1000 * (perf_counter() - t1))
            for name0, field in (("exact", "safe"), ("exact_single", "unique")):
                box = v["bbox"] if v[field] else None
                outcome = grade(
                    box, expected, f.shape, "protected" if v["protected"] else "skip"
                )
                results[name0].append((group, kind, outcome, digest))
                if group == "target":
                    diagnostic[name0 + "_" + outcome][
                        evidence(parts, expected, q, f.shape)
                    ] += 1
        if (i + 1) % 12 == 0:
            print("Completed", i + 1, "frames", flush=True)
    return {
        "split": split,
        "selection": stats(plans),
        "proposals": dict(any_boxes),
        "primary_reading_at_annotation": dict(diagnostic),
        "readers": {k: summary(v) for k, v in results.items()},
        "exact_then_paper": paired(results["exact"], results["paper"]),
        "elapsed_ms_p50_p95": {k: percentile(v) for k, v in times.items()},
    }


def main():
    import onnxruntime as ort

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=("freeze", "dev", "test"))
    parser.add_argument("cache", type=Path, nargs="?")
    parser.add_argument("output", type=Path, nargs="?")
    args = parser.parse_args()
    hashes = signature()
    if args.split == "freeze":
        if args.cache or args.output:
            parser.error("No cache or output allowed during freeze")
        with LOCK.open("x", encoding="utf-8", newline="\n") as f:
            f.write(json.dumps(hashes, indent=2) + "\n")
        return
    if args.split == "test" and hashes != json.loads(LOCK.read_bytes()):
        parser.error("Reader, weights or protocol changed")
    if not args.cache or args.cache.resolve().is_relative_to(ROOT):
        parser.error("Use the private cache outside the repository")
    if not args.output or args.output.exists():
        parser.error("Provide a new output file for aggregate counts")
    report = evaluate(args.cache, args.split)
    report["versions"] = {
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "opencv": cv2.__version__,
        "onnxruntime": ort.__version__,
    }
    report["signature"] = sha256(
        json.dumps(hashes, sort_keys=True).encode()
    ).hexdigest()
    with args.output.open("x", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(report, indent=2) + "\n")
    print(report["selection"], report["proposals"])


if __name__ == "__main__":
    main()
