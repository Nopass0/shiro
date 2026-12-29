"""Compare two frozen camera caption detectors on a second photographer holdout.

No camera or UI access. The public JPEGs are offline, and the same four
development boards are used in both splits to isolate geometry variation.
Only aggregate counts, bootstraps and timing are written.
"""

from __future__ import annotations

import argparse
import json
import platform
import time
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

from bench import window_lens_eval as first
from bench import window_swift_cache as corpus
from bench.window_lens_cache import archive as development
from bench.window_photo import overlay, stats, steep
from scripts.open_puzzles import digest
from shira.panel import UNIT
from shira.window_lens import WindowLens
from shira.window_swift import SwiftLens

LOCK = Path("reports/window-swift-freeze.json")
MODEL = Path("models/window_swift.onnx")
DOMAINS = ("original", "projection")
# dx, dy, degrees, zoom, centre of the reflection in image coordinates.
TRAJECTORY = (
    (2.20, -1.40, 0.53, 0.996, 0.42, 0.38),
    (-1.75, 2.05, -0.44, 1.005, 0.58, 0.62),
)
CHANGES = ("jitter", "glare", "both")


def manifest():
    training = Path("reports/window-swift-training.json")
    paths = [
        MODEL,
        corpus.STORE,
        Path("bench/window_swift_cache.py"),
        Path("bench/window_swift_eval.py"),
        Path("bench/window_swift_train.py"),
        Path("shira/window_swift.py"),
        training,
        *(Path(f) for f, _, _ in corpus.PRIOR),
        *Path("data").glob("panel_*.json"),
        Path("data/photo_labels.json"),
    ]
    result = {first.LOCK.as_posix(): first.locked()}
    for file in paths:
        data = file.read_bytes()
        if file.suffix in (".py", ".json"):
            data = data.replace(b"\r\n", b"\n")
        result[file.as_posix()] = digest(data)
    if result[MODEL.as_posix()] != json.loads(training.read_text("utf8"))["sha256"]:
        raise ValueError("Unexpected trained ONNX detector")
    return result


def locked():
    raw = LOCK.read_bytes().replace(b"\r\n", b"\n")
    if json.loads(raw) != manifest():
        raise ValueError("Evaluation input changed after freezing")
    return digest(raw)


def perturb(frame, mode, step):
    """Alter raw pixels without using any labels or predicted locations.

    Return the new frame and its normalized transform back to the source.
    The change in intensity is a spatial white reflection after any motion.
    """
    if mode not in CHANGES:
        raise ValueError("Unknown perturbation")
    dx, dy, roll, scale, x, y = TRAJECTORY[step]
    height, width = frame.shape[:2]
    inv = np.eye(3)
    out = frame
    if mode != "glare":
        mid = ((width - 1) / 2, (height - 1) / 2)
        motion = cv2.getRotationMatrix2D(mid, roll, scale)
        motion[:, 2] += (dx, dy)
        out = cv2.warpAffine(
            frame, motion, (width, height), borderMode=cv2.BORDER_REPLICATE
        )
        # A short symmetric horizontal exposure without a systematic offset.
        out = cv2.filter2D(out, -1, np.float32([[0.16, 0.68, 0.16]]))
        pixels = np.diag((width - 1.0, height - 1.0, 1.0))
        back = np.vstack((cv2.invertAffineTransform(motion), (0.0, 0.0, 1.0)))
        inv = np.linalg.inv(pixels) @ back @ pixels
    if mode != "jitter":
        px = (np.linspace(0.0, 1.0, width, dtype=np.float32) - x) / 0.185
        py = (np.linspace(0.0, 1.0, height, dtype=np.float32) - y) / 0.160
        light = 0.64 * np.exp(-0.5 * (px**2 + py[:, None] ** 2))
        out = np.rint(
            out + light[:, :, None] * (255.0 - out.astype(np.float32))
        ).astype(np.uint8)
    return out, inv


def selected(split):
    """Select short sequences by image ID only, independently in each domain."""
    if split == "test":
        rows = list(corpus.registry())
        limit = 24
    elif split == "dev":
        from bench.window_lens_cache import registry

        rows = [(k, v) for k, v in registry() if v["split"] == "dev"]
        limit = 4
    else:
        raise ValueError("Unexpected split")
    samples = set()
    for domain, field in zip(DOMAINS, ("text", "corners"), strict=True):
        keys = sorted(
            (key for key, row in rows if row.get(field)),
            key=lambda key: digest(("jitter.2/" + domain + "/" + key).encode()),
        )
        if len(keys) < limit:
            raise ValueError("Not enough labelled images")
        samples.update((domain, k) for k in keys[:limit])
    return samples


def dataset(split):
    screens = list(first.forms("dev"))
    seq = selected(split)
    cursor = 0
    if split == "dev":
        stream = ((k, im, q, labels) for k, im, q, _, labels in development("dev"))
    else:
        stream = corpus.archive()
    for key, image, q, labels in stream:
        if labels:
            yield (
                "original",
                "quad" if q is not None else "unrectified",
                image,
                first.original(labels),
                image.shape,
                np.eye(3),
                ("original", key) in seq,
            )
        if q is not None:
            screen, queries = screens[cursor % 4]
            cursor += 1
            back = cv2.getPerspectiveTransform(q, UNIT)
            yield (
                "projection",
                "steep" if steep(image, q) else "mild",
                overlay(image, q, screen),
                queries,
                screen.shape,
                back,
                ("projection", key) in seq,
            )


def point(box, shape, inv):
    p = np.float32([box]).reshape(2, 2).mean(0)
    raw = cv2.perspectiveTransform(p[None, None], inv)[0, 0]
    return raw * (np.float32(shape[1::-1]) - 1)


def stability(tasks, series, shape, counts, distance):
    """Stats for clean and two successive modified views per caption.

    A location jump is measured only for correctly retained pairs. Report
    support and dropout for every caption so skipped frames stay visible.
    """
    for i, task in enumerate(tasks):
        if task.box is None:
            continue
        states = [codes[i] for codes, _, _ in series]
        has_hit = [c == "hit" for c in states]
        counts["targets"] += 1
        counts["wrong_once"] += int("wrong" in states)
        counts["stable"] += int(all(has_hit))
        counts["never"] += int(not any(has_hit))
        counts["mixed"] += int(any(has_hit) and not all(has_hit))
        if not has_hit[0]:
            continue
        counts["base_hit"] += 1
        _, boxes0, inv0 = series[0]
        p = point(boxes0[i], shape, inv0)
        for codes, boxes, inv in series[1:]:
            if codes[i] == "hit":
                drift = np.linalg.norm(point(boxes[i], shape, inv) - p)
                distance.append(float(drift))
            else:
                counts["dropped_pairs"] += 1


def predict(engine, image, labels):
    wall = time.perf_counter_ns()
    cpu = time.process_time_ns()
    view = engine.observe(image)
    top = view.search(labels[0])
    cpu = (time.process_time_ns() - cpu) / 1e6
    wall = (time.perf_counter_ns() - wall) / 1e6
    answers = [top, *(view.search(s) for s in labels[1:])]
    plain = None
    if isinstance(engine, SwiftLens):
        bare = [view.base.search(s) for s in labels]
        plain = [a.box if a else None for a in bare]
    return [a.box if a else None for a in answers], wall, cpu, view.complete, plain


def paired(scores):
    rng = np.random.default_rng(68022)
    output = {}
    for domain in DOMAINS:
        before = np.asarray(scores[domain + "/ribbon"])
        after = np.asarray(scores[domain + "/swift"])
        delta = after - before
        draws = rng.integers(0, len(before), (8000, len(before)))
        lo, hi = np.quantile(delta[draws].mean(1), (0.025, 0.975))
        output[domain] = {
            "n": len(delta),
            "mean": round(float(delta.mean()), 5),
            "low": round(float(lo), 5),
            "high": round(float(hi), 5),
            "better": int((delta > 0).sum()),
            "worse": int((delta < 0).sum()),
        }
    return output


def engines():
    ribbon = WindowLens()
    swift = SwiftLens()
    # Warm up both on an already-known fictional board, never a test frame.
    board, tasks = next(first.forms("dev"))
    for engine in (ribbon, swift):
        engine.locate(board, tasks[0].text)
    return (("ribbon", ribbon), ("swift", swift))


def evaluate(split):
    methods = engines()
    table = first.counters()
    cpu = defaultdict(list)
    incomplete = Counter()
    detector_only = defaultdict(Counter)
    tracks = defaultdict(Counter)
    motion = defaultdict(list)
    changed = defaultdict(Counter)
    natural = {s.casefold() for s in first.STRESS}
    for index, (domain, group, image, tasks, shape, back, sequence) in enumerate(
        dataset(split)
    ):
        if natural & {t.text.casefold() for t in tasks}:
            raise ValueError("Stress word overlaps a labelled target")
        queries = [*tasks, *(first.Query(s, "stress", None) for s in first.STRESS)]
        labels = [t.text for t in queries]
        order = methods if index % 2 == 0 else methods[::-1]
        base = {}
        for name, engine in order:
            key = domain + "/" + name
            boxes, ms, used, complete, bare = predict(engine, image, labels)
            codes = first.grade(queries, boxes, shape, back)
            first.update(table, domain, group, name, queries, codes, ms)
            incomplete[key] += int(not complete)
            cpu[key].append(used)
            base[name] = (codes, boxes, np.eye(3))
            if bare is not None:
                raw = first.grade(queries, bare, shape, back)
                detector_only[domain].update(raw[: len(tasks)])
                detector_only[domain + "/stress"].update(raw[len(tasks) :])
        if sequence:
            for mode in CHANGES:
                stacks = {name: [base[name]] for name, _ in methods}
                for step in range(len(TRAJECTORY)):
                    changed_image, inv = perturb(image, mode, step)
                    for name, engine in order:
                        key = domain + "/" + name + "/" + mode
                        boxes, _, _, complete, _ = predict(
                            engine, changed_image, labels
                        )
                        codes = first.grade(queries, boxes, shape, back @ inv)
                        incomplete[key] += int(not complete)
                        changed[key].update(codes[: len(tasks)])
                        changed[key + "/stress"].update(codes[len(tasks) :])
                        stacks[name].append((codes, boxes, inv))
                for name, series in stacks.items():
                    key = domain + "/" + name + "/" + mode
                    tracks[key]["scenes"] += 1
                    stability(tasks, series, image.shape, tracks[key], motion[key])
        if index % 10 == 0:
            print(index, domain, group, flush=True)
    result = first.aggregate(table)
    result["cpu_ms"] = {k: stats(v) for k, v in sorted(cpu.items())}
    result["paired_swift_minus_ribbon"] = paired(table["per_frame"])
    result["incomplete"] = dict(sorted(incomplete.items()))
    result["changes"] = first.group(changed)
    result["swift_without_patch_retry"] = first.group(detector_only)
    result["sequences"] = {
        k: {**v, "drift_px": stats(motion[k])} for k, v in sorted(tracks.items())
    }
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=("dev", "test"))
    ap.add_argument("--output", type=Path)
    ap.add_argument("--freeze", action="store_true")
    args = ap.parse_args()
    if args.freeze:
        if args.output or args.split:
            ap.error("Use --freeze alone")
        row = manifest()
        with LOCK.open("x", encoding="utf8", newline="\n") as f:
            f.write(json.dumps(row, indent=2, sort_keys=True) + "\n")
        print("Frozen", len(row), "inputs", locked())
        return
    if not args.split or not args.output:
        ap.error("--split and --output are required")
    if args.output.exists():
        raise FileExistsError("Refusing to replace a previous result")
    fingerprint = locked() if args.split == "test" or LOCK.exists() else None
    import onnxruntime as ort

    cv2.setNumThreads(1)
    record = {
        "split": args.split,
        "freeze": fingerprint,
        "model_sha256": digest(MODEL.read_bytes()),
        "platform": platform.system(),
        "arch": platform.machine(),
        "versions": {
            "numpy": np.__version__,
            "opencv": cv2.__version__,
            "onnxruntime": ort.__version__,
        },
        "results": evaluate(args.split),
    }
    if fingerprint and fingerprint != locked():
        raise ValueError("An evaluation input changed during the run")
    with args.output.open("x", encoding="utf8", newline="\n") as f:
        f.write(json.dumps(record, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
