"""Measure visual pointing on unchanged photos and simulated Win32 projections."""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import cv2
import numpy as np

from bench.photo_targets import capture
from scripts.camera_frames import subset
from scripts.open_puzzles import ROOT, digest
from shira.camera import Camera
from shira.ocr import OCR
from shira.panel import UNIT, Panel, photo_box, polygon
from shira.read_target import ReadTarget, normalized

FIXTURES = Path("data/window-transfer")
MODELS = Path("models")
VISION = Path(".local/models")
REGISTRY = FIXTURES / "panels.json"
TARGET = "Atlas 42"
NAMES = (TARGET, "Atlas 43", "Atlas 142", "Atlas 421", "Atlas 24", "Atlas 47")


def archive(split):
    records = json.loads(REGISTRY.read_text("utf8"))["photos"]
    existing = json.loads(Path("reports/panel_training_sources.json").read_text("utf8"))
    additional = json.loads(Path("reports/panel_more_sources.json").read_text("utf8"))
    existing["credits"].update(additional["credits"])

    def author(row):
        return row["url"].split("/")[4].casefold()

    known = set(existing["credits"]) | set(
        json.loads(Path("data/photo_labels.json").read_text("utf8"))
    )
    for filename in Path("data").glob("panel_*.json"):
        known.update(json.loads(filename.read_text("utf8")))
    authors = {author(row) for row in existing["credits"].values()}
    for key, row in records.items():
        if author(row) in authors or key in known or subset(row) != row["split"]:
            raise ValueError("duplicate author, prior study or incorrect split")
        authors.add(author(row))
        if row["split"] != split:
            continue
        img = (ROOT / (key + ".jpg")).read_bytes()
        if digest(img) != row["sha256"]:
            raise ValueError("unexpected image digest")
        photo = cv2.imdecode(np.frombuffer(img, np.uint8), cv2.IMREAD_COLOR)
        scale = np.float32(row["size"]) - 1
        if tuple(photo.shape[1::-1]) != tuple(row["size"]):
            raise ValueError("unexpected image size")
        q = polygon(np.float32(row["corners"]).reshape(4, 2) / scale)
        yield key, photo, q, row["text"]


def steep(photo, q):
    """Image-plane obliquity, not physical camera pitch."""
    v = (np.roll(q, -1, axis=0) - q) * photo.shape[1::-1]
    a = np.linalg.norm(v, axis=1)
    skew = max(
        abs(v[0, 1]) / a[0],
        abs(v[1, 0]) / a[1],
        abs(v[2, 1]) / a[2],
        abs(v[3, 0]) / a[3],
    )
    return bool(
        skew >= math.sin(math.radians(6))
        or any(max(a[k], a[k + 2]) > 1.10 * min(a[k], a[k + 2]) for k in (0, 1))
    )


def tile(page, i):
    # Mirrors tests/watch/transfer_windows.rs. Used only to grade a point.
    if page == 1:
        l, t, w, h = 24 + 330 * (i % 2), 111 + 88 * (i // 2), 312, 72
    elif page == 2:
        l, t, w, h = 24, 104 + 44 * i, 642, 42
    else:
        l, t, w, h = 20 + 220 * (i % 3), 110 + 128 * (i // 3), 210, 117
    return (l, t, l + w, t + h)


def fixtures():
    for page in (1, 2, 3):
        for mode in (0,) if page == 1 else (0, 1, 2):
            suffix = "before" if mode == 0 else f"refusal-{mode}"
            image = cv2.imread(str(FIXTURES / f"page-{page}-{suffix}.png"))
            if image.shape != (430, 690, 3):
                raise ValueError("unexpected fixture geometry")
            boxes = {}
            for i in range(6):
                label = NAMES[(i + 5 + 2 * (page - 1)) % 6]
                boxes[label] = tile(page, i)
            kind = ("positive", "absent", "duplicate")[mode]
            if mode:
                queries = [(TARGET, None)]
            else:
                # Header text and each subtitle are separate targets. Name
                # queries are graded on clickable cells, these on visible lines.
                names = ("Папка проектов", "Сводная таблица", "Черновики")
                notes = ("Документы", "Квартальный отчёт", "Проверка тем писем")
                queries = list(boxes.items()) + [
                    (names[page - 1], [15, 6, 275, 46]),
                    (notes[page - 1], [15, 49, 250, 79]),
                ]
            yield page, kind, image, queries


def overlay(photo, q, screen):
    """Project the known synthetic frame into the photographed display.

    Integrate subpixels and retain a little of the background as reflection.
    The labels and original corners are withheld at automatic inference.
    """
    h, w = photo.shape[:2]
    source = UNIT * np.float32([screen.shape[1] - 1, screen.shape[0] - 1])
    quad = q * np.float32([w - 1, h - 1])
    l, t, dx, dy = cv2.boundingRect(quad)
    m = cv2.getPerspectiveTransform(
        source, (quad - [l, t]).astype(np.float32) * 2 + 0.5
    )
    view = cv2.warpPerspective(
        screen, m, (dx * 2, dy * 2), borderMode=cv2.BORDER_REPLICATE
    )
    view = cv2.resize(view, (dx, dy), interpolation=cv2.INTER_AREA)
    view = cv2.GaussianBlur(view, (3, 3), 0.52)
    mask = np.zeros((dy, dx), np.uint8)
    cv2.fillConvexPoly(mask, np.int32(np.rint(quad - [l, t])), 255)
    bg = photo[t : t + dy, l : l + dx]
    view = cv2.addWeighted(view, 0.85, bg, 0.11, 4.0)
    out = photo.copy()
    cv2.copyTo(view, mask, out[t : t + dy, l : l + dx])
    ok, enc = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, 90])
    if not ok:
        raise ValueError("encode")
    return cv2.imdecode(enc, cv2.IMREAD_COLOR)


def prompts(photo, q, items):
    yield 0, "original", photo, [(s, box) for s, *box in items]
    for page, kind, image, tasks in fixtures():
        yield page, kind, overlay(photo, q, image), tasks


def grade(photo, q, page, box, guess):
    if guess is None:
        return "skip"
    if box is None:
        return "false"
    point = np.array([(guess[0] + guess[2]) / 2, (guess[1] + guess[3]) / 2], np.float32)
    if page:
        inverse = cv2.getPerspectiveTransform(q, UNIT)
        x, y = cv2.perspectiveTransform(point[None, None], inverse)[0, 0] * [689, 429]
    else:
        x, y = point * (np.float32(photo.shape[1::-1]) - 1)
    l, t, r, b = box
    return "hit" if l <= x < r and t <= y < b else "wrong"


def geometry_fixtures(split):
    """Partially visible screens and objects without an upright display."""
    f = FIXTURES / "challenge.json"
    records = json.loads(f.read_text("utf8"))["photos"]
    known = json.loads(REGISTRY.read_text("utf8"))["photos"]
    authors = {r["url"].split("/")[4].casefold() for r in known.values()}
    for filename in ("panel_training_sources", "panel_more_sources"):
        train = json.loads(Path("reports", filename + ".json").read_text("utf8"))[
            "credits"
        ]
        authors.update(r["url"].split("/")[4].casefold() for r in train.values())
    for key, row in records.items():
        who = row["url"].split("/")[4].casefold()
        if who in authors or subset(row) != row["split"]:
            raise ValueError("duplicate author or wrong split")
        authors.add(who)
        if row["split"] != split:
            continue
        img = (ROOT / (key + ".jpg")).read_bytes()
        if digest(img) != row["sha256"]:
            raise ValueError("photo digest mismatch")
        yield row["kind"], cv2.imdecode(np.frombuffer(img, np.uint8), cv2.IMREAD_COLOR)


def simulated_markers(photo, q):
    """Same marker layout as the Windows client, pre-content frame only."""
    from shira.calibration import estimate

    w, h = 690, 430
    m = 6 * (min(w, h) // 30)
    d = -(-m // 4)
    screen = np.full((h, w, 3), 255, np.uint8)
    code = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    for idx, (x, y) in enumerate(
        [(d, d), (w - d - m, d), (w - d - m, h - d - m), (d, h - d - m)]
    ):
        screen[y : y + m, x : x + m] = cv2.aruco.generateImageMarker(code, idx, m)[
            ..., None
        ]
    frame = overlay(photo, q, screen)
    t = time.perf_counter()
    z = estimate(frame, [w, h], m, d)
    return z[0], round((time.perf_counter() - t) * 1e3, 3)


def manifest():
    paths = [
        Path("bench/window_photo.py"),
        Path("bench/photo_targets.py"),
        Path("bench/window_panel_train.py"),
        Path("scripts/camera_frames.py"),
        Path("shira/optim.py"),
        Path("data/window-select/nt/training.json"),
        Path("data/window-select/wine/training.json"),
        Path("reports/panel_training_sources.json"),
        Path("reports/panel_more_sources.json"),
        Path("data/panel_tune.json"),
        Path("data/panel_more.json"),
        *(
            Path("shira") / (k + ".py")
            for k in (
                "window_caption",
                "window_panel",
                "panel",
                "quick_ocr",
                "printnet",
                "ocr",
                "read_target",
                "camera",
                "watch",
                "calibration",
            )
        ),
        *(
            MODELS / k
            for k in (
                "window_panel.npz",
                "panel.onnx",
                "window_read.onnx",
                "read_target.npz",
            )
        ),
        *(VISION / k for k in ("rec.onnx", "det.onnx", "dict.txt")),
        *sorted(FIXTURES.glob("*.png")),
        REGISTRY,
        FIXTURES / "challenge.json",
    ]
    return {p.as_posix(): digest(p.read_bytes()) for p in paths}


LOCK = Path("reports/window-photo-freeze.json")


def locked():
    row = manifest()
    if json.loads(LOCK.read_text("utf8")) != row:
        raise ValueError("evaluation inputs changed")
    return digest(LOCK.read_bytes())


def stats(values):
    if not values:
        return {}
    q = np.quantile(values, [0.5, 0.95])
    return {
        "n": len(values),
        "p50": round(float(q[0]), 3),
        "p95": round(float(q[1]), 3),
    }


def result(grades):
    return {k: grades.count(k) for k in ("hit", "wrong", "skip", "false")}


def evaluate(split):
    import platform
    from collections import defaultdict

    import onnxruntime

    from shira.calibration import shifted
    from shira.panel import SIZE
    from shira.window_caption import WindowCaption, full_match, supported
    from shira.window_panel import WindowPanel

    cv2.setNumThreads(1)
    panel = Panel(MODELS / "panel.onnx")
    camera = Camera(VISION, MODELS)
    camera.reader = OCR(VISION, threads=1)
    ranker = ReadTarget(MODELS / "read_target.npz")
    net = WindowPanel(panel=panel)
    quick = WindowCaption()
    outcomes = defaultdict(list)
    times = defaultdict(list)
    geometry = defaultdict(list)
    negative = defaultdict(list)
    points = defaultdict(list)
    route = defaultdict(list)
    readings = defaultdict(list)
    angles = 0
    n = 0

    def elapsed(start):
        return round((time.perf_counter() - start) * 1e3, 3)

    def pin(scope, mode, kind, results, angled):
        key = scope + "/" + mode
        outcomes[key].extend(results)
        if angled:
            outcomes["angled/" + key].extend(results)
        if kind in ("original", "positive"):
            points[key].append(sum(k == "hit" for k in results) / len(results))

    def frame_test(photo, q, marker, angled, fresh, page, kind, frame, tasks):
        orig = kind == "original"
        domain = "real" if orig else "projected"
        queries = [s for s, _ in tasks]
        first = queries.index(TARGET) if page else 0
        start = time.perf_counter()
        base = panel.find(frame)
        base_ms = elapsed(start)
        start = time.perf_counter()
        joint = net.find(frame)
        joint_ms = elapsed(start)
        for mode, quad, total in (
            ("base", base, base_ms),
            ("joint", joint, joint_ms),
        ):
            times["panel/" + domain + "/" + mode].append(total)
            error = (
                float(np.linalg.norm((quad - q) * SIZE, axis=1).max())
                if quad is not None
                else None
            )
            geometry[domain + "/" + mode].append(error)
        if not tasks:
            return
        if page and marker is not None:
            readings["marker_motion"].append(int(shifted(frame, marker)))

        def record(mode, answers):
            values = [
                grade(photo, q, page, box, guess)
                for (_, box), guess in zip(tasks, answers, strict=True)
            ]
            if kind == "positive":
                pin("cells", mode, kind, values[:6], angled)
                pin("russian", mode, kind, values[6:], angled)
                fresh[mode].append(values[first])
            else:
                pin(kind, mode, kind, values, angled)

        def full(quad, mode):
            if quad is None:
                record(mode, [None] * len(tasks))
                return [], None, None
            tick = time.perf_counter()
            parts, inv = capture(frame, quad, camera)
            duration = elapsed(tick)
            times["ocr/" + domain + "/" + mode].append(duration)
            geo_ms = base_ms if mode == "base" else joint_ms if mode == "joint" else 0.0
            times["vision/" + kind + "/" + mode].append(duration + geo_ms)
            readings[domain + "/" + mode].append(len(parts))
            hits = []
            for s in queries:
                matches = [
                    p
                    for v, p in ranker.rank(normalized(s), parts)
                    if v >= ranker.threshold
                ]
                # Inspect is a multi-mark readout. Only score a single
                # unambiguous point. Two matches should yield no point.
                hits.append(
                    photo_box(inv, matches[0][:4]) if len(matches) == 1 else None
                )
            record(mode, hits)
            return parts, inv, duration

        full(base, "base")
        parts, inv, full_ms = full(joint, "joint")
        if orig:
            full(q, "manual")
        if joint is None:
            for mode in ("compact", "repeat"):
                record(mode, [None] * len(tasks))
            return
        tick = time.perf_counter()
        view = quick.observe(frame, joint, lambda: False)
        raw = quick.search(view, [queries[first]], camera.confirm, lambda: False)[0]
        compact_ms = elapsed(tick) + joint_ms
        times["vision/" + kind + "/compact"].append(compact_ms)
        fallback = (not supported(queries[first])) or (
            not raw.item and not raw.ambiguous
        )
        times["vision/" + kind + "/repeat"].append(
            joint_ms + full_ms
            if not supported(queries[first])
            else compact_ms + (full_ms if fallback else 0.0)
        )
        readings["fallback/" + kind].append(int(fallback))
        # Reuse the frame's proposals but perform confirmation as in
        # Camera.inspect, with one independent crop at a time.
        accepted = [
            raw
            if j == first
            else quick.search(view, [s], camera.confirm, lambda: False)[0]
            for j, s in enumerate(queries)
        ]

        def pick(row):
            return photo_box(inv, row.item[:4]) if row.item else None

        record("compact", [pick(row) for row in accepted])
        record(
            "repeat",
            [
                pick(row if row.item or row.ambiguous else full_match(s, parts))
                for row, s in zip(accepted, queries, strict=True)
            ],
        )

    for ix, (_, photo, q, items) in enumerate(archive(split)):
        n += 1
        angled = steep(photo, q)
        angles += int(angled)
        fresh = defaultdict(list)
        marker, dt = simulated_markers(photo, q)
        times["marker"].append(dt)
        geometry["markers"].append(
            float(np.linalg.norm((marker - q) * SIZE, axis=1).max())
            if marker is not None
            else None
        )
        for page, kind, frame, tasks in prompts(photo, q, items):
            frame_test(photo, q, marker, angled, fresh, page, kind, frame, tasks)
        for mode, x in fresh.items():
            route[mode].append(len(x) == 3 and all(v == "hit" for v in x))
        print("processed", split, ix + 1, flush=True)
    for kind, frame in geometry_fixtures(split):
        for mode, p in [("base", panel), ("joint", net)]:
            negative[kind + "/" + mode].append(p.find(frame) is not None)

    def geo_summary(x):
        accepted = [k for k in x if k is not None]
        return {
            "total": len(x),
            "auto": len(accepted),
            "max_error_lt8": sum(v < 8 for v in accepted),
            "max_error_lt16": sum(v < 16 for v in accepted),
            "max_error_ge24": sum(v >= 24 for v in accepted),
            "error_on_accepted": stats(accepted),
        }

    return {
        "split": split,
        "photographs": n,
        "angled": angles,
        "protocol": "Static Open Images. Real captions scored in original source pixels. Projected cells and headers are simulated. No live device, input or click. First two modes require a unique ranked PP-OCR match. Compact uses two CTC scales and PP-OCR confirmation. Repeat adds a strict fallback, refusing detected duplicates.",
        "times": "One CPU thread, initialized models. Compact times include panel, two-scale index and verification of one target. Repeat adds measured full reading on a miss. No queue, frame encoding, capture, role prediction or rendering.",
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "cv2": cv2.__version__,
            "onnxruntime": onnxruntime.__version__,
        },
        "geometry": {k: geo_summary(v) for k, v in geometry.items()},
        "extra": {
            "description": "absent means no upright display, partial means clipped, multiple has no unique screen",
            **{k: {"n": len(v), "auto": sum(v)} for k, v in negative.items()},
        },
        "outcomes": {k: result(v) for k, v in outcomes.items()},
        "mean_fraction_found_per_photo_or_frame": {
            k: round(float(np.mean(v)), 4) for k, v in points.items()
        },
        "all_three_atlas42": {
            k: {"n": len(v), "hit": sum(v)} for k, v in route.items()
        },
        "ms": {k: stats(v) for k, v in times.items()},
        "other": {k: {"n": len(v), "sum": sum(v)} for k, v in readings.items()},
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("split", choices=("development", "freeze", "audit"))
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    if a.split == "freeze":
        with LOCK.open("x", encoding="utf8") as f:
            json.dump(manifest(), f, indent=2)
        print(locked())
        return
    stamp = locked() if a.split == "audit" or LOCK.exists() else None
    report = evaluate(a.split)
    if stamp:
        if locked() != stamp:
            raise ValueError("changed during evaluation")
        report["freeze_sha256"] = stamp
    out = a.out or Path("reports", f"window-photo-{a.split}.json")
    with out.open("x", encoding="utf8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
        f.write("\n")


if __name__ == "__main__":
    main()
