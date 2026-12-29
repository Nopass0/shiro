"""Photo-space pointing with exact positions scored after each prediction.

Only aggregate statistics are retained. Reference corners are used solely by
the offline projection and grade functions. The baseline functions reproduce the inspection and repeat policies.
"""

from __future__ import annotations

import argparse
import json
import platform
import re
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from bench.photo_targets import capture
from bench.window_lens_cache import STORE, archive
from bench.window_photo import MODELS, VISION, overlay, stats, steep
from scripts.open_puzzles import digest
from shira.camera import Camera
from shira.ocr import OCR
from shira.panel import UNIT, photo_box
from shira.read_target import ReadTarget, normalized
from shira.window_caption import WindowCaption, full_match, supported
from shira.window_lens import WindowLens
from shira.window_panel import WindowPanel

FORMS = STORE.parent / "nt"
LOCK = Path("reports/window-lens-freeze.json")

# Independent stress queries. On incompletely annotated photographs, a
# proposal may also be a real but unlabelled word. Report separately.
STRESS = (
    "Землекоп",
    "Геометрия",
    "Крепление",
    "Озеро",
    "Amaryllis",
    "Umbrella",
    "Chestnut",
    "Afternoon",
)


def manifest():
    paths = [
        STORE,
        FORMS / "forms.json",
        *sorted(FORMS.glob("*.png")),
        Path("scripts/open_puzzles.py"),
        Path("scripts/camera_frames.py"),
        Path("scripts/get_data.py"),
        Path("scripts/get_vision.py"),
        *(
            Path("bench") / s
            for s in (
                "panel.py",
                "window_lens.c",
                "window_win32.c",
                "window_lens_forms.py",
                "window_lens_eval.py",
                "window_lens_cache.py",
                "window_photo_cache.py",
                "window_photo.py",
                "photo_targets.py",
                "window_lens_train.py",
                "window_caption_train.py",
                "window_panel_train.py",
                "window_ribbon_train.py",
                "window_ink_train.py",
            )
        ),
        *(
            Path("shira") / (s + ".py")
            for s in (
                "panel",
                "window_panel",
                "window_caption",
                "camera",
                "ocr",
                "read_target",
                "printnet",
                "quick_ocr",
                "window_units",
                "window_lens",
                "window_ribbon",
                "window_ink",
                "window_stripe",
                "watch",
                "window_paper",
                "optim",
            )
        ),
        *(
            MODELS / s
            for s in (
                "read_target.npz",
                "window_panel.npz",
                "panel.onnx",
                "window_read.onnx",
                "window_caption.onnx",
                "window_ribbon.onnx",
                "window_lens.onnx",
                "window_ink.onnx",
            )
        ),
        *(VISION / s for s in ("det.onnx", "rec.onnx", "dict.txt")),
        *(
            Path("reports") / s
            for s in (
                "window-lens-training.json",
                "window-ribbon-training.json",
                "window-ink-training.json",
                "panel_more_sources.json",
                "panel_training_sources.json",
            )
        ),
    ]

    def fingerprint(path):
        blob = path.read_bytes()
        if path.suffix in {".py", ".c", ".json"}:
            blob = blob.replace(b"\r\n", b"\n")
        return digest(blob)

    return {p.as_posix(): fingerprint(p) for p in paths}


def locked():
    raw = LOCK.read_bytes().replace(b"\r\n", b"\n")
    expected = json.loads(raw)
    if expected != manifest():
        raise ValueError("An evaluation input changed after the lock")
    return digest(raw)


@dataclass(frozen=True, slots=True)
class Query:
    text: str
    kind: str
    box: tuple | None


def forms(split):
    data = json.loads((FORMS / "forms.json").read_text("utf8"))
    if data["platform"] != "Windows":
        raise ValueError("Not the native Windows fixture")
    for name, sha in data["source"].items():
        if (
            name not in {"bench/window_lens.c", "bench/window_win32.c"}
            or digest(Path(name).read_bytes().replace(b"\r\n", b"\n")) != sha
        ):
            raise ValueError("Window generator changed")
    for i in range(4):
        name = f"{split}-{i}.png"
        detail = data["frames"][name]
        blob = (FORMS / name).read_bytes()
        if digest(blob) != detail["sha256"]:
            raise ValueError("Native form changed")
        image = cv2.imdecode(np.frombuffer(blob, np.uint8), cv2.IMREAD_COLOR)
        h, w = image.shape[:2]
        labels = Counter(item["label"] for item in detail["controls"])
        duplicate = [key for key, count in labels.items() if count > 1]
        if len(duplicate) != 1 or len(labels) != 11:
            raise ValueError("Expected ten unique controls and one pair")
        tasks = []
        for t in detail["controls"]:
            if labels[t["label"]] > 1:
                continue
            x, y, r, b = t["box"]
            if not 0 <= x < r <= w or not 0 <= y < b <= h:
                raise ValueError("Invalid control")
            tasks.append(Query(t["label"], t["kind"], tuple(t["box"])))
        tasks.append(Query(duplicate[0], "duplicate", None))
        for role in ("identifier", "amount"):
            text = next(t.text for t in tasks if t.kind == role)
            # Generated identifiers and amounts never contain digit zero.
            # Swap just one digit, retaining the other two rows as decoys.
            missing = re.sub(r"[1-9](?!.*\d)", "0", text)
            if missing in labels or missing == text:
                raise ValueError("Negative example overlaps a real caption")
            tasks.append(Query(missing, "digit", None))
            tasks.append(Query(text + "1", "suffix", None))
        yield image, tasks


def original(items):
    tasks = []
    for name, x, y, r, b in items:
        tasks.append(Query(name, "source", (x, y, r, b)))
    # Use an uncommon suffix rather than replacing a word that might really be
    # present elsewhere in the unlabelled photograph. It remains a stress test,
    # not a proof of absence of every possible string in the image.
    if tasks:
        tasks.append(Query(tasks[0].text + " 90357", "suffix", None))
    return tasks


def grade(tasks, boxes, shape, back=None):
    points = []
    for task, box in zip(tasks, boxes, strict=True):
        if task.box is None:
            points.append("false" if box is not None else "reject")
            continue
        if box is None:
            points.append("skip")
            continue
        if len(box) != 4 or not all(np.isfinite(a) and 0 <= a <= 1 for a in box):
            raise ValueError("Not an image-normalized prediction")
        cx, cy = (box[0] + box[2]) * 0.5, (box[1] + box[3]) * 0.5
        pt = np.float32([cx, cy])
        if back is not None:
            pt = cv2.perspectiveTransform(pt[None, None], back)[0, 0]
        x, y = pt * (np.float32(shape[1::-1]) - 1)
        l, t, r, b = task.box
        points.append("hit" if l <= x < r and t <= y < b else "wrong")
    return points


def rejected():
    return False


def elapsed(t):
    return (time.perf_counter_ns() - t) / 1e6


class Baseline:
    def __init__(self):
        self.camera = Camera(VISION, MODELS)
        self.camera.reader = OCR(VISION, threads=1)
        self.panel = WindowPanel()
        self.ranker = ReadTarget(MODELS / "read_target.npz")
        self.quick = WindowCaption()

    def approximate(self, parts, text, inv):
        matches = [
            p
            for s, p in self.ranker.rank(normalized(text), parts)
            if s >= self.ranker.threshold
        ]
        if len(matches) != 1:
            return None
        return (
            photo_box(inv, matches[0][:4]) if inv is not None else list(matches[0][:4])
        )

    def predict(self, frame, labels):
        start = time.perf_counter_ns()
        q = self.panel.find(frame)
        geo_time = elapsed(start)
        if q is None:
            for key in ("inspect", "repeat"):
                yield key, [None] * len(labels), geo_time
            return
        start = time.perf_counter_ns()
        parts, inv = capture(frame, q, self.camera)
        full_time = elapsed(start)
        start = time.perf_counter_ns()
        first = self.approximate(parts, labels[0], inv)
        hit_time = elapsed(start)
        yield (
            "inspect",
            [first] + [self.approximate(parts, s, inv) for s in labels[1:]],
            geo_time + full_time + hit_time,
        )
        start = time.perf_counter_ns()
        view = self.quick.observe(frame, q, rejected)
        quick_time = elapsed(start)
        out = []
        for i, text in enumerate(labels):
            start = time.perf_counter_ns()
            extra = 0.0
            if supported(text):
                candidate = self.quick.search(
                    view, [text], self.camera.confirm, rejected
                )[0]
                extra = quick_time
            else:
                candidate = None
            if candidate is None or (
                candidate.item is None and not candidate.ambiguous
            ):
                extra += full_time
                candidate = full_match(text, parts)
                transform = inv
            else:
                transform = view[2]
            out.append(
                photo_box(transform, candidate.item[:4]) if candidate.item else None
            )
            if not i:
                repeat_time = geo_time + extra + elapsed(start)
        yield "repeat", out, repeat_time

    def direct(self, frame, labels):
        tick = time.perf_counter_ns()
        enlarged = cv2.resize(
            frame, None, fx=1.6, fy=1.6, interpolation=cv2.INTER_CUBIC
        )
        img = cv2.addWeighted(
            enlarged, 1.65, cv2.GaussianBlur(enlarged, (5, 5), 1.05), -0.65, 0
        )
        parts = self.camera.read(img, rejected)
        first = self.approximate(parts, labels[0], None)
        duration = elapsed(tick)
        return [first] + [
            self.approximate(parts, s, None) for s in labels[1:]
        ], duration


def group(records):
    keys = ("hit", "wrong", "skip", "false", "reject")
    return {k: {z: counts[z] for z in keys} for k, counts in sorted(records.items())}


def datasets(split):
    screens = list(forms(split))
    # Balance all four disjoint Windows fixtures without inventing additional
    # independent authors. Each photo is used once in each applicable domain.
    cursor = 0
    for key, img, q, kind, labels in archive(split):
        if labels:
            yield ("original", kind, img, original(labels), img.shape, None)
        if q is None:
            continue
        screen, tasks = screens[cursor % 4]
        cursor += 1
        back = cv2.getPerspectiveTransform(q, UNIT)
        yield (
            "projection",
            "steep" if steep(img, q) else "mild",
            overlay(img, q, screen),
            tasks,
            screen.shape,
            back,
        )


def counters():
    return {
        "counts": defaultdict(Counter),
        "times": defaultdict(list),
        "per_frame": defaultdict(list),
    }


def update(table, domain, group, engine, tasks, answers, duration):
    name = domain + "/" + engine
    for task, value in zip(tasks, answers, strict=True):
        if task.kind == "stress":
            table["counts"][name + "/stress"][value] += 1
            continue
        keys = ["all", group, task.kind]
        if task.box is not None:
            keys.append("numeric" if re.search(r"\d", task.text) else "letters")
        for key in keys:
            table["counts"][name + "/" + key][value] += 1
    table["times"][name].append(duration)
    table["per_frame"][name].append(
        answers.count("hit") / sum(t.box is not None for t in tasks)
    )


def aggregate(table):
    return {
        "metrics": group(table["counts"]),
        "latency_ms": {k: stats(v) for k, v in sorted(table["times"].items())},
        "photo_recall": {
            k: round(float(np.mean(v)), 5)
            for k, v in sorted(table["per_frame"].items())
        },
    }


def paired(scores):
    """Resample photographs, not queries. Differences are descriptive only."""
    gaps = {}
    for domain in ("original", "projection"):
        ref = scores.get(domain + "/lens")
        if not ref:
            continue
        rng = np.random.default_rng(73421)
        draws = rng.integers(0, len(ref), (8000, len(ref)))
        for key, values in sorted(scores.items()):
            if not key.startswith(domain + "/") or key == domain + "/lens":
                continue
            delta = np.array(ref) - np.array(values)
            lo, hi = np.quantile(delta[draws].mean(1), [0.025, 0.975])
            gaps[key] = {
                "n": len(ref),
                "mean": round(float(delta.mean()), 5),
                "low": round(float(lo), 5),
                "high": round(float(hi), 5),
                "better": int(sum(delta > 0)),
                "worse": int(sum(delta < 0)),
            }
    return gaps


def lens_prediction(lens, frame, labels):
    tick = time.perf_counter_ns()
    view = lens.observe(frame)
    first = view.search(labels[0])
    ms = elapsed(tick)
    results = [first] + [view.search(s) for s in labels[1:]]
    return [v.box if v else None for v in results], ms, view.complete


def evaluate(split, engines):
    lens = WindowLens() if engines != "baseline" else None
    estimator = Baseline() if engines != "candidate" else None
    table = counters()
    incomplete = Counter()
    for i, (domain, kind, frame, tasks, shape, back) in enumerate(datasets(split)):
        if {t.text.casefold() for t in tasks} & {t.casefold() for t in STRESS}:
            raise ValueError("Stress word overlaps a labelled target")
        tasks = [*tasks, *(Query(s, "stress", None) for s in STRESS)]
        labels = [task.text for task in tasks]
        if lens is not None:
            boxes, ms, complete = lens_prediction(lens, frame, labels)
            incomplete[domain] += int(not complete)
            values = grade(tasks, boxes, shape, back)
            update(table, domain, kind, "lens", tasks, values, ms)
        if estimator is not None:
            for name, boxes, ms in estimator.predict(frame, labels):
                values = grade(tasks, boxes, shape, back)
                update(table, domain, kind, name, tasks, values, ms)
            if domain == "original":
                boxes, ms = estimator.direct(frame, labels)
                update(
                    table, domain, kind, "direct", tasks, grade(tasks, boxes, shape), ms
                )
        if i % 10 == 0:
            print(i, domain, kind, flush=True)
    data = aggregate(table)
    data["lens_minus_reference_photo_recall"] = paired(table["per_frame"])
    data["lens_incomplete"] = dict(incomplete)
    return data


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["dev", "test"])
    ap.add_argument("--output", type=Path)
    ap.add_argument(
        "--engines", choices=["baseline", "candidate", "all"], default="all"
    )
    ap.add_argument("--freeze", action="store_true")
    args = ap.parse_args()
    if args.freeze:
        if args.output or args.split or args.engines != "all":
            ap.error("Use --freeze alone")
        row = manifest()
        with LOCK.open("x", encoding="utf8", newline="\n") as f:
            f.write(json.dumps(row, sort_keys=True, indent=2) + "\n")
        print("Frozen", len(row), "inputs", locked())
        return
    if not args.output or not args.split:
        ap.error("--split and --output are required")
    if args.output.exists():
        raise FileExistsError("Refusing to overwrite an earlier result")
    if args.split == "test" and args.engines != "all":
        raise ValueError("Final evaluation requires all declared baselines")
    fingerprint = locked() if args.split == "test" or LOCK.is_file() else None
    import onnxruntime as ort

    cv2.setNumThreads(1)
    data = {
        "split": args.split,
        "engines": args.engines,
        "freeze": fingerprint,
        "platform": platform.system(),
        "arch": platform.machine(),
        "versions": {
            "numpy": np.__version__,
            "opencv": cv2.__version__,
            "onnxruntime": ort.__version__,
        },
        "results": evaluate(args.split, args.engines),
    }
    if fingerprint and locked() != fingerprint:
        raise ValueError("Evaluation input changed during the run")
    with args.output.open("x", encoding="utf8", newline="\n") as f:
        f.write(json.dumps(data, indent=2) + "\n")


if __name__ == "__main__":
    main()
