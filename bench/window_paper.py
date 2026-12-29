"""Fictional Win32 documents, pixel-only points, verified local control events.

Run with no user files open in the test process. Only the client of its own
freshly created window is printed. No global mouse, keyboard or desktop API.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import subprocess
import tempfile
import time
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

from bench.window_dialog import MODELS, ROOT, pages, run, stats
from bench.window_select import file_hash
from scripts.angled_ocr import capture
from shira.panel import UNIT
from shira.window_address import KINDS, AddressHit, WindowAddress
from shira.window_locale import WindowLocale
from shira.window_paper import WindowPaper

LOCK = ROOT / "reports/window-paper-freeze.json"
COUNTS = {"dev": 12, "test": 24}
SEEDS = {"dev": 82479, "test": 4226651}
ROLES = {
    "text": 3,
    "amount": 3,
    "edit": 2,
    "select": 1,
    "button": 2,
    "check": 2,
    "radio": 2,
}
CONTROLS = ("edit", "select", "button", "check", "radio")
VIEWS = ("raw", "auto", "corners")


def signature():
    files = [
        "bench/window_paper.c",
        "bench/window_paper.py",
        "bench/window_win32.c",
        "bench/window_dialog.py",
        "bench/window_select.py",
        "scripts/angled_ocr.py",
        *(
            f"shira/{k}.py"
            for k in (
                "panel",
                "glyphs",
                "glyph_dense",
                "glyph_contours",
                "glyph_vocab",
                "ocr",
                "language",
                "icons",
                "quick_ocr",
                "read_target",
                "printnet",
                "window_address",
                "window_units",
                "window_point",
                "window_box",
                "window_locale",
                "window_control",
                "window_features",
                "window_text",
                "window_select",
                "window_panel",
                "window_paper",
            )
        ),
        *(
            f"models/{k}.npz"
            for k in (
                "window_point",
                "window_panel",
                "window_select",
                "window_box",
                "window_control",
            )
        ),
        *(
            f"models/{k}.onnx"
            for k in ("window_caption", "window_read", "glyphs", "panel")
        ),
    ]
    return {
        "pages": COUNTS,
        "projection_seeds": SEEDS,
        "views": list(VIEWS),
        "tasks_per_page": ROLES,
        "absent_per_page": 24,
        "sha256": {name: file_hash(ROOT / name) for name in files},
    }


def frozen():
    if signature() != json.loads(LOCK.read_text(encoding="utf-8")):
        raise ValueError("Fixture, scorer or weights changed")
    return file_hash(LOCK)


def compile_fixture(root):
    cc = shutil.which("x86_64-w64-mingw32-gcc")
    if cc is None and os.name == "nt":
        cc = shutil.which("gcc")
    if cc is None:
        raise RuntimeError("Install a MinGW gcc targeting Windows")
    exe = root / "paper.exe"
    subprocess.run(
        [
            cc,
            "-O2",
            "-Wall",
            "-Wextra",
            "-municode",
            "-std=c11",
            "-finput-charset=UTF-8",
            str(ROOT / "bench/window_paper.c"),
            "-o",
            str(exe),
            "-lcomctl32",
            "-lgdi32",
        ],
        check=True,
        timeout=100,
    )
    return exe


def role(t):
    return "amount" if t.kind == "price" else t.kind


def queries(tasks):
    positives = [(role(t), t.label) for t in tasks]
    if Counter(k for k, _ in positives) != ROLES:
        raise ValueError("Unexpected panel contents")
    first = dict(positives)
    values = [text for key, text in positives if key == "amount"]
    label = first["text"]
    value = first["amount"]
    negatives = [
        ("duplicate", "text", "Локальная копия"),
        ("missing", "button", "К эскизам"),
        ("missing", "radio", "Другое"),
        ("missing", "edit", "Адрес"),
        ("missing", "check", "Авансовый платёж"),
        ("text", "text", label[:-1] + "Я"),
        ("text", "text", label + "5"),
        ("cents", "amount", value[:-1] + str((int(value[-1]) + 1) % 10)),
        ("unit", "amount", value + " ₽"),
        ("sign", "amount", "-" + value),
        *(("partial", "amount", v.split(" ")[1]) for v in values),
        *(("short", k, first[k][:-1]) for k in ("edit", "check", "button")),
        *(("extended", k, first[k] + "а") for k in ("edit", "check", "button")),
        *(
            ("role", other, first[k])
            for k, other in (
                ("edit", "select"),
                ("select", "edit"),
                ("check", "radio"),
                ("radio", "check"),
                ("edit", "button"),
            )
        ),
    ]
    requests = positives + [(kind, label) for _, kind, label in negatives]
    if len(negatives) != 24 or len(set(requests)) != len(requests):
        raise ValueError("Overlapping or incomplete queries")
    return requests, [t[0] for t in negatives]


def location(hit, matrix):
    if hit is None:
        return None
    pt = cv2.perspectiveTransform(np.float32([[hit.point]]), matrix)[0, 0]
    return tuple(map(int, np.rint(pt)))


def active(t):
    """The fixture marks one row in each consecutive pair of a given kind."""
    if t.kind not in ("check", "radio") or not 9 <= t.index < 13:
        raise ValueError("Expected two pairs of native marks")
    return bool((t.index - 9) % 2 == (t.page + int(t.kind == "radio")) % 2)


class Earlier:
    """Expose the previous general desktop suggester to the identical pixels."""

    def __init__(self):
        self.model = WindowLocale(MODELS)
        self.input = WindowAddress(MODELS)

    def locate(self, bgr, requests, *, photo, quad):
        frame, inv = self.input._input(bgr, photo, 16 / 9, quad, lambda: False)
        if frame is None:
            return [None] * len(requests)
        self.model.clear()
        hits = []
        for kind, label in requests:
            query = f"{KINDS.get(kind, KINDS['text'])} «{label}»"
            hint = self.model.suggest(frame, query)
            if hint and inv is not None:
                # Only physical points are used for evaluation.
                hint = self.input._project(
                    AddressHit(hint.point, hint.box, hint.confidence, "", None),
                    inv,
                    frame,
                    bgr,
                )
            hits.append(hint)
        self.model.clear()
        return hits


def increment(groups, key, **values):
    groups[key].update({k: int(v) for k, v in values.items()})


def annotate(frame, hits, tasks, matrix, path):
    view = frame.copy()
    for i, (hit, t) in enumerate(zip(hits, tasks, strict=True)):
        if hit is None:
            continue
        p = hit.point
        colour = (43, 161, 38) if t.contains(location(hit, matrix)) else (65, 45, 219)
        radius = 14 if frame.shape[1] > 1300 else 10
        cv2.circle(view, p, radius, (245, 245, 245), 4, cv2.LINE_AA)
        cv2.circle(view, p, radius, colour, 2, cv2.LINE_AA)
        cv2.circle(view, p, 2, colour, -1, cv2.LINE_AA)
        x, y = p[0] + radius - 1, p[1] - radius
        cv2.putText(
            view,
            str(i + 1),
            (x, y),
            cv2.FONT_HERSHEY_DUPLEX,
            0.54,
            (250, 250, 250),
            4,
            cv2.LINE_AA,
        )
        cv2.putText(
            view,
            str(i + 1),
            (x, y),
            cv2.FONT_HERSHEY_DUPLEX,
            0.54,
            colour,
            1,
            cv2.LINE_AA,
        )
    cv2.imencode(".png", view)[1].tofile(path)


def summary(rows):
    return {key: dict(value) for key, value in rows.items()}


def benchmark(folder, out, split):
    cv2.setNumThreads(1)
    n = COUNTS[split]
    identity = frozen() if split == "test" else None
    exe = compile_fixture(folder)
    run(exe, folder, split, n)
    engines = {"locale": Earlier(), "paper": WindowPaper(MODELS)}
    metrics = {}
    timings = defaultdict(list)
    clicks = defaultdict(list)
    expected = {}
    errors = []
    seen = 0
    for frame, tasks in pages(folder):
        k = tasks[0].page
        if k != seen or len(tasks) != 15:
            raise ValueError("Missing controls")
        seen += 1
        requests, decoys = queries(tasks)
        camera, p = capture(frame, seed=SEEDS[split] + k, near=True)
        sz = np.float32(camera.shape[1::-1])
        corners = np.float32(p * sz / (sz - 1))
        back = cv2.getPerspectiveTransform(
            np.float32(p * sz), UNIT * (np.float32(frame.shape[1::-1]) - 1)
        )
        for t in tasks:
            if t.kind not in CONTROLS:
                continue
            expected[k, t.index] = t.kind
            x, y, r, b = t.box
            clicks["reference"].append((k, t.index, (x + r) // 2, (y + b) // 2))
        for view in VIEWS:
            photo = view != "raw"
            src = camera if photo else frame
            matrix = back if photo else np.eye(3)
            quad = corners if view == "corners" else None
            for name, engine in engines.items():
                key = f"{name}/{view}"
                group = metrics.setdefault(key, defaultdict(Counter))
                wall, cpu = time.perf_counter_ns(), time.process_time_ns()
                hits = engine.locate(src, requests, photo=photo, quad=quad)
                timings[key + "/cpu"].append((time.process_time_ns() - cpu) * 1e-6)
                timings[key + "/wall"].append((time.perf_counter_ns() - wall) * 1e-6)
                positive = hits[: len(tasks)]
                misses = []
                for hit, t in zip(positive, tasks, strict=True):
                    point = location(hit, matrix)
                    inside = t.contains(point)
                    for part in ("all", role(t)):
                        increment(
                            group,
                            part,
                            n=1,
                            offered=point is not None,
                            inside=inside,
                            wrong=point is not None and not inside,
                        )
                    if name == "paper" and t.kind in ("check", "radio"):
                        state = hit is not None and hit.checked is not None
                        increment(
                            group,
                            "state",
                            n=1,
                            offered=state,
                            correct=inside and state and hit.checked == active(t),
                        )
                    if name == "paper" and point is not None and t.kind in CONTROLS:
                        clicks[view].append((k, t.index, *point))
                    if not inside:
                        misses.append(
                            (t.index, "wrong" if point is not None else "abstain")
                        )
                absent = []
                for j, (group_name, hit) in enumerate(
                    zip(decoys, hits[len(tasks) :], strict=True)
                ):
                    for part in ("absent", "absent_" + group_name):
                        increment(group, part, n=1, offered=hit is not None)
                    if hit is not None:
                        absent.append(j)
                increment(
                    group,
                    "complete",
                    n=1,
                    hits=not misses,
                    hits_and_no_extras=not misses and not absent,
                )
                if name == "paper":
                    if misses or absent:
                        errors.append(
                            {"view": view, "page": k, "miss": misses, "decoys": absent}
                        )
                    if k < 2 and view in ("raw", "auto"):
                        annotate(
                            src, positive, tasks, matrix, out / f"form-{k}-{view}.png"
                        )
        print(f"page {k + 1}/{n}", flush=True)
    if seen != n:
        raise ValueError("Incomplete rendering")
    replay = {}
    for view in ("reference", *VIEWS):
        events = run(exe, folder, split, n, clicks[view])
        by_role = defaultdict(Counter)
        for key, kind in expected.items():
            ok, typed = events.get(key, (False, False))
            for part in ("all", kind):
                increment(
                    by_role,
                    part,
                    n=1,
                    offered=key in events,
                    passed=ok and (kind != "edit" or typed),
                    typed=typed,
                )
        replay[view] = summary(by_role)
    return {
        "platform": platform.system(),
        "build": platform.version(),
        "renderer": "Windows" if os.name == "nt" else "Wine",
        "split": split,
        "pages": n,
        "freeze": identity,
        "capture": "PrintWindow client of own process. The perspective views are simulated.",
        "events": "Child window messages after geometry check. No system input. Each action is independent.",
        "metrics": {k: summary(v) for k, v in metrics.items()},
        "replay": replay,
        "timings_ms_for_39_requests": stats(timings),
        "misses": errors,
    }


def failures(result):
    n = result["pages"]
    problems = []
    if result["replay"]["reference"]["all"]["passed"] != 9 * n:
        problems.append("fixture input")
    for view in VIEWS:
        model = result["metrics"]["paper/" + view]
        minimum = 0.83 if view == "raw" else 0.65
        for role, count in ROLES.items():
            values = model[role]
            if values["n"] != count * n or values["inside"] < minimum * count * n:
                problems.append(view + "/" + role)
        if model["all"]["wrong"] * 50 > model["all"]["offered"]:
            problems.append(view + "/precision")
        if model["absent"]["n"] != 24 * n or model["absent"]["offered"] * 50 > 24 * n:
            problems.append(view + "/absent")
        if model["state"]["correct"] < minimum * 4 * n:
            problems.append(view + "/states")
        events = result["replay"][view]["all"]
        if (
            events["passed"] < minimum * 9 * n
            or events["passed"] * 50 < 49 * events["offered"]
        ):
            problems.append(view + "/events")
    return problems


def main():
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=("dev", "native"))
    p.add_argument("--out", required=True, type=Path)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    with tempfile.TemporaryDirectory() as folder:
        result = benchmark(
            Path(folder), args.out, "test" if args.mode == "native" else "dev"
        )
    result["failures"] = failures(result)
    (args.out / "report.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8"
    )
    for key, group in result["metrics"].items():
        print(key, group["all"], "absent", group["absent"])
    for view, group in result["replay"].items():
        print("replay", view, group["all"])
    if result["failures"]:
        raise SystemExit("Review needed: " + ", ".join(result["failures"]))


if __name__ == "__main__":
    main()
