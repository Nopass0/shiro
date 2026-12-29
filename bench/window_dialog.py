"""Generate and replay public, fictional Win32 control tasks in an isolated folder.

Windows:
    python -m bench.window_dialog native --out /path/to/new/artifacts --count 16

Requires a MinGW gcc in PATH. Uses only the fixture's own PrintWindow image and
window-local click messages. No screenshots of other processes, SendInput,
network access, shell commands or desktop automation libraries.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import shutil
import subprocess
import tempfile
import time
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np

from shira.window_control import WindowControl, route, symbols
from shira.window_point import WindowPoint
from shira.window_text import Cue

ROOT = Path(__file__).resolve().parents[1]
LOCK = ROOT / "reports/window-controls-freeze.json"
MODELS = ROOT / "models"
THRESHOLD = 0.80
SEED_FILES = (
    "bench/window_win32.c",
    "bench/window_dialog.py",
    "bench/window_dialog_train.py",
    "shira/window_control.py",
    "models/window_control.npz",
    "reports/window-freeze.json",
    "shira/window_point.py",
    "shira/window_features.py",
    "shira/window_text.py",
    "models/window_point.npz",
    "models/window_read.onnx",
    "models/glyphs.onnx",
    "data/window-control/nt/training.json",
    "data/window-control/wine/training.json",
)


def digest():
    return {
        s: hashlib.sha256(
            (ROOT / s).read_bytes().replace(b"\r\n", b"\n")
            if s.endswith((".py", ".c", ".json"))
            else (ROOT / s).read_bytes()
        ).hexdigest()
        for s in SEED_FILES
    }


def locked():
    data = json.loads(LOCK.read_text(encoding="utf-8"))
    if data["sha256"] != digest() or data["threshold"] != THRESHOLD:
        raise ValueError("Frozen files or threshold changed")
    return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()


@dataclass(frozen=True)
class Target:
    page: int
    index: int
    kind: str
    label: str
    box: tuple[int, int, int, int]

    def contains(self, p):
        if p is None:
            return False
        x, y = p
        l, t, r, b = self.box
        return l <= x < r and t <= y < b

    @property
    def entry(self):
        return self.kind in {"edit", "combo"}

    def instruction(self):
        ru = any("А" <= c <= "я" for c in self.label)
        if self.kind == "arrow":
            name = {"Back": "назад", "Forward": "вперёд", "Up": "вверх"}[self.label]
            return (
                f"Нажми на стрелку {name}"
                if (self.page + self.index) % 2
                else f"Click the {self.label} arrow"
            )
        if self.entry:
            templates = (
                ("Поставь курсор в поле «{}»", "Нажми в поле «{}»", "Покажи поле «{}»")
                if ru
                else (
                    'Click the "{}" field',
                    'Focus the "{}" input',
                    'Select the "{}" field',
                )
            )
        else:
            templates = ("Нажми кнопку «{}»",) if ru else ('Click the "{}" button',)
        return templates[(self.page + self.index) % len(templates)].format(self.label)


def missing(ru, split):
    if split == "fresh":
        return (
            ("Покажи поле «Картотека»", "Покажи поле «Номер заказа»")
            if ru
            else ('Click the "Countryside" field', 'Focus the "Surname" input')
        )
    if split == "test":
        return (
            ("Покажи поле «Ошибка»", "Покажи поле «Год выпуска»")
            if ru
            else ('Click the "Warning" field', 'Focus the "City name" input')
        )
    if split == "dev":
        return (
            ("Покажи поле «Погода»", "Покажи поле «Столбик»")
            if ru
            else ('Click the "Weather" field', 'Focus the "Telephone" input')
        )
    return (
        ("Покажи поле «Кинозал»", "Покажи поле «Свойства»")
        if ru
        else ('Click the "Cinema" field', 'Focus the "Postal code" input')
    )


def pages(root, diagnostics=None):
    grouped = defaultdict(list)
    for line in (root / "controls.tsv").read_text(encoding="utf-8").splitlines():
        k, j, kind, text, *rect = line.split("\t")
        task = Target(int(k), int(j), kind, text, tuple(map(int, rect)))
        grouped[task.page].append(task)
    for page, tasks in grouped.items():
        frame = cv2.imdecode(
            np.fromfile(root / f"frame{page:03d}.bmp", dtype=np.uint8), cv2.IMREAD_COLOR
        )
        h, w = frame.shape[:2] if frame is not None else (0, 0)
        invalid = []
        for task in tasks:
            l, t, r, b = task.box
            if not (0 <= l < r <= w and 0 <= t < b <= h):
                invalid.append(task.index)
        error = ""
        if frame is None or frame.std() < 3:
            error = f"No usable fixture pixels on page {page} ({w}x{h})"
        elif invalid:
            details = ", ".join(
                f"{t.kind}[{t.index}]={t.box}" for t in tasks if t.index in invalid
            )
            error = f"Bad control bounds on page {page} ({w}x{h}): {details}"
        # Export only this fixture's own PrintWindow client, even when all
        # geometry checks fail before either scorer has seen any screenshot.
        if diagnostics is not None and (page == 0 or error):
            filename = "invalid" if error else "sample"
            if frame is not None:
                cv2.imencode(".png", frame)[1].tofile(diagnostics / f"{filename}.png")
            metadata = {
                "page": page,
                "width": w,
                "height": h,
                "error": error,
                "invalid_indices": invalid,
                "controls": [asdict(t) for t in tasks],
            }
            (diagnostics / f"{filename}.json").write_text(
                json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
            )
        if error:
            raise ValueError(error)
        yield frame, tasks


def compile_fixture(root):
    compiler = shutil.which("x86_64-w64-mingw32-gcc")
    if not compiler and os.name == "nt":
        compiler = shutil.which("gcc")
    if not compiler:
        raise RuntimeError("Install x86_64-w64-mingw32-gcc (MinGW on Windows)")
    exe = root / "fixture.exe"
    subprocess.run(
        [
            compiler,
            "-std=c11",
            "-O2",
            "-Wall",
            "-Wextra",
            "-municode",
            "-finput-charset=UTF-8",
            str(ROOT / "bench/window_win32.c"),
            "-lcomctl32",
            "-lgdi32",
            "-o",
            str(exe),
        ],
        check=True,
        timeout=100,
    )
    return exe


def run(exe, root, split, n, clicks=None):
    if not 1 <= n <= 96:
        raise ValueError("Expected 1..96 pages")
    args = [str(exe), split, str(n)]
    if os.name != "nt":
        if not os.environ.get("WINEPREFIX") or not os.environ.get("DISPLAY"):
            raise RuntimeError("Set an isolated Wine prefix and display")
        args.insert(0, "wine")
    if clicks is not None:
        (root / "points.tsv").write_text(
            "".join("%d\t%d\t%d\t%d\n" % item for item in clicks), encoding="ascii"
        )
        args.append("points.tsv")
    subprocess.run(args, cwd=root, check=True, timeout=180)
    if clicks is None:
        return
    if (root / "controls.tsv").read_bytes() != (
        root / "replay-controls.tsv"
    ).read_bytes():
        raise RuntimeError("Fixture moved between capture and replay")
    rows = [
        tuple(map(int, s.split()))
        for s in (root / "events.tsv").read_text().splitlines()
    ]
    if [(a, b) for a, b, *_ in rows] != [item[:2] for item in clicks]:
        raise RuntimeError("Replay out of sync")
    return {(a, b): (bool(cmd), bool(typed)) for a, b, cmd, typed in rows}


def summary(rows):
    result = {}
    for label, selector in (
        ("all", lambda r: True),
        ("input", lambda r: r["kind"] in ("edit", "combo")),
        ("ru", lambda r: r["ru"]),
        ("en", lambda r: not r["ru"]),
        *(
            (k, lambda r, t=k: r["kind"] == t)
            for k in ("edit", "combo", "arrow", "button")
        ),
    ):
        items = [r for r in rows if selector(r)]
        if not items:
            continue
        keys = ("inside", "offered", "passed", "offered_passed", "missing")
        result[label] = {
            "n": len(items),
            **{k: sum(int(v[k]) for v in items) for k in keys},
        }
    return result


def stats(times):
    return {
        k: {
            "n": len(v),
            "median": round(float(np.median(v)), 3),
            "p95": round(float(np.percentile(v, 95)), 3),
        }
        for k, v in times.items()
        if v
    }


def assess(exe, root, split, n, out, auxiliary, save_examples):
    baseline = WindowPoint(MODELS)
    engine = WindowControl(MODELS, base=baseline) if auxiliary else baseline
    if abs(baseline.scorer.threshold - THRESHOLD) > 1e-6:
        raise ValueError("Unexpected default threshold")
    rows = []
    clicks = []
    times = defaultdict(list)
    negatives = false_accept = 0
    for frame, tasks in pages(root, out if save_examples and not auxiliary else None):
        engine.clear()
        pixel_id = hashlib.sha256(frame).hexdigest()
        seen = set()
        for task in tasks:
            query = task.instruction()
            cue = Cue.parse(query)
            start = time.perf_counter_ns()
            hint = engine.suggest(frame, query, threshold=0.0)
            elapsed = (time.perf_counter_ns() - start) * 1e-6
            if auxiliary and route(cue) in ("back", "forward", "up"):
                key = "arrow"
            else:
                mode = "input" if auxiliary and task.entry else "base"
                key = mode + ("_warm" if mode in seen else "_cold")
                seen.add(mode)
            times[key].append(elapsed)
            point = hint.point if hint else None
            if point is not None:
                clicks.append((task.page, task.index, *point))
            if auxiliary and task.kind == "arrow":
                proposals = symbols(frame)[0]
                available = any(
                    task.contains(((l + r) // 2, (t + b) // 2))
                    for l, t, r, b in proposals
                )
            else:
                indexed = (
                    engine._edits(frame, lambda: False)
                    if auxiliary and task.entry
                    else baseline._frame(frame, cue, lambda: False)
                )
                startidx = indexed.end if auxiliary and task.entry else 0
                available = any(task.contains(p) for p in indexed.points[startidx:])
            rows.append(
                {
                    "page": task.page,
                    "index": task.index,
                    "kind": task.kind,
                    "ru": any("А" <= c <= "я" for c in query),
                    "inside": task.contains(point),
                    "missing": not available,
                    "offered": bool(
                        hint and hint.confidence >= baseline.scorer.threshold
                    ),
                    "point": point,
                    "confidence": round(hint.confidence, 5) if hint else None,
                }
            )
        for q in missing(any("А" <= c <= "я" for c in tasks[-1].label), split):
            negatives += 1
            false_accept += int(engine.suggest(frame, q) is not None)
        if hashlib.sha256(frame).hexdigest() != pixel_id:
            raise AssertionError("Model mutated the test image")
        if auxiliary and save_examples and tasks[0].page < 4:
            cv2.imencode(".png", frame)[1].tofile(
                out / f"dialog{tasks[0].page:02d}.png"
            )
    if len({r["page"] for r in rows}) != n:
        raise ValueError("Unexpected fixture count")
    after = root / "after000.bmp"
    after.unlink(missing_ok=True)
    events = run(exe, root, split, n, clicks)
    for row in rows:
        reached, typed = events.get((row["page"], row["index"]), (False, False))
        row["passed"] = typed if row["kind"] in ("combo", "edit") else reached
        row["offered_passed"] = row["offered"] and row["passed"]
    if save_examples and auxiliary:
        if after.is_file():
            img = cv2.imdecode(np.fromfile(after, dtype=np.uint8), cv2.IMREAD_COLOR)
            cv2.imencode(".png", img)[1].tofile(out / "typed00.png")
        (out / "examples.json").write_text(
            json.dumps([r for r in rows if r["page"] < 4], indent=2), encoding="utf-8"
        )
    return {
        "results": summary(rows),
        "absent_fields": {"n": negatives, "offered": false_accept},
        "latency_ms": stats(times),
    }


def evaluate(out, split, n, *, save_examples=True):
    cv2.setNumThreads(1)
    freeze = locked() if split in ("test", "fresh") else None
    out = out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise ValueError("Please use a new or empty output folder")
    with tempfile.TemporaryDirectory(dir=out) as d:
        root = Path(d)
        exe = compile_fixture(root)
        run(exe, root, split, n)
        report = {
            "platform": platform.system() + " " + platform.release(),
            "renderer": "Windows" if os.name == "nt" else "Wine",
            "split": split,
            "pages": n,
            "threshold": THRESHOLD,
            "freeze": freeze,
            "verification": "own PrintWindow client pixels, local messages, edit focus + 7 or WM_COMMAND",
            "version": platform.version(),
            "baseline": assess(exe, root, split, n, out, False, save_examples),
            "control": assess(exe, root, split, n, out, True, save_examples),
        }
    (out / "report.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    for name in ("baseline", "control"):
        print(name, report[name]["results"]["all"])
    return report


def export_training(out):
    """Generate the two fixed non-test partitions. No model or replay."""
    cv2.setNumThreads(1)
    out = out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise ValueError("Please use a new or empty output folder")
    manifest = {
        "version": 1,
        "os": platform.system(),
        "build": platform.version(),
        "renderer": "Windows" if os.name == "nt" else "Wine",
        "fixture": digest()["bench/window_win32.c"],
        "splits": {},
    }
    with tempfile.TemporaryDirectory(dir=out) as work:
        root = Path(work)
        exe = compile_fixture(root)
        for split, n in (("train", 64), ("dev", 20)):
            run(exe, root, split, n)
            items = []
            for image, targets in pages(root):
                page = targets[0].page
                if page != len(items):
                    raise ValueError("Unexpected order of rendered forms")
                path = out / f"{split}{page:03d}.png"
                cv2.imencode(".png", image)[1].tofile(path)
                items.append(
                    {
                        "page": page,
                        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                        "controls": [asdict(t) for t in targets],
                    }
                )
            if len(items) != n:
                raise ValueError("Incomplete training split")
            manifest["splits"][split] = items
            print(
                split,
                len(items),
                "forms",
                sum(len(v["controls"]) for v in items),
                "tasks",
            )
    (out / "training.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )


def check_results(report):
    """Reject severe role-specific regressions, even if overall accuracy is high."""
    problems = []
    for role in ("input", "arrow", "button"):
        result = report["control"]["results"][role]
        if result["n"] <= 0 or 2 * result["offered_passed"] < result["n"]:
            problems.append(
                f"{role}: {result['offered_passed']}/{result['n']} correctly offered"
            )
        if 10 * result["offered_passed"] < 9 * result["offered"]:
            problems.append(f"{role}: fewer than 90% of offered points worked")
    if problems:
        raise SystemExit("Failed native control checks: " + ", ".join(problems))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("native", "wine", "dev", "examples"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--count", type=int)
    p.add_argument(
        "--fresh",
        action="store_true",
        help="Run the independent fourth-generation holdout",
    )
    p.add_argument("--no-examples", action="store_true")
    a = p.parse_args()
    if a.mode == "native" and os.name != "nt":
        p.error("native requires Windows")
    if a.mode == "examples":
        export_training(a.out)
        raise SystemExit(0)
    if a.fresh and a.mode == "dev":
        p.error("--fresh selects a separate test split")
    count = (24 if a.fresh else 16) if a.count is None else a.count
    report = evaluate(
        a.out,
        "dev" if a.mode == "dev" else "fresh" if a.fresh else "test",
        count,
        save_examples=not a.no_examples,
    )
    check_results(report)
