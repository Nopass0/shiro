"""Exercise a private Win32 ListView using only prompts and client-area pixels.

Each active challenge lives in an isolated fixture process. The only command
that attempts a real selection names a client point in its own child window.
The model never receives labels, test configuration or a selected index.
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
from collections import Counter
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path

import cv2
import numpy as np

from shira.window_list import ListSearch

ROOT = Path(__file__).resolve().parents[1]
LOCK = ROOT / "reports/window-list-freeze.json"
MODES = ("unique", "absent", "duplicate", "changed")
EXPECTED = ("clicked", "skip", "skip", "stale")
REASONS = ("unique", "absent", "ambiguous", "unique")
SOURCES = (
    "bench/window_list.py",
    "bench/window_list.c",
    "bench/window_win32.c",
    "shira/window_list.py",
    "shira/window_units.py",
    "shira/quick_ocr.py",
    "shira/printnet.py",
    "models/window_caption.onnx",
)
NOTCHES = -4


def plans(split):
    n = 8 if split == "dev" else 16
    # Distinct long, short and medium cases at two scales and two languages.
    for i in range(n + 12):
        length = (101 + 19 * i % 61) if split == "dev" else (139 + 31 * i % 107)
        yield i, length, max(0, (i - n) // 4 + 1)
    yield n + 12, 477 if split == "dev" else 1024, 0


def signature():
    def digest(path):
        blob = (ROOT / path).read_bytes()
        if path.endswith((".c", ".py")):
            blob = blob.replace(b"\r\n", b"\n")
        return sha256(blob).hexdigest()

    return {path: digest(path) for path in SOURCES}


def frozen():
    raw = LOCK.read_bytes().replace(b"\r\n", b"\n")
    if json.loads(raw) != signature():
        raise RuntimeError("The held-out ListView challenge changed")
    return sha256(raw).hexdigest()


def build(temp):
    cc = shutil.which("x86_64-w64-mingw32-gcc")
    if cc is None and os.name == "nt":
        cc = shutil.which("gcc")
    if not cc:
        raise RuntimeError("A Windows-targeting MinGW toolchain is required")
    exe = temp / "viewer.exe"
    subprocess.run(
        [
            cc,
            "-std=c11",
            "-O2",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-municode",
            "-finput-charset=UTF-8",
            str(ROOT / "bench/window_list.c"),
            "-lcomctl32",
            "-lgdi32",
            "-o",
            str(exe),
        ],
        check=True,
        timeout=90,
    )
    return exe


class ListFixture:
    """Private process. The typed local methods cannot address a different HWND."""

    def __init__(self, exe):
        run = [str(exe)] if os.name == "nt" else ["wine", exe.name]
        self.child = subprocess.Popen(
            run, cwd=exe.parent, stdin=subprocess.PIPE, stdout=subprocess.PIPE
        )
        self.current = None
        self.active = False

    def write(self, message):
        self.child.stdin.write((message + "\n").encode("ascii"))
        self.child.stdin.flush()

    def line(self):
        data = self.child.stdout.readline(401)
        if not 2 <= len(data) < 400 or not data.endswith(b"\n"):
            raise RuntimeError("Fixture closed or exceeded its reply budget")
        return data[:-1].decode("utf8")

    def image(self):
        tag, w, h = self.line().split()
        w, h = int(w), int(h)
        if tag != "FRAME" or not 300 <= w <= 960 or not 200 <= h <= 720:
            raise RuntimeError("Unexpected client dimensions")
        raw = self.child.stdout.read(4 * w * h)
        if len(raw) != 4 * w * h:
            raise RuntimeError("Truncated client frame")
        self.current = cv2.cvtColor(
            np.frombuffer(raw, np.uint8).reshape(h, w, 4), cv2.COLOR_BGRA2BGR
        )
        return self.current

    def begin(self, split, index, n, mode):
        if self.active or split not in ("dev", "test"):
            raise RuntimeError("Unexpected state")
        self.active = True
        self.write(f"N {int(split == 'test')} {index} {n} {mode}")
        task = self.line()
        if not task.startswith("LABEL "):
            raise RuntimeError("Missing request")
        return task[6:], self.image()

    def move(self, kind):
        if not self.active:
            raise RuntimeError("The challenge ended")
        self.write({"top": "H", "bottom": "B", "down": f"W {NOTCHES}"}[kind])
        return self.image()

    def resolve(self, point):
        if not self.active:
            raise RuntimeError("No challenge")
        self.active = False
        if point is None:
            self.write("S")
        else:
            if not point.current(self.current):
                raise RuntimeError("Stale suggestion")
            self.write(f"C {int(point.x)} {int(point.y)}")
        tag, result = self.line().split()
        if tag != "RESULT" or result not in (
            "skip",
            "clicked",
            "wrong",
            "miss",
            "stale",
        ):
            raise RuntimeError("Malformed acknowledgement")
        if point is not None:
            self.image()
        return result

    def close(self):
        if self.child.poll() is None:
            try:
                self.write("Q")
                self.child.stdin.close()
                self.child.wait(timeout=10)
            except (BrokenPipeError, subprocess.TimeoutExpired):
                self.child.kill()
                self.child.wait(timeout=5)
        self.child.stdout.close()
        if self.child.returncode:
            raise RuntimeError("Private ListView process failed")


def selected(frame, after, point):
    """Verify that the predicted row visibly changed after the click."""
    if point is None or after.shape != frame.shape:
        return False
    x, y, r, b = point.box
    if not 0 <= x < r <= frame.shape[1] or not 0 <= y < b <= frame.shape[0]:
        return False
    diff = cv2.absdiff(frame, after)
    mask = np.max(diff, axis=2) > 12
    coverage = mask[y:b, x:r].mean()
    if coverage < 0.18:
        return False
    count = mask.sum(1)
    margin = b - y
    total = int(count.sum())
    return bool(total and count[max(0, y - margin) : b + margin].sum() >= 0.85 * total)


def millis(start):
    return round((time.perf_counter_ns() - start) / 1e6, 3)


def save(path, frame):
    if not cv2.imwrite(str(path), frame):
        raise OSError("Cannot save fictional fixture")


def take(fixture, engine, split, case, mode, store):
    index, n, action = case
    task, initial = fixture.begin(split, index, n, action)
    current = initial
    elapsed = 0.0

    def move(kind):
        nonlocal current, elapsed
        t = time.perf_counter_ns()
        current = fixture.move(kind)
        elapsed += millis(t)
        return current

    start = time.perf_counter_ns()
    hit = engine.locate(initial, task, move)
    scan = millis(start)
    before = current
    result = fixture.resolve(hit)
    full = millis(start)
    after = fixture.current
    changed = result == "clicked" and selected(before, after, hit)
    stats = engine.stats
    success = (
        result == EXPECTED[action]
        and stats.reason == REASONS[action]
        and stats.rows == n
        and (result != "clicked" or changed)
    )
    sample = False
    if store and (index in (0, 5, 10, 20) or n > 400 or not success):
        save(store / f"case-{index:02}-start.png", initial)
        save(store / f"case-{index:02}-before.png", before)
        if hit:
            save(store / f"case-{index:02}-after.png", after)
        sample = True
    return {
        "index": index,
        "method": mode,
        "case": MODES[action],
        "rows_expected": n,
        "language": "en" if index % 2 else "ru",
        "scale": 125 if index % 4 >= 2 else 100,
        "expected": EXPECTED[action],
        "ack": result,
        "highlight": bool(changed),
        "ok": bool(success),
        "sample": sample,
        "point": [hit.x, hit.y] if hit else None,
        "box": list(hit.box) if hit else None,
        **({"prompt": task} if sample else {}),
        **asdict(stats),
        "ms": full,
        "search_ms": scan,
        "movement_ms": round(elapsed, 3),
        "model_ms": round(scan - elapsed, 3),
    }


def aggregate(rows):
    stats = {}
    for mode in ("reuse", "all"):
        group = [r for r in rows if r["method"] == mode]
        if not group:
            continue
        timed = [r for r in group if r["rows_expected"] <= 400]
        totals = Counter()
        for r in group:
            totals["cases"] += 1
            totals["ok"] += r["ok"]
            totals[r["ack"]] += 1
            for k in ("rows", "reads", "cache_hits", "moves", "replay"):
                totals[k] += r[k]
        for key in ("ms", "model_ms", "movement_ms"):
            a = [r[key] for r in timed]
            totals["median_" + key] = round(float(np.median(a)), 3)
            totals["p95_" + key] = round(float(np.quantile(a, 0.95)), 3)
        stats[mode] = dict(totals)
    return stats


def run(split, out):
    from onnxruntime import __version__ as ort_version

    digest = frozen() if split == "test" or LOCK.exists() else None
    cv2.setNumThreads(1)
    out.mkdir(parents=True, exist_ok=False)
    report = {
        "split": split,
        "freeze": digest,
        "host": ("Windows" if os.name == "nt" else "Wine"),
        "platform": platform.system(),
        "version": platform.version() if os.name == "nt" else "",
        "numpy": np.__version__,
        "opencv": cv2.__version__,
        "onnxruntime": ort_version,
        "trials": [],
    }
    with tempfile.TemporaryDirectory() as directory:
        exe = build(Path(directory))
        fixture = ListFixture(exe)
        try:
            engines = {
                "reuse": ListSearch(ROOT / "models"),
                "all": ListSearch(ROOT / "models", reuse=False),
            }
            for case in plans(split):
                order = ("all", "reuse") if case[0] % 2 else ("reuse", "all")
                for method in order:
                    row = take(
                        fixture,
                        engines[method],
                        split,
                        case,
                        method,
                        out if method == "reuse" else None,
                    )
                    report["trials"].append(row)
                    print(
                        method,
                        case,
                        row["ack"],
                        row["reason"],
                        row["rows"],
                        row["ms"],
                        row["ok"],
                        flush=True,
                    )
        finally:
            fixture.close()
    if digest and digest != frozen():
        raise RuntimeError("Inputs changed")
    report["totals"] = aggregate(report["trials"])
    (out / "report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n", "utf8"
    )
    print(json.dumps(report["totals"]), flush=True)
    return report


def failures(report):
    errors = []
    for method in ("reuse", "all"):
        selected = [r for r in report["trials"] if r["method"] == method]
        if not selected or any(
            r["ack"] in ("wrong", "miss")
            or r["case"] != "unique"
            and r["ack"] == "clicked"
            for r in selected
        ):
            errors.append(f"{method} unexpected selection")
        if method == "reuse":
            for kind in MODES:
                subset = [r for r in selected if r["case"] == kind]
                if not subset or sum(r["ok"] for r in subset) < len(subset) * 0.85:
                    errors.append(f"{method} low pass count for {kind}")
    return errors


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=("test", "dev"))
    ap.add_argument("--out", type=Path)
    ap.add_argument("--freeze", action="store_true")
    args = ap.parse_args()
    if args.freeze:
        if args.split or args.out:
            ap.error("Use --freeze alone")
        with LOCK.open("x", encoding="utf8", newline="\n") as f:
            f.write(json.dumps(signature(), sort_keys=True, indent=2) + "\n")
        print(frozen())
        return
    if not args.split or not args.out:
        ap.error("--split and --out required")
    errors = failures(run(args.split, args.out))
    if errors:
        raise SystemExit(", ".join(errors))


if __name__ == "__main__":
    main()
