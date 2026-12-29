"""Measure literal-name search with distractors in a private Win32 list.

No global input, window discovery or user documents. Only each viewer's
own rendered client pixels and requested wording enter the search.
"""

from __future__ import annotations

import argparse
import json
import os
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

from bench.window_list import ROOT, ListFixture, millis, selected
from bench.window_names_search import Search

LOCK = ROOT / "reports/window-names-port-freeze.json"
WEIGHT = ROOT / "models/window_names.onnx"
FACES = ("Arial", "Tahoma", "Times New Roman", "Calibri", "Segoe UI", "Consolas")
SCENARIOS = (
    "unique",
    "typo",
    "duplicate",
    "folder",
    "same_folder",
    "repaint",
    "wrong_folder",
    "extra_digit",
    "crossed",
)
PRESENT = ("unique", "folder")
FILES = (
    "bench/window_names.py",
    "bench/window_names.c",
    "bench/window_names_read.py",
    "shira/window_names_read.py",
    "bench/window_names_search.py",
    "bench/window_names_cases.py",
    "bench/window_names_grid.py",
    "tests/test_window_names_grid.py",
    "bench/window_list.py",
    "bench/window_list.c",
    "bench/window_win32.c",
    "shira/window_compare.py",
    "shira/read_target.py",
    "shira/ocr.py",
    "shira/window_paper.py",
    "shira/window_row.py",
    "shira/window_list.py",
    "shira/window_numbers.py",
    "shira/window_units.py",
    "shira/quick_ocr.py",
    "shira/printnet.py",
    "models/window_caption.onnx",
    "models/window_numbers.onnx",
    "models/window_names.onnx",
    "models/window_table.onnx",
)


def lock():
    result = {}
    for name in FILES:
        raw = (ROOT / name).read_bytes()
        if name.endswith((".c", ".py")):
            raw = raw.replace(b"\r\n", b"\n")
        result[name] = sha256(raw).hexdigest()
    return result


def build(folder):
    cc = shutil.which("x86_64-w64-mingw32-gcc")
    if not cc and os.name == "nt":
        cc = shutil.which("gcc")
    if not cc:
        raise RuntimeError("MinGW x64 compiler required")
    exe = folder / "names.exe"
    subprocess.run(
        [
            cc,
            "-std=c11",
            "-O2",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-DUNICODE",
            "-finput-charset=UTF-8",
            str(ROOT / "bench/window_names.c"),
            "-lcomctl32",
            "-lgdi32",
            "-o",
            str(exe),
        ],
        check=True,
        timeout=90,
    )
    return exe


def tasks(split, *, fresh=False):
    # Both spellings are requested, so success cannot be achieved by always
    # preferring a dictionary spelling. The reader sees no condition number.
    for i in range(24):
        n = 115 if split == "dev" else 145 + i * 29 % 79
        if fresh:
            n = 173 + i * 37 % 93
        for kind in range(len(SCENARIOS)):
            if split == "test" or kind in (0, 3) or i % 4 == kind % 4:
                yield i, n, kind
    if fresh:
        for i in range(6):
            yield 24 + i, 1024, 3 if i % 2 else 0
        return
    yield 24, 310 if split == "dev" else 1024, 0
    yield 25, 315 if split == "dev" else 1024, 3


def score(viewer, reader, method, split, case):
    i, n, kind = case
    prompt, initial = viewer.begin(split, i, n, kind)
    elapsed = 0.0

    def move(key):
        nonlocal elapsed
        begin = time.perf_counter_ns()
        frame = viewer.move(key)
        elapsed += millis(begin)
        return frame

    start = time.perf_counter_ns()
    point = reader.locate(initial, prompt, move)
    scan = millis(start)
    before = viewer.current
    ack = viewer.resolve(point)
    full = millis(start)
    changed = ack == "clicked" and selected(before, viewer.current, point)
    return {
        "task": i,
        "rows_expected": n,
        "case": SCENARIOS[kind],
        "method": method,
        "language": "en" if i % 2 else "ru",
        "requested_face": FACES[i // 2 % (6 if split == "test" else 4)],
        "unusual": bool(i // 12 % 2),
        "ack": ack,
        "proposed": point is not None,
        "highlight": bool(changed),
        "ms": full,
        "move_ms": round(elapsed, 3),
        "model_ms": round(scan - elapsed, 3),
        **asdict(reader.stats),
    }


def group(rows):
    n = len(rows)
    return {
        "n": n,
        "correct": sum(
            r["ack"] == "clicked" and r["highlight"] and r["rows"] == r["rows_expected"]
            for r in rows
        ),
        "acks": dict(Counter(r["ack"] for r in rows)),
        "reasons": dict(Counter(r["reason"] for r in rows)),
        "proposals": sum(r["proposed"] for r in rows),
        "examined_all": sum(r["rows"] == r["rows_expected"] for r in rows),
    }


def totals(rows):
    ordinary = [x for x in rows if x["rows_expected"] < 300]
    large = [x for x in rows if x["rows_expected"] >= 300]
    pos = [x for x in ordinary if x["case"] in PRESENT]
    neg = [x for x in ordinary if x["case"] not in (*PRESENT, "repaint")]
    repaint = [x for x in ordinary if x["case"] == "repaint"]
    return {
        "positive": group(pos),
        "negative": group(neg),
        "repaint": group(repaint),
        "long": group(large),
        "by_task": {
            case: group([x for x in ordinary if x["case"] == case])
            for case in SCENARIOS
        },
        "by_requested_face": {
            face: group([x for x in pos if x["requested_face"] == face])
            for face in FACES
        },
        "by_spelling": {
            label: group([x for x in pos if x["unusual"] == bool(j)])
            for j, label in enumerate(("standard", "unusual"))
        },
        "by_language": {
            lang: group([x for x in pos if x["language"] == lang])
            for lang in ("ru", "en")
        },
        "medians": {
            label: {
                field: round(float(np.median([x[field] for x in items])), 2)
                for field in (
                    "rows",
                    "ocr_numbers",
                    "cache_hits",
                    "moves",
                    "replay",
                    "model_ms",
                    "move_ms",
                    "ms",
                )
            }
            for label, items in (("positive", pos), ("long", large))
        },
    }


def paired(rows):
    old = [r for r in rows if r["method"] == "caption"]
    new = [r for r in rows if r["method"] == "dual"]

    def event(r):
        if r["ack"] in ("wrong", "miss"):
            return "wrong"
        if r["ack"] == "clicked" and r["highlight"] and r["rows"] == r["rows_expected"]:
            return "verified"
        return r["ack"]

    pairs = {}
    for a, b in zip(old, new, strict=True):
        if (a["task"], a["case"], a["rows_expected"]) != (
            b["task"],
            b["case"],
            b["rows_expected"],
        ):
            raise ValueError("Not a paired run")
        group = "long" if a["rows_expected"] >= 300 else a["case"]
        key = f"{event(a)} -> {event(b)}"
        pairs.setdefault(group, Counter())[key] += 1
    return pairs


def failures(report):
    result = []
    for group_name in ("positive", "long"):
        g = report[group_name]
        if g["correct"] * 2 < g["n"]:
            result.append(f"insufficient coverage on {group_name}")
        if (
            sum(g["acks"].get(k, 0) for k in ("wrong", "miss"))
            or g["acks"].get("clicked", 0) != g["correct"]
        ):
            result.append(f"incorrect click or incomplete proof on {group_name}")
    if report["negative"]["proposals"]:
        result.append("proposed a negative example")
    repaint = report["repaint"]
    if (
        not repaint["proposals"]
        or repaint["acks"].get("stale", 0) != repaint["proposals"]
    ):
        result.append("repaint control")
    return result


def run(split, *, grid=False, fresh=False):
    cv2.setNumThreads(1)
    rows = []
    reader = Search
    if grid:
        from bench.window_names_grid import GridSearch

        reader = GridSearch
    readers = {
        "caption": reader(ROOT / "models"),
        "dual": reader(ROOT / "models", token_model=WEIGHT),
    }
    with tempfile.TemporaryDirectory() as name:
        if fresh:
            from bench.window_names_cases import build as new_fixture

            fixture = ListFixture(new_fixture(Path(name), fresh=True))
        else:
            fixture = ListFixture(build(Path(name)))
        try:
            for ordinal, case in enumerate(tasks(split, fresh=fresh)):
                for key in (
                    ("caption", "dual") if ordinal % 2 == 0 else ("dual", "caption")
                ):
                    rows.append(score(fixture, readers[key], key, split, case))
                if len(rows) % 40 == 0:
                    print(f"Completed {len(rows) // 2} pairs", flush=True)
            fixture.write("F")
            head, *values = fixture.line().split()
            if head != "FONTS" or len(values) != 12:
                raise RuntimeError("Missing font evidence")
            fonts = {
                face: {"requested": int(values[i * 2]), "exact": int(values[i * 2 + 1])}
                for i, face in enumerate(FACES)
            }
            if sum(s["requested"] for s in fonts.values()) != len(rows):
                raise RuntimeError("Wrong font counts")
        finally:
            fixture.close()
    stats = {name: totals([r for r in rows if r["method"] == name]) for name in readers}
    for name, summary in stats.items():
        print(
            name, {k: summary[k] for k in ("positive", "negative", "repaint", "long")}
        )
    return {
        "renderer": "native Win32" if os.name == "nt" else "Wine",
        "split": split,
        "grid": grid,
        "fresh": fresh,
        "font_mapping": fonts,
        "paired": paired(rows),
        **stats,
        "failures": failures(stats["dual"]),
        "rows": rows,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["dev", "freeze", "test"])
    p.add_argument("report", type=Path, nargs="?")
    p.add_argument("--aggregate", action="store_true")
    p.add_argument(
        "--grid",
        action="store_true",
        help="Use pixel-aligned rows and the table number reader",
    )
    p.add_argument(
        "--fresh", action="store_true", help="Independent synthetic names and seeds"
    )
    args = p.parse_args()
    if args.fresh and args.mode != "test":
        p.error("Fresh lists are held out for test")
    hashes = lock()
    if args.mode == "freeze":
        with LOCK.open("x", encoding="utf8", newline="\n") as f:
            f.write(json.dumps(hashes, indent=2) + "\n")
        return
    if args.mode == "test" and json.loads(LOCK.read_bytes()) != hashes:
        raise RuntimeError("Frozen reader, weights or challenge changed")
    if not args.report or args.report.exists():
        p.error("Provide a new report path")
    result = run(args.mode, grid=args.grid, fresh=args.fresh)
    result["sha256"] = sha256(
        json.dumps(hashes, sort_keys=True).encode("ascii")
    ).hexdigest()
    result["trials_sha256"] = sha256(
        json.dumps(result["rows"], sort_keys=True).encode("ascii")
    ).hexdigest()
    if args.aggregate:
        del result["rows"]
    args.report.parent.mkdir(exist_ok=True, parents=True)
    with args.report.open("x", encoding="utf8") as f:
        f.write(json.dumps(result, indent=2) + "\n")
    if result["failures"]:
        raise SystemExit(", ".join(result["failures"]))


if __name__ == "__main__":
    main()
