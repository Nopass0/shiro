"""Render fictional Win32 controls for two-language pixel selection tests.

Use `python -m bench.window_select examples --out <new folder>` on Windows
or in an isolated Wine prefix with MinGW gcc on PATH. Only private process
windows are rendered. This mode does not generate the evaluation split.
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
from dataclasses import asdict
from pathlib import Path

import cv2

from bench.window_dialog import MODELS, ROOT, THRESHOLD, locked, pages, run, stats
from shira.window_control import WindowControl
from shira.window_select import ROLES, WindowSelect

PARTITIONS = (("train", 48), ("dev", 16))
RENDERERS = ("bench/window_select.c", "bench/window_win32.c")


def instruction(kind, label, alternate=0):
    ru = any("А" <= c <= "я" for c in label)
    templates = {
        "select": (
            ("Покажи стрелку списка «{}»", "Раскрой список «{}»"),
            ('Click the "{}" dropdown arrow', 'Show the "{}" drop-down'),
        ),
        "check": (
            ("Покажи флажок «{}»", "Поставь галочку «{}»"),
            ('Click the "{}" checkbox', 'Locate the check box "{}"'),
        ),
        "radio": (
            ("Покажи переключатель «{}»", "Выбери радиокнопку «{}»"),
            ('Click the "{}" radio button', 'Select radio button "{}"'),
        ),
    }
    return templates[kind][0 if ru else 1][alternate % 2].format(label)


def distractors(targets, split):
    ru = any("А" <= c <= "я" for c in targets[-1].label)
    missing = {
        "dev": ("Расписание", "Schedule"),
        "test": ("Договор", "Contract"),
    }[split][0 if ru else 1]
    # Same caption, wrong role. An ordinary edit has no dropdown arrow.
    for source, other in (
        ("negative", "select"),
        ("check", "radio"),
        ("radio", "check"),
    ):
        item = next(t for t in targets if t.kind == source)
        yield instruction(other, item.label)
    for kind in ("select", "check", "radio"):
        yield instruction(kind, missing)


def file_hash(path):
    contents = path.read_bytes()
    if path.suffix in {".json", ".py", ".c"}:
        contents = contents.replace(b"\r\n", b"\n")
    return hashlib.sha256(contents).hexdigest()


def fixture_id():
    return {name: file_hash(ROOT / name) for name in RENDERERS}


def compile_fixture(root):
    cc = shutil.which("x86_64-w64-mingw32-gcc") or (
        shutil.which("gcc") if os.name == "nt" else None
    )
    if not cc:
        raise RuntimeError("Install x86_64-w64-mingw32-gcc (MinGW on Windows)")
    exe = root / "choices.exe"
    subprocess.run(
        [
            cc,
            "-std=c11",
            "-O2",
            "-Wall",
            "-Wextra",
            "-municode",
            "-finput-charset=UTF-8",
            str(ROOT / RENDERERS[0]),
            "-lcomctl32",
            "-lgdi32",
            "-o",
            str(exe),
        ],
        check=True,
        timeout=100,
    )
    return exe


def export_training(out):
    """Do not run any recognizer or include holdout data in training exports."""
    data = {
        "version": 1,
        "os": platform.system(),
        "build": platform.version(),
        "renderer": "Windows" if os.name == "nt" else "Wine",
        "fixture": fixture_id(),
        "splits": {},
    }
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        exe = compile_fixture(root)
        for split, n in PARTITIONS:
            run(exe, root, split, n)
            records = []
            for image, targets in pages(root):
                page = targets[0].page
                if page != len(records) or len(targets) != 10:
                    raise RuntimeError("Unexpected panel or control count")
                path = out / f"{split}{page:03}.png"
                cv2.imencode(".png", image)[1].tofile(path)
                records.append(
                    {
                        "page": page,
                        "sha256": file_hash(path),
                        "controls": [asdict(t) for t in targets],
                    }
                )
            if len(records) != n:
                raise RuntimeError("Incomplete rendering")
            data["splits"][split] = records
            print(split, n, "forms", n * 9, "targets", n, "distractors")
    (out / "training.json").write_text(
        json.dumps(data, indent=2) + "\n", encoding="utf-8"
    )


N_PAGES = 24
SCALES = (100, 125)
LOCK = ROOT / "reports/window-select-freeze.json"


def signature():
    names = (
        *RENDERERS,
        "bench/window_select.py",
        "bench/window_select_train.py",
        "shira/window_select.py",
        "models/window_select.npz",
        "data/window-select/nt/training.json",
        "data/window-select/wine/training.json",
    )
    return {
        "control": locked(),
        "sha256": {n: file_hash(ROOT / n) for n in names},
        "threshold": THRESHOLD,
        "pages": N_PAGES,
        "scales_percent": list(SCALES),
    }


def require_freeze():
    if signature() != json.loads(LOCK.read_text(encoding="utf-8")):
        raise ValueError("Changed choice fixture or model")
    return file_hash(LOCK)


def summarize(rows):
    return {
        "n": len(rows),
        **{
            key: sum(int(row[key]) for row in rows)
            for key in ("inside", "passed", "offered", "offered_passed")
        },
    }


def check_results(report):
    errors = []
    for kind in ROLES:
        result = report["select"]["by_role"][kind]
        if result["n"] != N_PAGES * len(SCALES) * 3:
            errors.append(f"{kind} count")
        if result["offered_passed"] * 4 < result["n"] * 3:
            errors.append(f"{kind} coverage")
        if result["offered_passed"] * 20 < result["offered"] * 19:
            errors.append(f"{kind} precision")
    neg = report["select"]["absent"]
    if neg["n"] != N_PAGES * len(SCALES) * 6 or neg["offered"] * 50 > neg["n"]:
        errors.append("false positives")
    if errors:
        raise SystemExit("Selection checks failed: " + ", ".join(errors))


def evaluate(out):
    freeze = require_freeze()
    report = {
        "platform": platform.system(),
        "build": platform.version(),
        "renderer": "Windows" if os.name == "nt" else "Wine",
        "freeze": freeze,
        "pages": N_PAGES,
        "scales_percent": list(SCALES),
        "threshold": THRESHOLD,
        "capture": "PrintWindow on own Win32 controls",
        "events": "local messages only, points inside expected child, state verified",
    }
    engines = {"control": WindowControl(MODELS), "select": WindowSelect(MODELS)}
    times = {key: defaultdict(list) for key in engines}
    absent = {key: {"n": 0, "offered": 0} for key in engines}
    rows = []
    replay = []
    with tempfile.TemporaryDirectory() as folder:
        work = Path(folder)
        exe = compile_fixture(work)
        run(exe, work, "test", N_PAGES)
        for image, items in pages(work):
            tasks = [t for t in items if t.kind in ROLES]
            if len(tasks) != 9 or len(items) != 10:
                raise ValueError("Incorrect panel layout")
            # Internal fixture reference points are never supplied to the ranker.
            for t in tasks:
                l, y, r, b = t.box
                replay.append(((t.page, t.index, (l + r) // 2, (y + b) // 2), None))
            for scale in SCALES:
                frame = cv2.resize(image, None, fx=scale / 100, fy=scale / 100)
                for name, engine in engines.items():
                    engine.clear()
                    if abs(engine.base.scorer.threshold - THRESHOLD) > 1e-6:
                        raise ValueError("Threshold changed")
                    for j, t in enumerate(tasks):
                        query = instruction(t.kind, t.label, t.page + t.index)
                        start = time.perf_counter_ns()
                        hint = engine.suggest(frame, query, threshold=0)
                        times[name]["repeated" if j else "first"].append(
                            (time.perf_counter_ns() - start) * 1e-6
                        )
                        point = None
                        if hint:
                            point = tuple(
                                min(src - 1, int((p + 0.5) * src / view))
                                for p, src, view in zip(
                                    hint.point,
                                    image.shape[1::-1],
                                    frame.shape[1::-1],
                                    strict=True,
                                )
                            )
                        row = {
                            "model": name,
                            "kind": t.kind,
                            "lang": "ru"
                            if any("А" <= c <= "я" for c in t.label)
                            else "en",
                            "scale": scale,
                            "inside": t.contains(point),
                            "offered": bool(
                                hint and hint.confidence >= engine.base.scorer.threshold
                            ),
                            "passed": False,
                            "offered_passed": False,
                        }
                        rows.append(row)
                        if row["inside"]:
                            replay.append(((t.page, t.index, *point), row))
                    for q in distractors(items, "test"):
                        absent[name]["n"] += 1
                        absent[name]["offered"] += int(
                            engine.suggest(frame, q) is not None
                        )
        run(exe, work, "test", N_PAGES, [p for p, _ in replay])
        events = (work / "events.tsv").read_text(encoding="ascii").splitlines()
        # A page and target can be measured more than once. Match the full stream.
        for line, (point, row) in zip(events, replay, strict=True):
            page, index, ok, _ = map(int, line.split())
            if point[:2] != (page, index) or ok not in (0, 1):
                raise RuntimeError("Bad event order")
            if row is None:
                if not ok:
                    raise RuntimeError(
                        f"Control self-test failed on page {page}, target {index}"
                    )
            else:
                row["passed"] = bool(ok)
                row["offered_passed"] = bool(ok and row["offered"])
    report["reference_controls"] = sum(row is None for _, row in replay)
    for name in engines:
        subset = [r for r in rows if r["model"] == name]
        report[name] = {
            "all": summarize(subset),
            **{
                "by_" + key: {
                    str(v): summarize([r for r in subset if r[key] == v])
                    for v in sorted({r[key] for r in subset})
                }
                for key in ("kind", "lang", "scale")
            },
            "latency_ms": stats(times[name]),
            "absent": absent[name],
        }
        report[name]["by_role"] = report[name].pop("by_kind")
        print(name, report[name]["all"], report[name]["absent"])
    (out / "report.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    check_results(report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("examples", "native", "wine"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    target = args.out.resolve()
    target.mkdir(exist_ok=True, parents=True)
    if any(target.iterdir()):
        raise ValueError("Use an empty or new directory")
    if args.mode == "examples":
        export_training(target)
    else:
        if (args.mode == "native") != (os.name == "nt"):
            raise ValueError("Choose native on Windows and wine elsewhere")
        evaluate(target)
