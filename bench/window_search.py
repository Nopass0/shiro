"""Additional transfer test on a separate family of bilingual search panels."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
from collections import Counter
from pathlib import Path

import cv2

from bench.window_dialog import MODELS, ROOT, THRESHOLD, pages, run
from bench.window_select import file_hash, require_freeze
from shira.window_locale import WindowLocale
from shira.window_select import WindowSelect

PAGES = 36
SCALES = (100, 125)
LOCK = ROOT / "reports/window-search-freeze.json"


def version():
    return {
        "pages": PAGES,
        "scales": list(SCALES),
        "threshold": THRESHOLD,
        "select": require_freeze(),
        "sha256": {
            name: file_hash(ROOT / name)
            for name in (
                "bench/window_search.c",
                "bench/window_search.py",
                "shira/window_locale.py",
            )
        },
    }


def build(folder):
    cc = shutil.which("x86_64-w64-mingw32-gcc") or (
        shutil.which("gcc") if os.name == "nt" else None
    )
    if not cc:
        raise RuntimeError("MinGW gcc is required")
    exe = folder / "search.exe"
    subprocess.run(
        [
            cc,
            "-std=c11",
            "-O2",
            "-Wall",
            "-Wextra",
            "-municode",
            "-finput-charset=UTF-8",
            str(ROOT / "bench/window_search.c"),
            "-lcomctl32",
            "-lgdi32",
            "-o",
            str(exe),
        ],
        check=True,
        timeout=80,
    )
    return exe


def requests(tasks):
    for role, queries in (
        (
            "edit-find",
            ("Покажи поле поиска", "Покажи поле «Что»", 'Click the "Find what" field'),
        ),
        (
            "edit-replace",
            (
                "Покажи поле замены",
                "Покажи поле «Чем»",
                'Click the "Replace with" field',
            ),
        ),
    ):
        target = next((t for t in tasks if t.kind == role), None)
        for query in queries:
            yield target, query, role


def summarize(rows):
    return {
        "n": len(rows),
        **{
            k: sum(int(row[k]) for row in rows)
            for k in ("point", "typed", "offered", "offered_typed")
        },
    }


def outcomes(exe, folder, split, count):
    run(exe, folder, split, count)
    engines = {"original": WindowSelect(MODELS), "locale": WindowLocale(MODELS)}
    negative = {label: Counter() for label in engines}
    positive = {label: [] for label in engines}
    attempts = []
    for original, tasks in pages(folder):
        page = tasks[0].page
        family = ("horizontal", "above", "reversed")[page // 12]
        language = ("en", "ru_short", "ru_long")[page % 3]
        for target in tasks:
            l, t, r, b = target.box
            attempts.append(
                ((target.page, target.index, (l + r) // 2, (t + b) // 2), None)
            )
        for scale in SCALES:
            frame = cv2.resize(original, None, fx=scale / 100, fy=scale / 100)
            for label, engine in engines.items():
                engine.clear()
                for target, query, role in requests(tasks):
                    if target is None:
                        hint = engine.suggest(frame, query)
                        neg = negative[label]
                        neg["n"] += 1
                        neg["offered"] += int(hint is not None)
                        if hint:
                            key = "unrelated" if tasks[0].kind == "empty" else "missing"
                            neg[key] += 1
                        continue
                    hint = engine.suggest(frame, query, threshold=0)
                    point = None
                    if hint:
                        point = tuple(
                            min(size - 1, int((p + 0.5) * size / scaled))
                            for p, size, scaled in zip(
                                hint.point,
                                original.shape[1::-1],
                                frame.shape[1::-1],
                                strict=True,
                            )
                        )
                    row = {
                        "layout": family,
                        "lang": language,
                        "role": role,
                        "scale": scale,
                        "point": target.contains(point),
                        "offered": bool(
                            hint and hint.confidence >= engine.base.scorer.threshold
                        ),
                        "typed": False,
                        "offered_typed": False,
                    }
                    positive[label].append(row)
                    if row["point"]:
                        attempts.append(((page, target.index, *point), row))
    run(exe, folder, split, count, [p for p, _ in attempts])
    entries = (folder / "events.tsv").read_text(encoding="ascii").splitlines()
    for (p, row), line in zip(attempts, entries, strict=True):
        page, index, focused, typed = map(int, line.split())
        if p[:2] != (page, index):
            raise RuntimeError("Different click sequence")
        if row is None:
            if not (focused == 1 and typed == 1):
                raise RuntimeError("Unable to validate a reference field")
        else:
            row["typed"] = focused == 1 and typed == 1
            row["offered_typed"] = row["offered"] and row["typed"]
    return {
        label: {
            "all": summarize(rows),
            "absent": dict(negative[label]),
            **{
                "by_" + key: {
                    str(v): summarize([row for row in rows if row[key] == v])
                    for v in sorted({row[key] for row in rows})
                }
                for key in ("layout", "lang", "role", "scale")
            },
        }
        for label, rows in positive.items()
    }


def evaluate():
    if version() != json.loads(LOCK.read_text(encoding="utf-8")):
        raise RuntimeError("Changed search benchmark or weights")
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        exe = build(folder)
        result = outcomes(exe, folder, "test", PAGES)
    return {
        "freeze": file_hash(LOCK),
        "panels": PAGES,
        "source": "self-rendered Win32 search panels",
        **result,
    }
