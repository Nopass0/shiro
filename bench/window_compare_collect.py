"""Export only generated Win32 ListView development pixels and cell annotations."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import cv2

from bench.window_list import ListFixture

ROOT = Path(__file__).resolve().parents[1]
LIMIT = 26_000_000


def examples():
    for i in range(120, 144):
        for stage in range(3):
            yield i, 16, 0, stage
    for i in range(170, 178):
        for stage in range(3):
            yield i, 36, 0, stage
    for i in range(200, 206):
        for kind in range(1, 14):
            if kind != 10:
                yield i, 16, kind, (i + kind) % 3


def compile_dev(folder):
    compiler = shutil.which("x86_64-w64-mingw32-gcc")
    if not compiler and os.name == "nt":
        compiler = shutil.which("gcc")
    if not compiler:
        raise RuntimeError("MinGW x64 compiler required")
    dest = folder / "columns.exe"
    subprocess.run(
        [
            compiler,
            "-std=c11",
            "-O2",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-DUNICODE",
            "-finput-charset=UTF-8",
            str(ROOT / "bench/window_compare_collect.c"),
            "-lcomctl32",
            "-lgdi32",
            "-o",
            str(dest),
        ],
        timeout=90,
        check=True,
    )
    return dest


def get(viewer, task, name):
    i, n, kind, stage = task
    viewer.write(f"D {i} {n} {kind} {stage}")
    caption = viewer.line()
    if not caption.startswith("LABEL "):
        raise ValueError("Missing fictional record")
    frame = viewer.image()
    tag, pos, *mapping = viewer.line().split()
    row, order = int(pos), list(map(int, mapping))
    if (
        tag != "SAMPLE"
        or not 0 <= row < n
        or len(order) != 3
        or len(set(order)) != 3
        or not set(order) <= set(range(4))
    ):
        raise ValueError("Missing development annotations")
    table = []
    for line in range(-1, n):
        cells = []
        for index in range(4):
            label, num, col, left, top, right, bottom, text = viewer.line().split(
                " ", 7
            )
            l, t, r, b = map(int, [left, top, right, bottom])
            if not (
                label == "CELL"
                and int(num) == line
                and int(col) == index
                and -2048 <= l < r <= 2048
                and -2048 <= t < b <= 2048
                and len(text) <= 63
            ):
                raise ValueError(f"Unexpected development cell at {i},{line},{index}")
            cells.append([l, t, r, b, text])
        table.append(cells)
    if viewer.line() != "END":
        raise ValueError("Unexpected output")
    if not kind and table[row + 1][order[0]][4] != caption[6:].split(" | ")[0]:
        raise ValueError("Development row does not match")
    ok, png = cv2.imencode(".png", frame, [cv2.IMWRITE_PNG_COMPRESSION, 7])
    if not ok:
        raise RuntimeError("PNG encoder unavailable")
    return {
        "name": name,
        "sha256": hashlib.sha256(png).hexdigest(),
        "fixture": task,
        "goal": caption[6:],
        "row": row,
        "columns": order,
        "headers": table[0],
        "cells": table[1:],
    }, png.tobytes()


def collect(output):
    cv2.setNumThreads(1)
    output.mkdir(parents=True, exist_ok=False)
    samples = []
    used = 0
    with tempfile.TemporaryDirectory(prefix="ShiroCompareDev-") as folder:
        viewer = ListFixture(compile_dev(Path(folder)))
        try:
            for j, task in enumerate(examples()):
                name = f"example-{j:03}.png"
                metadata, blob = get(viewer, task, name)
                if used + len(blob) > LIMIT - 1_000_000:
                    break
                used += len(blob)
                samples.append(metadata)
                with (output / name).open("xb") as out:
                    out.write(blob)
        finally:
            viewer.close()
    manifest = json.dumps(
        {"synthetic": True, "partition": "dev", "samples": samples},
        separators=(",", ":"),
        ensure_ascii=False,
    ).encode("utf8")
    used += len(manifest)
    if used > LIMIT or len(samples) < 72:
        raise RuntimeError("Development cache limit")
    with (output / "manifest.json").open("xb") as out:
        out.write(manifest)
    print(f"Saved {len(samples)} fictional development windows, {used} bytes")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    collect(parser.parse_args().output)
