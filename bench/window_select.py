"""Render fictional Win32 controls for two-language pixel selection tests.

Use `python -m bench.window_select examples --out <new folder>` on Windows
or in an isolated Wine prefix with MinGW gcc on PATH. Only private process
windows are rendered. This mode does not generate the evaluation split.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import tempfile

import cv2

from bench.window_dialog import ROOT, pages, run

PARTITIONS = (("train", 48), ("dev", 16))
RENDERERS = ("bench/window_select.c", "bench/window_win32.c")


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


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("examples",))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    target = args.out.resolve()
    target.mkdir(exist_ok=True, parents=True)
    if any(target.iterdir()):
        raise ValueError("Use an empty or new directory")
    export_training(target)
