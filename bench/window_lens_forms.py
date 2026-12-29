"""Build an offline Win32 image set. Print only our own synthetic window."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import shutil
import subprocess
import tempfile
from collections import Counter
from dataclasses import asdict
from pathlib import Path

import cv2

from bench.window_dialog import ROOT, pages, run

N = 4


def build(root):
    cc = shutil.which("x86_64-w64-mingw32-gcc")
    if cc is None and os.name == "nt":
        cc = shutil.which("gcc")
    if cc is None:
        raise RuntimeError("Install a MinGW gcc targeting Windows")
    exe = root / "board.exe"
    subprocess.run(
        [
            cc,
            "-O2",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-municode",
            "-std=c11",
            "-finput-charset=UTF-8",
            str(ROOT / "bench/window_lens.c"),
            "-o",
            str(exe),
            "-lcomctl32",
            "-lgdi32",
        ],
        check=True,
        timeout=100,
    )
    return exe


def render(out):
    cv2.setNumThreads(1)
    out.mkdir(parents=True)
    frames = {}
    for split in ("dev", "test"):
        with tempfile.TemporaryDirectory() as work:
            temp = Path(work)
            run(build(temp), temp, split, N)
            for i, (image, tasks) in enumerate(pages(temp)):
                labels = Counter(t.label for t in tasks)
                if (
                    not i == tasks[0].page
                    or len(tasks) != 12
                    or len(labels) != 11
                    or max(labels.values()) != 2
                ):
                    raise ValueError("Unexpected task count")
                filename = f"{split}-{i}.png"
                ok, vector = cv2.imencode(".png", image)
                if not ok:
                    raise ValueError("PNG error")
                data = vector.tobytes()
                (out / filename).write_bytes(data)
                frames[filename] = {
                    "sha256": hashlib.sha256(data).hexdigest(),
                    "controls": [asdict(t) for t in tasks],
                }
    if len(frames) != 2 * N:
        raise ValueError("Incomplete image set")
    result = {
        "platform": "Windows" if os.name == "nt" else "Wine",
        "version": platform.version() if os.name == "nt" else None,
        "source": {
            name: hashlib.sha256(
                (ROOT / name).read_bytes().replace(b"\r\n", b"\n")
            ).hexdigest()
            for name in ("bench/window_lens.c", "bench/window_win32.c")
        },
        "frames": frames,
    }
    (out / "forms.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", "utf8"
    )
    print(result["platform"], len(frames), "fictional forms verified")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True, help="New output directory")
    render(ap.parse_args().out)
