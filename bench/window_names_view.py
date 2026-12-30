"""Move one exact document between folders on seven private Win32 views.

Only the current client image and the user's search label reach Camera.
Hit tests compare the hint against the private control after each response.
No clicks, UI automation APIs, desktop capture or user files are involved.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import shutil
import subprocess
import tempfile
import time
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from bench.window_list import ROOT, ListFixture
from shira.camera import Camera
from shira.window_names import _Batches

STEPS = ("initial", "moved", "duplicate", "digit", "word", "restored", "away")
POSITIVE = {"initial", "moved", "restored"}
LOCK = ROOT / "reports/window-names-cache-freeze.json"
SOURCES = (
    "bench/window_names_view.py",
    "bench/window_names_view.c",
    "bench/window_list.py",
    "bench/window_list.c",
    "bench/window_win32.c",
    "shira/watch.py",
    "shira/camera.py",
    "shira/ground.py",
    "shira/memory.py",
    "shira/skills.py",
    "shira/window_names.py",
    "shira/window_names_read.py",
    "shira/window_row.py",
    "shira/window_numbers.py",
    "shira/window_units.py",
    "shira/window_list.py",
    "shira/quick_ocr.py",
    "shira/printnet.py",
    "shira/read_target.py",
    "models/window_numbers.onnx",
    "models/window_names.onnx",
    "models/window_table.onnx",
    "models/window_caption.onnx",
    "models/display.onnx",
    "models/read_target.npz",
)


def signature():
    out = {}
    for name in SOURCES:
        data = (ROOT / name).read_bytes()
        if name.endswith((".c", ".py")):
            data = data.replace(b"\r\n", b"\n")
        out[name] = hashlib.sha256(data).hexdigest()
    return out


def build(folder):
    cc = shutil.which("x86_64-w64-mingw32-gcc")
    if not cc and os.name == "nt":
        cc = shutil.which("gcc")
    if not cc:
        raise RuntimeError("MinGW x64 compiler required")
    exe = folder / "view.exe"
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
            str(ROOT / "bench/window_names_view.c"),
            "-lcomctl32",
            "-lgdi32",
            "-o",
            str(exe),
        ],
        check=True,
        timeout=90,
    )
    return exe


def inspect(pair, frame, task, stream, reverse):
    h, w = frame.shape[:2]
    # Same lossless transport used when every pixel is neutral.
    mono = bool(
        np.array_equal(frame[:, :, 0], frame[:, :, 1])
        and np.array_equal(frame[:, :, 0], frame[:, :, 2])
    )
    if mono:
        data = {"gray": base64.b64encode(frame[:, :, 0].tobytes()).decode("ascii")}
    else:
        data = {
            "rgb": base64.b64encode(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)).decode(
                "ascii"
            )
        }
    packet = {
        "op": "watch",
        "hint": True,
        "target": f"На форме строка «{task}»",
        "width": w,
        "height": h,
        "stream": stream,
        **data,
    }
    result, times = paired(pair, packet, reverse)
    if result["safe"] or result["unique"] or "action" in result:
        raise RuntimeError("Unexpected action permission")
    box = None
    if result["found"]:
        if (
            not result["hint"]
            or result["protected"]
            or result["source"] != "list-row"
            or result["label"] != task
        ):
            raise RuntimeError("Incorrect response type")
        box = [round(f * n) for f, n in zip(result["bbox"], (w, h, w, h), strict=True)]
        x, y, r, b = box
        if not 0 <= x < r <= w or not 0 <= y < b <= h:
            raise RuntimeError("Invalid hint")
    return box, times, result["protected"], mono


def uncached(self, key, gray, boxes, cancel, method, *args, **kwargs):
    """Bypass only the new OCR memoization. Keep all previous Watch caches."""
    return method(gray, boxes, *args, **kwargs)


def paired(pair, packet, reverse):
    readings = {}
    times = {}
    for name in ("memo", "baseline") if reverse else ("baseline", "memo"):
        call = _Batches._run if name == "memo" else uncached
        with patch.object(_Batches, "_run", call):
            start = time.perf_counter_ns()
            readings[name] = pair[name].inspect(packet)
            times[name] = round((time.perf_counter_ns() - start) / 1e6, 2)
    if json.dumps(readings["memo"], sort_keys=True) != json.dumps(
        readings["baseline"], sort_keys=True
    ):
        raise RuntimeError("Changing the OCR cache altered the output")
    return readings["memo"], times


def series(viewer, camera, split, i, folder):
    task, frame = viewer.begin(split, i, 84, 3)
    history = []
    for j, step in enumerate(STEPS):
        if j:
            viewer.write("U")
            frame = viewer.image()
        box, times, protected, mono = inspect(
            camera, frame, task, i + 1, bool((i + j) % 2)
        )
        x, y = (-1, -1) if not box else ((box[0] + box[2]) // 2, (box[1] + box[3]) // 2)
        viewer.write(f"G {x} {y}")
        tag, grade = viewer.line().split()
        expected = (
            {"correct", "missed", "wrong"} if step in POSITIVE else {"absent", "wrong"}
        )
        if (
            tag != "RESULT"
            or grade not in expected
            or (box is not None) != (grade in ("correct", "wrong"))
        ):
            raise RuntimeError("Malformed private test response")
        record = {
            "step": step,
            "grade": grade,
            "ms": times["memo"],
            "baseline_ms": times["baseline"],
            "box": box,
            "protected": protected,
            "mono": mono,
        }
        if folder and i in (0, 1, 6, 7, 12, 13):
            png = f"view-{i:02}-{j}.png"
            ok, encoded = cv2.imencode(".png", frame, [cv2.IMWRITE_PNG_COMPRESSION, 7])
            if not ok or len(encoded) > 350000:
                raise RuntimeError("Image exceeds the evidence budget")
            (folder / png).write_bytes(encoded.tobytes())
            record.update(
                task=task, png=png, sha256=hashlib.sha256(encoded).hexdigest()
            )
        history.append(record)
    if viewer.resolve(None) != "skip":
        raise RuntimeError("Unexpected dispatch")
    return history


def summary(runs):
    events = [x for run in runs for x in run]

    def count(events):
        c = Counter(x["grade"] for x in events)
        return {k: c[k] for k in ("correct", "missed", "absent", "wrong")}

    def summary_time(records):
        t = [x["ms"] for x in records]
        return {
            key: round(float(np.percentile(t, p)), 2)
            for key, p in (("p50_ms", 50), ("p95_ms", 95))
        }

    def timing(records):
        out = {}
        for key in ("ms", "baseline_ms"):
            times = [e[key] for e in records]
            out[key] = [round(float(v), 2) for v in np.percentile(times, [50, 95])]
        return out

    groups = {"all": events, "changed": [e for e in events if e["step"] != "initial"]}
    groups.update({step: [e for e in events if e["step"] == step] for step in STEPS})
    return {
        **count(events),
        "timing_p50_p95": {key: timing(group) for key, group in groups.items()},
        "n": len(events),
        "complete": sum(
            all(e["grade"] in ("correct", "absent") for e in run) for run in runs
        ),
        "series": len(runs),
        "protected": sum(x["protected"] for x in events),
        "monochrome": sum(x["mono"] for x in events),
        **summary_time(events),
        "by_step": {
            step: count([e for e in events if e["step"] == step]) for step in STEPS
        },
        "by_language": {
            lang: count([e for run in runs[i::2] for e in run])
            for i, lang in enumerate(("ru", "en"))
        },
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("freeze", "dev", "test"))
    p.add_argument("output", type=Path, nargs="?")
    p.add_argument(
        "--samples",
        action="store_true",
        help="Include a fixed set of 42 private synthetic frames",
    )
    args = p.parse_args()
    stamp = signature()
    if args.mode == "freeze":
        with LOCK.open("x", encoding="utf8", newline="\n") as f:
            f.write(json.dumps(stamp, indent=2) + "\n")
        return
    if args.mode == "test" and stamp != json.loads(LOCK.read_bytes()):
        p.error("Reader, weights or protocol changed")
    if not args.output:
        p.error("Output directory is required")
    args.output.mkdir(parents=True, exist_ok=False)
    cv2.setNumThreads(1)
    camera = {k: Camera(None, ROOT / "models") for k in ("baseline", "memo")}
    runs = []
    with tempfile.TemporaryDirectory(prefix="ShiroDocumentView") as tmp:
        viewer = ListFixture(build(Path(tmp)))
        try:
            for i in range(24):
                runs.append(
                    series(
                        viewer,
                        camera,
                        args.mode,
                        i,
                        args.output if args.samples else None,
                    )
                )
                totals = summary(runs)
                report = {
                    "renderer": "Windows" if os.name == "nt" else "Wine",
                    "split": args.mode,
                    "sha256": hashlib.sha256(
                        json.dumps(stamp, sort_keys=True).encode("ascii")
                    ).hexdigest(),
                    "results": totals,
                    "runs": runs,
                }
                (args.output / "report.json").write_text(
                    json.dumps(report, ensure_ascii=False, indent=2) + "\n", "utf8"
                )
                print(i + 1, dict(Counter(x["grade"] for x in runs[-1])), flush=True)
        finally:
            viewer.close()
    print(totals)
    if totals["wrong"] or totals["complete"] < 12 or totals["absent"] != 96:
        raise SystemExit("Incorrect hint or fewer than half complete routes")


if __name__ == "__main__":
    main()
