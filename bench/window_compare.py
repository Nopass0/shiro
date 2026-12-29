"""Cross-check three fields in private Win32 lists and verify the terminal click.

The fixture accepts only fixed local requests. Neither it nor the Python harness
uses global input. Each visual challenge gets exactly one terminal grading reply,
after all queries, coordinates and the selection decision have been committed.
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import platform
import shutil
import subprocess
import tempfile
import time
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path

import cv2
import numpy as np

from bench.window_list import ListFixture, millis, selected
from shira.camera import Camera
from shira.window_list import Selection, signature

ROOT = Path(__file__).resolve().parents[1]
LOCK = ROOT / "reports/window-compare-3-freeze.json"
# The third holdout keeps languages, scales and trial counts. The first
# two control series occupy 0..95 and 208..303 on the test branch.
OFFSET = 320
SOURCES = (
    "bench/window_compare.py",
    "bench/window_compare.c",
    "bench/window_win32.c",
    "bench/window_list.py",
    "shira/window_row.py",
    "shira/window_list.py",
    "shira/window_compare.py",
    "shira/window_paper.py",
    "shira/window_numbers.py",
    "shira/window_units.py",
    "shira/quick_ocr.py",
    "shira/printnet.py",
    "shira/read_target.py",
    "shira/watch.py",
    "shira/memory.py",
    "shira/skills.py",
    "shira/ground.py",
    "shira/language.py",
    "shira/camera.py",
    "shira/ocr.py",
    "models/display.onnx",
    "models/window_caption.onnx",
    "models/window_table.onnx",
    "models/window_id.onnx",
    "models/window_lens.onnx",
    "models/window_numbers.onnx",
    "models/read_target.npz",
    ".local/models/det.onnx",
    ".local/models/rec.onnx",
    ".local/models/dict.txt",
)
CASES = (
    "matching",
    "day",
    "cent",
    "both",
    "digit",
    "duplicate",
    "duplicate_different_day",
    "currency",
    "minus",
    "missing_date",
    "repaint",
    "extra_digit",
    "extra_amount_digit",
    "missing_total",
)


def lock():
    output = {}
    for name in SOURCES:
        raw = (ROOT / name).read_bytes()
        if name.endswith((".py", ".c")):
            raw = raw.replace(b"\r\n", b"\n")
        output[name] = sha256(raw).hexdigest()
    return output


def compile_fixture(folder):
    cc = shutil.which("x86_64-w64-mingw32-gcc")
    if cc is None and os.name == "nt":
        cc = shutil.which("gcc")
    if not cc:
        raise RuntimeError("MinGW x64 compiler required")
    output = folder / "compare.exe"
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
            str(ROOT / "bench/window_compare.c"),
            "-lcomctl32",
            "-lgdi32",
            "-o",
            str(output),
        ],
        check=True,
        timeout=90,
    )
    return output


def tasks(test):
    # Stages alter column order, font and both date and amount formatting.
    # The request is held constant for the same fictional document.
    for i in range(24 if test else 12):
        for stage in range(3):
            yield i, stage, 0, 16
    for i in range(12 if test else 6):
        for kind in range(1, len(CASES)):
            if kind != 10:
                yield 32 + i, (i + kind) % 3, kind, 16
    for i in range(18 if test else 9):
        yield 60 + i, i % 3, 10, 16
    for i in range(6 if test else 3):
        for stage in range(3):
            yield 90 + i, stage, 0, (91 if test else 58) + i * 5


def request(cam, image, stream, prompt, choose=False):
    begin = time.perf_counter_ns()
    h, w = image.shape[:2]
    packet = {
        "op": "watch",
        "stream": stream,
        "hint": True,
        "target": prompt,
        "width": w,
        "height": h,
        "rgb": base64.b64encode(cv2.cvtColor(image, cv2.COLOR_BGR2RGB)).decode("ascii"),
    }
    if choose:
        packet["choose_row"] = True
    result = cam.inspect(packet)
    if result.get("action") or (not choose and result["safe"]):
        raise RuntimeError("Unexpected action, including during a preview")
    return result, millis(begin)


def proposal(frame, result):
    h, w = frame.shape[:2]
    boxes = []
    coords = []
    for part in [result["bbox"], *result["fields"]]:
        left, top, right, bottom = (
            round(v * scale) for v, scale in zip(part, (w, h, w, h), strict=True)
        )
        if not 0 <= left < right <= w or not 0 <= top < bottom <= h:
            raise RuntimeError("Out-of-frame evidence")
        boxes.append((left, top, right, bottom))
        coords.extend([(left + right) // 2, (top + bottom) // 2])
    if len(coords) != 6:
        raise RuntimeError("Three fields required")
    return Selection(*coords[:2], boxes[0], signature(frame)), coords


def terminal(viewer, answer, choose):
    # Synthetic fixture, one attempt. The C process verifies the list HWND
    # and repaints before dispatch, then records the selected index and NM_CLICK.
    if answer is None:
        return False, viewer.resolve(None), False
    frame = viewer.current
    point, coords = proposal(frame, answer)
    if not point.current(viewer.current):
        raise RuntimeError("Image changed before terminal decision")
    viewer.write("V " + " ".join(map(str, [int(choose), *coords])))
    viewer.active = False
    proof = viewer.line()
    result = viewer.line()
    if proof not in ("PROOF match", "PROOF wrong") or result not in (
        "RESULT skip",
        "RESULT clicked",
        "RESULT stale",
        "RESULT wrong",
        "RESULT miss",
    ):
        raise RuntimeError("Invalid terminal reply")
    if choose != (result != "RESULT skip"):
        raise RuntimeError("Unexpected dispatch")
    highlight = choose and selected(frame, viewer.image(), point)
    return proof == "PROOF match", result[7:], highlight and result == "RESULT clicked"


def read(task, ordinal, test, viewer, camera, baseline):
    i, stage, kind, n = task
    if viewer.active:
        raise RuntimeError("Unfinished former session")
    viewer.active = True
    viewer.write(f"N {int(test)} {i} {n} {kind} {stage}")
    label = viewer.line()
    if not label.startswith("LABEL "):
        raise RuntimeError("Expected request")
    goal = label[6:]
    key = goal.split(" | ")[0]
    prompt = f"На форме сверка «{goal}»"
    image = viewer.image()
    stream = 2 * ordinal + 1
    wheels = 0
    wall = []
    while True:
        preview, ms = request(camera, image, stream, prompt)
        wall.append(ms)
        if preview["found"] or preview["protected"] or n == 16 or wheels >= 30:
            break
        # Same modest downward wheel motion regardless of index, mode or goal.
        # No edge, index or row height is supplied by the fixture.
        viewer.write("W -3")
        new_frame = viewer.image()
        wheels += 1
        if np.array_equal(image, new_frame):
            break
        image = new_frame
    valid = (
        preview["found"]
        and preview["source"] == "paper-compare"
        and preview["label"] == goal
    )
    if valid != preview["found"]:
        raise RuntimeError("Unexpected preview")
    choose, elapsed = False, None
    if valid:
        # Simulate explicit opt-in followed by an independent complete packet.
        # A new stream cannot reuse the preview's OCR cache.
        result, elapsed = request(camera, image, stream + 1, prompt, True)
        choose = (
            result["found"]
            and result["safe"]
            and result["unique"]
            and not result["protected"]
            and result["confidence"] >= 0.90
            and result["source"] == "verified-row"
            and result["reference"] == goal
            and result["label"] == key
            and result["bbox"] == preview["bbox"]
            and result["fields"] == preview["fields"]
        )
    # The pre-existing identifier-only reader is an ablation for prompts
    # containing two more constraints. It can never select anything here.
    simple = None
    if n == 16 and kind != 10:
        old, _ = request(baseline, image, stream, f"На форме строка «{key}»")
        simple = old["found"]
    verified, status, highlight = terminal(viewer, preview if valid else None, choose)
    outcome = (
        "correct"
        if verified
        else "wrong"
        if valid
        else "protected"
        if preview["protected"]
        else preview.get("discrepancy", "other")
    )
    return {
        "example": i,
        "stage": stage,
        "family": "long" if n > 16 else CASES[kind],
        "language": "en" if i % 2 else "ru",
        "rows": n,
        "scale": 125 if i // 2 % 2 else 100,
        "id_only": simple,
        "outcome": outcome,
        "preview": bool(valid),
        "verified": verified,
        "chosen": bool(choose),
        "status": status,
        "highlight": highlight,
        "wheels": wheels,
        "previews": wall,
        "ms": elapsed,
    }


def durations(values):
    if not values:
        return None
    return {
        "n": len(values),
        "median": round(float(np.median(values)), 2),
        "p95": round(float(np.percentile(values, 95)), 2),
    }


def summary(rows):
    visible = [r for r in rows if r["family"] in ("matching", "long")]
    negatives = [r for r in rows if r["family"] not in ("matching", "long", "repaint")]
    stale = [r for r in rows if r["family"] == "repaint"]
    groups = defaultdict(list)
    for row in visible:
        groups[row["example"]].append(row)

    def count(items):
        return {
            "n": len(items),
            "previews": sum(r["verified"] for r in items),
            "wrong_previews": sum(r["outcome"] == "wrong" for r in items),
            "selected": sum(r["status"] == "clicked" for r in items),
            "visual": sum(r["highlight"] for r in items),
            "wrong": sum(r["status"] in ("wrong", "miss") for r in items),
            "refused": sum(not r["chosen"] for r in items),
            "stale": sum(r["status"] == "stale" for r in items),
            "id_only_previews": sum(bool(r["id_only"]) for r in items),
            "reasons": dict(Counter(r["outcome"] for r in items)),
        }

    return {
        "n": len(rows),
        "positives": count(visible),
        "negative": count(negatives),
        "repaint": count(stale),
        "families": {
            case: count([r for r in rows if r["family"] == case])
            for case in (*CASES, "long")
        },
        "language": {
            lang: count([r for r in visible if r["language"] == lang])
            for lang in ("ru", "en")
        },
        "scale": {
            str(scale): count([r for r in visible if r["scale"] == scale])
            for scale in (100, 125)
        },
        "episodes": {
            "n": len(groups),
            "all_three_previews": sum(
                len(v) == 3 and all(r["verified"] for r in v) for v in groups.values()
            ),
            "all_three_clicks": sum(
                len(v) == 3 and all(r["status"] == "clicked" for r in v)
                for v in groups.values()
            ),
        },
        "wheels": sum(r["wheels"] for r in visible),
        "max_rows": max(r["rows"] for r in visible),
        "ms": {
            "preview": durations([t for r in rows for t in r["previews"]]),
            "confirmation": durations([r["ms"] for r in rows if r["ms"] is not None]),
            "long_preview_sum": durations(
                [sum(r["previews"]) for r in rows if r["family"] == "long"]
            ),
        },
    }


def failures(result):
    pos, neg, stale = result["positives"], result["negative"], result["repaint"]
    return [
        caption
        for caption, reject in [
            ("incorrect evidence", any(v["wrong_previews"] for v in (pos, neg, stale))),
            (
                "incorrect click",
                any(v["wrong"] for v in (pos, neg, stale))
                or neg["selected"]
                or stale["selected"],
            ),
            ("unexpected selection", neg["refused"] != neg["n"]),
            ("missing visual confirmation", pos["selected"] != pos["visual"]),
            (
                "missed repaint",
                not stale["stale"] or stale["stale"] + stale["refused"] != stale["n"],
            ),
            (
                "insufficient coverage",
                pos["previews"] * 2 < pos["n"] or pos["selected"] * 4 < pos["n"],
            ),
            ("no complete episode", not result["episodes"]["all_three_clicks"]),
            (
                "no long success",
                not result["families"]["long"]["selected"] or not result["wheels"],
            ),
        ]
        if reject
    ]


def series(testing, offset):
    cv2.setNumThreads(1)
    camera = Camera(ROOT / ".local/models", ROOT / "models")
    baseline = Camera(ROOT / ".local/models", ROOT / "models")
    rows = []
    with tempfile.TemporaryDirectory(prefix="ShiroCompare-") as dest:
        fixture = ListFixture(compile_fixture(Path(dest)))
        try:
            for i, (n, stage, kind, length) in enumerate(tasks(testing)):
                task = (n + offset, stage, kind, length)
                rows.append(read(task, i, testing, fixture, camera, baseline))
                if len(rows) % 20 == 0:
                    print(f"Completed {len(rows)} fictional forms", flush=True)
        finally:
            fixture.close()
    results = summary(rows)
    for key in ("positives", "negative", "repaint", "episodes", "ms"):
        print(key, results[key])
    return {
        "offset": offset,
        "results": results,
        "failures": failures(results),
        "trials": rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["dev", "test", "freeze"])
    parser.add_argument("report", type=Path, nargs="?")
    ns = parser.parse_args()
    data = lock()
    if ns.mode == "freeze":
        with LOCK.open("x", encoding="utf8", newline="\n") as out:
            out.write(json.dumps(data, indent=2) + "\n")
        return
    if ns.report is None or ns.report.exists():
        parser.error("Provide a new report path")
    testing = ns.mode == "test"
    if testing and json.loads(LOCK.read_text(encoding="utf8")) != data:
        raise RuntimeError("Frozen sources, OCR models or challenge changed")
    report = {
        "protocol": "window-compare-3",
        "split": ns.mode,
        "os": platform.system(),
        "renderer": "native Win32" if os.name == "nt" else "Wine",
        "sha256": sha256(json.dumps(data, sort_keys=True).encode("ascii")).hexdigest(),
    }
    print("New challenge" if testing else "Development forms", flush=True)
    report.update(series(testing, OFFSET if testing else 0))
    if testing:
        # Use new reader objects and a new process for the replay. No traces
        # of the original evaluation are loaded. Both series use the same gate.
        print("Replay of the second challenge", flush=True)
        report["replay"] = series(True, 208)
    ns.report.parent.mkdir(exist_ok=True, parents=True)
    with ns.report.open("x", encoding="utf8") as out:
        out.write(json.dumps(report, indent=2) + "\n")
    rejected = list(report["failures"])
    if testing:
        rejected.extend("replay: " + x for x in report["replay"]["failures"])
    if rejected:
        raise SystemExit(", ".join(rejected))


if __name__ == "__main__":
    main()
