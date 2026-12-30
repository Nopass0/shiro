"""Play Russian commands against an independent Win32 test window.

The production API returns only a highlight. This harness alone converts
its center to a mouse message for one of its *own* test buttons. It scores
the state transition after the click, including wrong clicks and misses.
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import subprocess
import sys
import time
import zlib
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from bench.native_symbols_board import identity
from bench.native_symbols_data import QUESTIONS, items
from shira.camera import Camera
from shira.symbol import requested


def decode(frame):
    h, w = frame["h"], frame["w"]
    if not 250 <= h <= 700 or not 300 <= w <= 960:
        raise ValueError("Unexpected client dimensions")
    raw = zlib.decompress(base64.b64decode(frame["pixels"], validate=True))
    return np.ascontiguousarray(np.frombuffer(raw, np.uint8).reshape(h, w, 4)[:, :, :3])


def ask(camera, bgr, command, stream):
    rgb = base64.b64encode(bgr[:, :, ::-1].tobytes()).decode("ascii")
    req = {
        "op": "watch",
        "hint": True,
        "stream": stream,
        "target": command,
        "width": bgr.shape[1],
        "height": bgr.shape[0],
        "rgb": rgb,
    }
    begin = time.perf_counter_ns()
    result = camera.inspect(req)
    cost = round((time.perf_counter_ns() - begin) / 1e6, 3)
    if result["safe"] or result["unique"]:
        raise RuntimeError("Production advisory mode authorized an input")
    if not result["found"]:
        return None, result, cost
    if result["protected"] or not result["hint"] or result["source"] != "glyph":
        raise RuntimeError("Ineligible guess")
    left, top, right, bottom = result["bbox"]
    if not (0 <= left < right <= 1 and 0 <= top < bottom <= 1):
        raise RuntimeError("Invalid model geometry")
    return (
        (
            int((left + right) * 0.5 * bgr.shape[1]),
            int((top + bottom) * 0.5 * bgr.shape[0]),
        ),
        result,
        cost,
    )


def play(remote, camera, page, slot, sequence, out):
    cells, commands, size = items(page)
    name = commands[slot]
    command = QUESTIONS[name]
    if requested(command) != name:
        raise ValueError("Unsupported symbol")
    before = remote("start", page=page)
    frame = decode(before)
    start = time.perf_counter_ns()
    pos, result, ms = ask(camera, frame, command, sequence + 1)
    after = None
    stale = False
    if pos is not None:
        data = remote("click", x=pos[0], y=pos[1], digest=identity(before))
        stale = data["stale"]
        if not stale:
            after = decode(data["after"])
    elapsed = round((time.perf_counter_ns() - start) / 1e6, 3)
    end = remote("finish")
    n = cells.count(name)
    fired = pos is not None and not stale
    if len(end["events"]) != int(fired):
        raise ValueError("Missing click dispatch")
    chosen = end["selected"]
    index = end["events"][0] if fired else None
    if chosen != ([index] if index is not None else []):
        raise ValueError("Win32 checkmark disagrees with press")
    actual = cells[chosen[0]] if chosen else None
    if stale:
        verdict = "stale"
    elif not fired:
        verdict = "pass" if n != 1 else "skip"
    elif n != 1:
        verdict = "absent" if not n else "twin"
    else:
        verdict = "hit" if actual == name else "wrong"
    delta = int(np.any(frame != after, axis=2).sum()) if after is not None else 0
    record = {
        "id": sequence,
        "page": page,
        "slot": slot,
        "size": size,
        "label": name,
        "request": command,
        "targets": n,
        "point": pos,
        "score": result["confidence"],
        "protected": result["protected"],
        "pressed": actual,
        "index": index,
        "pixels_changed": delta,
        "status": verdict,
        "model_ms": ms,
        "action_ms": elapsed,
    }
    if (fired or slot == 0) and not cv2.imwrite(str(out / f"{page:03d}.png"), frame):
        raise OSError("Saving fixture frame")
    if after is not None and not cv2.imwrite(
        str(out / f"{sequence:04d}-after.png"), after
    ):
        raise OSError("Saving changed state")
    return record


def summary(rows):
    values = np.array([r["model_ms"] for r in rows])
    clicks = [r["action_ms"] for r in rows if r["point"] is not None]
    return {
        "n": len(rows),
        "states": dict(Counter(r["status"] for r in rows)),
        "ms_median_p95": [round(float(x), 3) for x in np.percentile(values, [50, 95])],
        "ms_to_click_median_p95": [
            round(float(x), 3) for x in np.percentile(clicks, [50, 95])
        ]
        if clicks
        else None,
        "protected": sum(r["protected"] for r in rows),
        "changed": sum(bool(r["pixels_changed"]) for r in rows),
    }


def engine(strokes):
    """Select either frozen encoder for this isolated experiment only."""
    from shira.symbol import SymbolPoint
    from shira.watch import Watch
    from shira.window_point import WindowPoint

    root = Path("models")
    camera = Camera(None, root)
    camera.watcher = Watch(root, camera.confirm)
    point = WindowPoint(root, ttl=2.0)
    point.symbols = SymbolPoint(
        root / "window_symbol.npz",
        point.glyphs,
        ttl=2.0,
        strokes=root / "window_strokes.onnx" if strokes else None,
    )
    camera.watcher.pointer = point
    return camera


def run(out, pages, offset=0, strokes=False):
    if os.name != "nt" or os.environ.get("SHIRO_SYMBOL_BOARD") != "yes":
        raise RuntimeError("Windows lab only")
    out.mkdir(exist_ok=True, parents=True)
    cv2.setNumThreads(1)
    camera = engine(strokes)
    rows = []
    with subprocess.Popen(
        [sys.executable, "-B", "-m", "bench.native_symbols_board"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
    ) as process:
        try:

            def remote(op, **payload):
                req = json.dumps({"op": op, **payload}).encode() + b"\n"
                process.stdin.write(req)
                process.stdin.flush()
                data = process.stdout.readline(8 << 20)
                if not data:
                    raise RuntimeError("Win32 fixture exited unexpectedly")
                return json.loads(data)

            # Deliberately stale result must leave all buttons unchanged.
            remote("start", page=0)
            if not remote("click", x=60, y=126, digest="0" * 64)["stale"]:
                raise ValueError("Accepted a stale click")
            if remote("finish") != {"events": [], "selected": []}:
                raise ValueError("State changed for a stale page")
            for page in range(offset, offset + pages):
                for slot in range(len(items(page)[1])):
                    rows.append(play(remote, camera, page, slot, len(rows), out))
                print(page, summary(rows), flush=True)
                (out / "trace.json").write_text(
                    json.dumps(rows, ensure_ascii=False, indent=2) + "\n",
                    encoding="utf-8",
                )
        finally:
            if process.poll() is None:
                process.stdin.close()
                try:
                    process.wait(3)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
    if process.returncode:
        raise RuntimeError("Fixture failed")
    report = {
        "all": summary(rows),
        "sizes": {
            s: summary([r for r in rows if r["size"] == s])
            for s in sorted({r["size"] for r in rows})
        },
        "stale_rejected": True,
        "start_page": offset,
        "encoder": "window_strokes.onnx" if strokes else "glyphs.onnx",
    }
    (out / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    if not report["all"]["changed"]:
        raise RuntimeError("No visible Win32 state changes")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("output", type=Path)
    ap.add_argument("--pages", type=int, choices=range(3, 61, 3), default=30)
    ap.add_argument("--offset", type=int, choices=(0, 96, 192), default=0)
    ap.add_argument("--strokes", action="store_true")
    a = ap.parse_args()
    run(a.output, a.pages, a.offset, a.strokes)
