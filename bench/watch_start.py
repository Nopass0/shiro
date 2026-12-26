"""One fresh local process. Time synthetic watch requests on the camera thread.

Run each mode in a fresh interpreter from the application root, with BLAS
threads limited by the caller. No physical device, display, audio or profile.
"""

from __future__ import annotations

import argparse
import base64
import json
import queue
import runpy
import time
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["cold", "prepared", "split", "overlap"])
    mode = parser.parse_args().mode
    base = Path("base") if Path("base").is_dir() else Path(".local/models")
    models = Path("models")
    chart = runpy.run_path("tests/watch/charts.py")["chart"]
    frames = [base64.b64encode(chart(n)).decode("ascii") for n in (16, 17, 18)]
    events = queue.Queue()
    result = {"mode": mode}
    seq = 1 << 63
    since = time.perf_counter()

    def mark(stage):
        nonlocal since
        now = time.perf_counter()
        result[stage] = round((now - since) * 1000, 2)
        since = now

    from shira.camera import CameraLink
    from shira.worker import Local

    mark("application_import_ms")
    app = Local(base, models, Path("gguf"), None, lambda *args, **kwargs: None)
    link = CameraLink(base, models, events.put)
    mark("application_state_ms")

    def receive(kind, number):
        event = events.get(timeout=30)
        assert event.get("op") == kind and event["seq"] == number
        assert not event.get("error")
        return event

    try:
        if mode == "split":
            import cv2  # noqa: F401

            mark("opencv_import_ms")
            from shira.ocr import OCR
            from shira.panel import Panel  # noqa: F401
            from shira.watch import Watch

            mark("watch_import_ms")
            link.reader.watcher = Watch(models, link.reader.confirm)
            mark("watch_model_ms")
            link.reader.reader = OCR(base, threads=1)
            mark("ocr_load_ms")
        if mode in ("prepared", "overlap"):
            link.submit({"cmd": "camera", "op": "prepare_watch", "seq": 1 << 62})
            if mode == "prepared":
                receive("prepare_watch", 1 << 62)
                mark("prepare_ms")
        for stage, index in (("first", 0), ("same", 0), ("shift", 1), ("next", 2)):
            seq += 1
            link.submit(
                {
                    "cmd": "camera",
                    "op": "watch",
                    "seq": seq,
                    "stream": 1,
                    "width": 560,
                    "height": 368,
                    "target": "Каталог",
                    "repeat": True,
                    "rgb": frames[index],
                }
            )
            event = receive("watch", seq)
            assert (
                event["safe"]
                and event["unique"]
                and event["label"].casefold() == "каталог"
            )
            x0, y0, x1, y1 = event["bbox"]
            assert abs(280 * (x0 + x1) - 146 - 268 * (index % 2)) < 30
            assert abs(184 * (y0 + y1) - 134 - 132 * (index // 2)) < 20
            mark(stage + "_ms")
        print(json.dumps(result))
    finally:
        link.close()
        app.close()


if __name__ == "__main__":
    main()
