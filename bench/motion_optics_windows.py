"""Exercise the Optics add-on under the embedded Windows interpreter.

Only the private GDI bitmap containing our own synthetic scene is saved.
The test drives its own window messages. It has no desktop capture or global input.
"""

from __future__ import annotations

import argparse
import ctypes as C
import json
import math
import os
import platform
import sys
import time
from ctypes import wintypes as W
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

ROOM = "Shiro-Optics"


def prepare(directory, wheels):
    from scripts import motion_periphery_zip as optics
    from scripts import package_windows as pack

    directory.mkdir(exist_ok=False)
    pkg = pack.Package(directory)
    for name, checksum in pack.RUNTIME.items():
        if name == "python.zip":

            def select(item):
                return item != "python312._pth"
        elif name.startswith(("numpy-", "opencv_python_headless-")):
            select = pack.wheel_file
        else:
            continue
        pkg.archive(wheels / name, "verified/" + name, checksum, "runtime/", select)
    pkg.write("runtime/python312._pth", pack.PTH)
    if any((directory / "runtime").rglob("opencv_videoio_ffmpeg*.dll")):
        raise RuntimeError("FFmpeg plugin present")
    bundle = optics.bundle()
    with ZipFile(BytesIO(bundle)) as z:
        for path in z.namelist():
            if not path.startswith(ROOM + "/"):
                raise ValueError("unexpected add-on path")
            pkg.write(path, z.read(path))
    print("Optics ZIP", len(bundle), optics.sha(bundle))


def snapshot(view, ui, path):
    import cv2
    import numpy as np

    w, h = view.SIZE
    g = ui.g
    g.GetDIBits.restype = C.c_int
    g.GetDIBits.argtypes = [
        W.HDC,
        W.HBITMAP,
        W.UINT,
        W.UINT,
        C.c_void_p,
        C.c_void_p,
        W.UINT,
    ]
    # Select the original bitmap back into this private DC for GetDIBits.
    image = np.zeros((h, w, 4), np.uint8)
    header = view.Bitmap(C.sizeof(view.Bitmap), w, -h, 1, 32, 0, 0, 0, 0, 0, 0)
    handle = g.SelectObject(ui.dc, ui.old)
    if handle != ui.surface:
        raise RuntimeError("Offscreen buffer unavailable")
    try:
        lines = g.GetDIBits(
            ui.dc, ui.surface, 0, h, image.ctypes.data, C.byref(header), 0
        )
    finally:
        g.SelectObject(ui.dc, ui.surface)
    if lines != h or int(image[80:480, :, :3].std()) < 12:
        raise ValueError("Unpainted fixture")
    ok, png = cv2.imencode(".png", image[:, :, :3])
    if not ok:
        raise OSError("Bitmap export failed")
    path.write_bytes(png.tobytes())


def make_movie(view, directory):
    import cv2

    path = directory / "personal-scene.avi"
    writer = cv2.VideoWriter(
        str(path), cv2.CAP_OPENCV_MJPEG, cv2.VideoWriter_fourcc(*"MJPG"), 20, (384, 216)
    )
    if not writer.isOpened():
        raise OSError("No local AVI writer")
    scene = view.Pursuit(view.Room(7120648, True), view.Sensor(view.HERE), "fused")
    try:
        for i in range(64):
            if i == 32:
                scene.select(1)
            rgb, _ = scene.tick()
            bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            writer.write(cv2.resize(bgr, (384, 216), interpolation=cv2.INTER_NEAREST))
    finally:
        writer.release()
    return path


def summary(values):
    seq = sorted(values)
    return {
        f"p{i}": round(seq[math.ceil(i * len(seq) / 100) - 1] * 1000, 3)
        for i in (50, 95, 100)
    }


def verify(directory):
    if sys.platform != "win32":
        raise ValueError("Windows required")
    sys.path.insert(0, str(directory / ROOM))
    import cv2
    import numpy as np
    import view

    if any(k in sys.modules for k in ("torch", "requests", "PIL", "tkinter")):
        raise RuntimeError("Unexpected dependencies")
    if cv2.getNumThreads() != 1:
        raise RuntimeError("Expected one OpenCV thread")
    result = {
        "python": platform.python_version(),
        "opencv": cv2.__version__,
        "numpy": np.__version__,
        "cpu": os.environ.get("OPTICS_CPU"),
        "room": {},
        "movie": {},
    }
    out = directory / "evidence"
    out.mkdir(exist_ok=True)

    def save():
        (out / "report.json").write_text(json.dumps(result, indent=2) + "\n", "utf-8")

    class Probe(view.App):
        def __init__(self, name):
            super().__init__()
            self.steps = []
            self.paints = []
            self.name = name
            self.errors = []
            self.invalid = 0
            self.cansee = 0
            self.closed = False
            self.start = time.perf_counter()
            self.first = None
            self.capture = False
            self.deadline = self.start + 60

        def step(self):
            before = time.perf_counter()
            count = self.counter
            super().step()
            after = time.perf_counter()
            if self.counter > count:
                if self.first is None:
                    self.first = before
                self.steps.append(after - before)
                if self.video:
                    self.cansee += int(self.last.valid)
                else:
                    i = self.room.index - 1
                    if i in (19, 65, 99, 23, 72) or i >= 135:
                        self.invalid += int(self.room.command.any())
                    else:
                        self.errors.append(float(self.room.error))

        def dispatch(self, h, msg, w, l):
            before = time.perf_counter()
            state = super().dispatch(h, msg, w, l)
            try:
                if msg == 15 and self.room is not None and self.ui.dc:
                    self.paints.append(time.perf_counter() - before)
                    if not self.capture and self.counter >= 39:
                        snapshot(view, self.ui, out / (self.name + ".png"))
                        self.capture = True
                if msg == 0x113:
                    if self.error or self.end or time.perf_counter() > self.deadline:
                        self.closed = True
                        self.ui.u.DestroyWindow(h)
                    elif self.paused:
                        # No application other than our synthetic fixture can
                        # receive this command even when the CI desktop is hidden.
                        self.key(32)
            except (
                ArithmeticError,
                ValueError,
                OSError,
                TypeError,
                RuntimeError,
                cv2.error,
                C.ArgumentError,
            ) as exc:
                self.error = repr(exc)
                self.ui.u.DestroyWindow(h)
            return state

        def collect(self):
            elapsed = time.perf_counter() - self.first
            if self.error or not self.end or not self.closed or not self.capture:
                raise RuntimeError(
                    self.name, self.error, self.counter, len(self.paints)
                )
            return {
                "frames": len(self.steps),
                "elapsed_ms": round(elapsed * 1000, 2),
                "frame_hz": round(len(self.steps) / elapsed, 2),
                "predict_and_render_ms": summary(self.steps),
                "gdi_ms": summary(self.paints),
                "over_50ms": sum(t > 0.05 for t in self.steps),
            }

    # WM_QUIT terminates the first event loop. A unique WNDCLASS is used for
    # each subsequent exercise, with no injected events on the host.
    for i, mode in enumerate(("smooth", "fused", "off", "movie", "unicode")):
        if mode == "movie":
            movie = make_movie(view, directory)
        if mode == "unicode":
            path = directory / "Ромбы на стене.avi"
            movie.replace(path)
            movie = path
        app = Probe(mode)
        app.mode = mode if mode in view.MODES else "smooth"
        viewing = mode in ("movie", "unicode")
        app.show(movie if viewing else None, f"ShiroOpticalTrial{i}")
        row = app.collect()
        if viewing:
            row.update(valid=app.cansee, decoder=app.video.backend)
            result["movie"][mode] = row
            save()
            if row["frames"] != 64 or row["valid"] < 42:
                raise ValueError("Failed AVI", mode, row)
        else:
            row.update(
                invalid_commands=app.invalid,
                mean_error=round(float(np.mean(app.errors)), 4),
                inside=app.solved,
            )
            result["room"][mode] = row
            save()
            if row["frames"] != 140 or app.invalid or len(app.errors) != 130:
                raise ValueError("Failed stop", mode, row)
        print(mode, row, flush=True)
    for mode in ("smooth", "fused"):
        row = result["room"][mode]
        if not (
            row["mean_error"] < 0.50 * result["room"]["off"]["mean_error"]
            and row["inside"] >= 78
            and row["predict_and_render_ms"]["p95"] < 50
        ):
            raise ValueError("Camera did not converge", mode, row)
    print("Optics OK")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--wheels", type=Path)
    a = p.parse_args()
    if a.wheels:
        prepare(a.folder, a.wheels)
    else:
        verify(a.folder.resolve())


if __name__ == "__main__":
    main()
