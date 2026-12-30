"""Единственный ввод для Win32 — дочернему desk.c по двум анонимным каналам."""

from __future__ import annotations

import os
import shutil
import subprocess
import threading
from contextlib import contextmanager
from pathlib import Path

import cv2
import numpy as np

from .command import Halt, check

HEIGHT, WIDTH = 636, 916
FRAME = HEIGHT * WIDTH * 4
LOST, SLIP, STUCK, TAMPER, TWIN = 1, 2, 4, 8, 16


class PrivateWindow:
    def __init__(self, process):
        self._process = process
        self._done = False
        self._deadline = False

    def kill(self):
        self._deadline = True
        if self._process.poll() is None:
            self._process.kill()

    def send(self, request):
        raw = (request + "\n").encode("ascii")
        check(0 < len(raw) <= 2048 and not self._done, "command")
        try:
            self._process.stdin.write(raw)
            self._process.stdin.flush()
        except OSError as exc:
            raise Halt("pipe_closed") from exc

    def _read(self):
        raw = self._process.stdout.read(FRAME)
        check(not self._deadline, "timeout")
        if len(raw) != FRAME:
            raise Halt(f"pipe_{self._process.wait(timeout=5)}")
        return cv2.cvtColor(
            np.frombuffer(raw, np.uint8).reshape(HEIGHT, WIDTH, 4), cv2.COLOR_BGRA2BGR
        )

    def frame(self):
        self.send("frame")
        return self._read()

    def move(self, what, points):
        check(what in ("mark", "click", "drag"), "move")
        check(len(points) == (1 if what == "click" else 2), "points")
        check(
            all(0 < x < WIDTH - 1 and 0 < y < HEIGHT - 1 for x, y in points), "outside"
        )
        self.send(what + " " + " ".join(f"{x} {y}" for x, y in points))
        during = self._read() if what == "drag" else None
        return during, self._read()

    def done(self):
        self.send("done")
        raw = self._process.stdout.read(256)
        check(self._process.wait(timeout=5) == 0 and 0 < len(raw) < 256, "report")
        self._done = True
        result = []
        for line in raw.decode("ascii").splitlines():
            n, k = map(int, line.split())
            check(1000 <= n <= 9999 and k in (0, 1, 2), "outcome")
            result.append((n, k))
        return result


@contextmanager
def open_window(exe, seed, bits, rows, *, timeout=90):
    """Запуск только специально собранного стенда. Раскладка недоступна агенту."""
    exe = Path(exe).resolve(strict=True)
    check(exe.is_file() and exe.name.lower() == "dispatch.exe", "native_path")
    check(0 <= seed <= 10**9 and 0 <= bits <= 31 and 0 < len(rows) <= 24, "window_init")
    program = [str(exe)]
    if os.name != "nt":
        wine = shutil.which("wine")
        # Разработка только на явно выбранном Wine-сеансе.
        check(
            wine and os.environ.get("DISPLAY") and os.environ.get("WINEPREFIX"), "wine"
        )
        program.insert(0, wine)
    with subprocess.Popen(
        program,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    ) as proc:
        window = PrivateWindow(proc)
        timer = threading.Timer(timeout, window.kill)
        timer.daemon = True
        timer.start()
        try:
            window.send(
                f"init {seed} {bits} {len(rows)}\n"
                + "\n".join(f"{n} {e} {a}" for n, e, a in rows)
            )
            yield window
        finally:
            if proc.poll() is None:
                # Остановке не должно помешать заблокированное чтение кадра.
                proc.kill()
            proc.wait(timeout=8)
            timer.cancel()
