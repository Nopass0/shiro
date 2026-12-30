"""Own-process Win32 toolbar, offline test only. No access to other windows."""

from __future__ import annotations

import ctypes as c
import hashlib
import json
import os
import sys

from bench import office_choices_window as win
from bench.native_symbols_data import APPLICATION, items


def installed(parent, font):
    g = c.WinDLL("gdi32", use_last_error=True)
    face = win.bind(g, "GetTextFaceW", c.c_int, c.c_void_p, c.c_int, c.c_wchar_p)
    indices = win.bind(
        g,
        "GetGlyphIndicesW",
        c.c_uint32,
        c.c_void_p,
        c.c_wchar_p,
        c.c_int,
        c.c_void_p,
        c.c_uint32,
    )
    hdc = win.require(win.get_dc(win.own(parent)))
    prior = None
    try:
        prior = win.require(win.select(hdc, font))
        buf = c.create_unicode_buffer(96)
        win.require(face(hdc, len(buf), buf))
        if buf.value != "Segoe MDL2 Assets":
            raise RuntimeError("Missing system typeface")
        sample = "".join(APPLICATION.values())
        ids = (c.c_ushort * len(sample))()
        if indices(hdc, sample, len(sample), ids, 1) != len(sample) or 65535 in ids:
            raise RuntimeError("Missing system glyph")
    finally:
        if prior:
            win.select(hdc, prior)
        win.release_dc(parent, hdc)


def identity(frame):
    return hashlib.sha256(frame["pixels"].encode("ascii")).hexdigest()


class Board(win.Panel):
    def open(self, page):
        self.close()
        self.mode = "steady"
        self.events = []
        self.tools = []
        cells, _, size = items(page)
        # Local tool window without foreground activation or desktop capture.
        self.window = win.own(
            win.create(
                0x08000080,
                "STATIC",
                "",
                0x80C00000,
                22,
                20,
                846,
                377,
                None,
                None,
                None,
                None,
            )
        )
        for face, height, weight in (
            ("Segoe UI", 24, 600),
            ("Segoe UI", 16, 400),
            ("Segoe MDL2 Assets", size, 400),
        ):
            self.fonts.append(
                win.require(
                    win.font(-height, 0, 0, 0, weight, 0, 0, 0, 1, 0, 0, 4, 0, face)
                )
            )
        installed(self.window, self.fonts[-1])

        def add(text, x, y, width, height, index):
            # Auto-checkbox with push button rendering. A real WM_LBUTTONUP
            # toggles the state, independently observed only after the decision.
            toggle = index == 2
            tool = win.own(
                win.create(
                    0,
                    "BUTTON" if toggle else "STATIC",
                    text,
                    0x50000000 | (0x1003 if toggle else 0),
                    x,
                    y,
                    width,
                    height,
                    self.window,
                    None,
                    None,
                    None,
                )
            )
            win.send(tool, 0x30, self.fonts[index], 1)
            if toggle:
                self.tools.append(tool)

        add("Быстрые действия", 30, 15, 550, 36, 0)
        add("Настройте панель инструментов для проекта", 31, 52, 690, 28, 1)
        for i, label in enumerate(cells):
            add(APPLICATION[label], 31 + i % 10 * 78, 94 + i // 10 * 71, 67, 59, 2)
        add("Локальный стенд    •    Выберите инструмент", 31, 314, 694, 24, 1)
        win.display(self.window, 4)
        self.frame()
        self.initial = self.frame()
        return self.initial

    def press(self, x, y, digest):
        if not self.window or self.events or type(x) is not int or type(y) is not int:
            raise ValueError("No active page")
        before = self.frame()
        if digest != identity(before) or digest != identity(self.initial):
            return {"stale": True}
        return {"stale": False, "after": self.click(x, y)}


def main():
    if os.name != "nt" or os.getenv("SHIRO_SYMBOL_BOARD") != "yes":
        raise RuntimeError("Isolated Windows toolbar test only")
    win.initialize()
    ui = Board()
    try:
        for line in sys.stdin.buffer:
            if len(line) > 256:
                raise ValueError("Packet limit")
            req = json.loads(line)
            op = req.pop("op")
            if op == "start":
                data = ui.open(**req)
            elif op == "click":
                data = ui.press(**req)
            elif op == "finish" and ui.window:
                data = ui.finish()
            elif op == "stop":
                break
            else:
                raise ValueError("Invalid test request")
            sys.stdout.write(json.dumps(data) + "\n")
            sys.stdout.flush()
    finally:
        ui.close()


if __name__ == "__main__":
    main()
