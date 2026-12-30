"""Offline readout and synthetic scene. Never sends actions to other processes."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import ctypes as C
import json
import math
import time
from ctypes import wintypes as W

import cv2
from load import Movie
from sensor import HERE, KEYS, Frame, Sensor
from stage import Pursuit, Room

SIZE = (1024, 682)
BG = 0x0D1428
CARD = 0x172642
TIP = 0x9DB4D3
LIGHT = 0xEEF3FF
AQUA = 0x67EFDF
PINK = 0xFF83BE
AMBER = 0xFFBC79
VOID = 0x091125
HEAD = "Ши́ро   ·   Движение"
MODES = {
    "smooth": "По двум центрам",
    "fused": "Метка + сеть",
    "measure": "Сеть + центр",
    "off": "Без управления",
}
KEY_HINTS = ("Нет измерения", "Нет прогноза")
CALL = (
    C.WINFUNCTYPE(C.c_ssize_t, W.HWND, W.UINT, W.WPARAM, W.LPARAM)
    if sys.platform == "win32"
    else None
)


class WindowClass(C.Structure):
    _fields_ = [
        ("style", W.UINT),
        ("fn", C.c_void_p),
        ("extra", C.c_int),
        ("wnd", C.c_int),
        ("instance", W.HANDLE),
        ("icon", W.HANDLE),
        ("cursor", W.HANDLE),
        ("brush", W.HANDLE),
        ("menu", W.LPCWSTR),
        ("name", W.LPCWSTR),
    ]


class Bitmap(C.Structure):
    _fields_ = [
        ("size", W.DWORD),
        ("width", W.LONG),
        ("height", W.LONG),
        ("planes", W.WORD),
        ("bits", W.WORD),
        ("compression", W.DWORD),
        ("bytes", W.DWORD),
        ("x", W.LONG),
        ("y", W.LONG),
        ("used", W.DWORD),
        ("important", W.DWORD),
    ]


class Paint(C.Structure):
    _fields_ = [
        ("dc", W.HDC),
        ("erase", W.BOOL),
        ("area", W.RECT),
        ("restore", W.BOOL),
        ("update", W.BOOL),
        ("internal", C.c_byte * 32),
    ]


def bgr(c):
    return ((c & 255) << 16) | (c & 0xFF00) | (c >> 16)


def apis():
    u = C.windll.user32
    g = C.windll.gdi32
    k = C.windll.kernel32
    s = C.windll.shell32
    handle = C.c_void_p
    i = C.c_int
    wide = W.LPCWSTR
    for lib, key, ret, args in [
        (k, "GetModuleHandleW", handle, [wide]),
        (
            u,
            "CreateWindowExW",
            handle,
            [W.DWORD, wide, wide, W.DWORD, i, i, i, i, handle, handle, handle, handle],
        ),
        (u, "LoadCursorW", handle, [handle, handle]),
        (u, "DefWindowProcW", C.c_ssize_t, [handle, W.UINT, W.WPARAM, W.LPARAM]),
        (u, "BeginPaint", handle, [handle, handle]),
        (u, "EndPaint", W.BOOL, [handle, handle]),
        (u, "FillRect", i, [handle, handle, handle]),
        (u, "RegisterClassW", W.WORD, [handle]),
        (u, "SetTimer", C.c_size_t, [handle, C.c_size_t, W.UINT, handle]),
        (u, "KillTimer", W.BOOL, [handle, C.c_size_t]),
        (u, "DestroyWindow", W.BOOL, [handle]),
        (u, "InvalidateRect", W.BOOL, [handle, handle, W.BOOL]),
        (u, "GetClientRect", W.BOOL, [handle, handle]),
        (u, "ShowWindow", W.BOOL, [handle, i]),
        (u, "GetMessageW", W.BOOL, [handle, handle, W.UINT, W.UINT]),
        (u, "DispatchMessageW", C.c_ssize_t, [handle]),
        (u, "TranslateMessage", W.BOOL, [handle]),
        (u, "DrawTextW", i, [handle, wide, i, handle, W.UINT]),
        (g, "CreateCompatibleDC", handle, [handle]),
        (g, "CreateCompatibleBitmap", handle, [handle, i, i]),
        (g, "CreateFontW", handle, [i] * 13 + [wide]),
        (g, "CreateSolidBrush", handle, [W.DWORD]),
        (g, "SelectObject", handle, [handle, handle]),
        (g, "DeleteObject", W.BOOL, [handle]),
        (g, "DeleteDC", W.BOOL, [handle]),
        (g, "SetBkMode", i, [handle, i]),
        (g, "SetTextColor", W.DWORD, [handle, W.DWORD]),
        (g, "SetStretchBltMode", i, [handle, i]),
        (g, "StretchDIBits", i, [handle] + [i] * 8 + [handle, handle, W.UINT, W.DWORD]),
        (g, "BitBlt", W.BOOL, [handle, i, i, i, i, handle, i, i, W.DWORD]),
        (g, "StretchBlt", W.BOOL, [handle, i, i, i, i, handle, i, i, i, i, W.DWORD]),
        (s, "DragAcceptFiles", None, [handle, W.BOOL]),
        (s, "DragFinish", None, [handle]),
        (s, "DragQueryFileW", W.UINT, [handle, W.UINT, W.LPWSTR, W.UINT]),
    ]:
        f = getattr(lib, key)
        f.argtypes = args
        f.restype = ret
    return u, g, k, s


class UI:
    def __init__(self):
        self.u, self.g, self.k, self.shell = apis()
        self.fonts = {}
        self.pens = {}
        self.dc = self.old = self.surface = None

    def start(self, window):
        self.h = window
        self.shell.DragAcceptFiles(window, True)
        self.u.SetTimer(window, 1, 15, None)

    def clear(self):
        if self.dc:
            self.g.SelectObject(self.dc, self.old)
            self.g.DeleteObject(self.surface)
            self.g.DeleteDC(self.dc)
            self.dc = None
        for handle in list(self.fonts.values()) + list(self.pens.values()):
            self.g.DeleteObject(handle)
        self.fonts.clear()
        self.pens.clear()

    def rect(self, x, y, w, h, c):
        if c not in self.pens:
            self.pens[c] = self.g.CreateSolidBrush(bgr(c))
        self.u.FillRect(self.dc, C.byref(W.RECT(x, y, x + w, y + h)), self.pens[c])

    def text(
        self, x, y, text, size=19, color=LIGHT, width=960, bold=False, right=False
    ):
        key = size, bold
        if key not in self.fonts:
            self.fonts[key] = self.g.CreateFontW(
                -size, 0, 0, 0, 640 if bold else 420, 0, 0, 0, 1, 0, 0, 5, 0, "Segoe UI"
            )
        old = self.g.SelectObject(self.dc, self.fonts[key])
        self.g.SetTextColor(self.dc, bgr(color))
        r = W.RECT(x, y, x + width, y + size + 8)
        self.u.DrawTextW(
            self.dc, text, -1, C.byref(r), 0x800 | 0x8000 | 0x20 | (2 if right else 0)
        )
        self.g.SelectObject(self.dc, old)

    def picture(self, pic):
        h, w, _ = pic.shape
        if (w * 3) % 4:
            pic = cv2.resize(
                pic, (max(4, (w // 4) * 4), h), interpolation=cv2.INTER_AREA
            )
            w = pic.shape[1]
        s = min(960 / w, 432 / h)
        dx, dy = round(w * s), round(h * s)
        x, y = (1024 - dx) // 2, 70 + (432 - dy) // 2
        info = Bitmap(C.sizeof(Bitmap), w, -h, 1, 24, 0, 0, 0, 0, 0, 0)
        self.g.StretchDIBits(
            self.dc,
            x,
            y,
            dx,
            dy,
            0,
            0,
            w,
            h,
            pic.ctypes.data,
            C.byref(info),
            0,
            0xCC0020,
        )

    def cards(self, f):
        for i, guess in enumerate((f.actual, f.forecast)):
            x = 32 + 488 * i
            shade = (AQUA, AMBER)[i]
            self.rect(x, 515, 472, 92, CARD)
            self.rect(x, 515, 4, 92, shade)
            self.text(
                x + 18,
                525,
                ("Измерение по паре кадров", "Прогноз следующего шага")[i],
                18,
                shade,
                425,
                True,
            )
            label = " · ".join(k for j, k in enumerate(KEYS) if (1 << j) & guess.keys)
            if not f.valid:
                label = KEY_HINTS[i]
            elif not label:
                label = "Без клавиш"
            if guess.turn is None:
                angle = "—"
            else:
                arc = math.degrees(math.atan2(guess.turn[1], guess.turn[0]))
                angle = (
                    "вправо",
                    "вниз-вправо",
                    "вниз",
                    "вниз-влево",
                    "влево",
                    "вверх-влево",
                    "вверх",
                    "вверх-вправо",
                )[round(arc / 45) % 8]
            self.text(x + 18, 557, label, 21, LIGHT, 263, True)
            self.text(x + 270, 559, angle, 19, LIGHT, 185, False, True)

    def paint(self, h, app):
        p = Paint()
        front = self.u.BeginPaint(h, C.byref(p))
        try:
            if not self.dc:
                self.dc = self.g.CreateCompatibleDC(front)
                self.surface = self.g.CreateCompatibleBitmap(front, *SIZE)
                self.old = self.g.SelectObject(self.dc, self.surface)
                self.g.SetBkMode(self.dc, 1)
                self.g.SetStretchBltMode(self.dc, 3)
            self.rect(0, 0, *SIZE, BG)
            self.rect(32, 70, 960, 432, VOID)
            self.text(
                32,
                19,
                "ШИ́РО    /    " + ("ЗАПИСЬ" if app.video else "ТРЕНАЖЁР 3D"),
                21,
                AQUA,
                380,
                True,
            )
            self.text(423, 19, app.top(), 21, LIGHT, 565, True, True)
            if app.bgr is not None:
                self.picture(app.bgr)
            if not app.video:
                x = 512
                y = 286
                for z, c in ((3, BG), (1, LIGHT)):
                    self.rect(x - 9, y - z, 19, 2 * z + 1, c)
                    self.rect(x - z, y - 9, 2 * z + 1, 19, c)
                self.rect(140, 83, 744, 34, BG)
                self.text(156, 87, app.caption(), 17, LIGHT, 700)
            self.cards(app.last)
            self.text(32, 616, app.status(), 17, AMBER if app.error else TIP, 955)
            self.text(
                32,
                647,
                "Пробел   Пауза     •     N   Шаг     •     R   Повтор     •     B   Стенд     •     Перетащи сюда видео     •     Esc   Выход",
                16,
                TIP,
                965,
            )
            rect = W.RECT()
            self.u.GetClientRect(h, C.byref(rect))
            self.g.SetStretchBltMode(front, 3)
            self.g.StretchBlt(
                front, 0, 0, rect.right, rect.bottom, self.dc, 0, 0, *SIZE, 0xCC0020
            )
        finally:
            self.u.EndPaint(h, C.byref(p))


class App:
    def __init__(self):
        self.ui = UI()
        self.sensor = Sensor(HERE)
        self.video = None
        self.last = Frame()
        self.error = ""
        self.end = False
        self.paused = False
        self.counter = 0
        self.solved = 0
        self.rate = 0.05
        self.due = 0
        self.bgr = None
        self.mode = "smooth"
        self.seed = 740031
        self.room = None
        self.manual = False

    def load(self, file=None):
        if self.video is not None:
            self.video.close()
        self.video = None
        self.paused = False
        self.end = False
        self.error = ""
        self.sensor.reset()
        self.manual = False
        self.last = Frame()
        self.bgr = None
        self.due = time.monotonic()
        self.solved = 0
        self.counter = 0
        self.room = Pursuit(Room(self.seed, True), self.sensor, self.mode)
        self.rate = 0.05
        if file:
            try:
                self.video = Movie(file)
                self.rate = self.video.interval
            except ValueError as exc:
                self.error = str(exc)
            except (OSError, cv2.error):
                self.error = "Не удалось открыть локальное видео."
        self.step()

    def top(self):
        label = (
            "Конец"
            if self.end
            else (
                "Пауза" if self.paused else "Просмотр" if self.video else "В движении"
            )
        )
        if self.video:
            return f"{label}   •   {self.counter}   •   {self.video.fps:.1f} кадр/с"
        return f"{MODES[self.mode]}    •    {label}    •    {self.counter} / 140"

    def caption(self):
        goal = "розовая" if not self.room.goal else "голубая"
        err = (
            f"{self.room.error:.1f} пкс"
            if self.room.visible is not None
            else "Нет цели"
        )
        mode = "вручную" if self.manual else "авто"
        return f"{goal.capitalize()}   •   {err}    |    1 / 2   Цель ({mode})      0   Авто     M   Способ     C   Карта"

    def status(self):
        if self.error:
            return self.error
        if not self.video:
            x, y = self.room.command
            state = f"{x:+.2f}°  {y:+.2f}°" if self.room.enabled else "стоп"
            return f"Команда камеры   {state}    •    В центре {self.solved} кадр.    •    Клавиши оценочные    •    Карта {self.seed}"
        hint = {
            "repeat": "Повтор кадра",
            "cut": "Смена вида",
            "qualities": "Мало деталей",
            "start": "Первый кадр",
            "ok": "Оценка движения",
        }[self.last.reason]
        return f"{hint}    •    {self.video.backend}    •    Расчёт на {1 / self.rate:.1f} Гц    •    Предположения о клавишах и повороте"

    def close(self):
        if self.video:
            self.video.close()
        self.sensor.reset()
        self.bgr = None

    def step(self):
        if self.end:
            return
        started = time.monotonic()
        if self.video:
            bgr = self.video.next()
            if bgr is None:
                self.paused = self.end = True
                return
            rgb = cv2.cvtColor(
                cv2.resize(bgr, (128, 72), interpolation=cv2.INTER_AREA),
                cv2.COLOR_BGR2RGB,
            )
            self.last = self.sensor.update(rgb)
            self.bgr = bgr
        else:
            i = self.room.index
            if not self.manual and i in (36, 78, 110):
                self.room.select(1 - self.room.goal)
            if i == 135:
                self.room.stop()
            rgb, self.last = self.room.tick(
                self.room.goal if i in (19, 65, 99) else -1,
                self.room.goal if i in (23, 72) else -1,
            )
            self.solved += int(
                self.room.visible is not None
                and self.room.error < 2
                and self.room.enabled
            )
            self.bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            if self.room.index == 140:
                self.paused = True
                self.end = True
        self.counter += 1
        # Keep a stable media clock on ordinary timer jitter. If a frame is
        # missed, reanchor instead of catching up in an unbounded burst.
        self.due = (
            self.due + self.rate
            if started <= self.due + self.rate
            else started + self.rate
        )

    def key(self, key):
        if key == 32:
            if self.end:
                self.load(self.video.path if self.video else None)
            else:
                self.paused = not self.paused
                self.due = time.monotonic() + self.rate
        elif key == ord("N"):
            self.paused = True
            self.step()
        elif key == ord("B"):
            self.load()
        elif key == ord("R"):
            self.load(self.video.path if self.video else None)
        elif not self.video:
            if key == ord("M"):
                methods = list(MODES)
                self.mode = methods[(methods.index(self.mode) + 1) % len(methods)]
                self.load()
            elif key == ord("C"):
                self.seed += 1
                self.load()
            elif key in (48, 49, 50):
                if self.end:
                    self.load()
                self.manual = key != 48
                if self.manual:
                    self.room.select(key - 49)

    def dispatch(self, h, msg, w, l):
        u = self.ui.u
        try:
            if msg == 0x14:
                return 1
            if msg == 0xF:
                if self.room is not None:
                    self.ui.paint(h, self)
                else:
                    return u.DefWindowProcW(h, msg, w, l)
                return 0
            if msg == 0x113:
                if self.paused or self.end or time.monotonic() < self.due:
                    return 0
                self.step()
            elif msg == 0x100:
                if w == 27:
                    u.DestroyWindow(h)
                    return 0
                if l & (1 << 30):
                    return 0
                self.key(w)
            elif msg == 0x233:
                buf = C.create_unicode_buffer(32768)
                try:
                    count = self.ui.shell.DragQueryFileW(w, 0, buf, len(buf))
                    if 0 < count < len(buf):
                        self.load(buf.value)
                finally:
                    self.ui.shell.DragFinish(w)
            elif msg == 2:
                u.KillTimer(h, 1)
                self.close()
                self.ui.clear()
                u.PostQuitMessage(0)
                return 0
            elif msg == 8:
                self.paused = True
            else:
                return u.DefWindowProcW(h, msg, w, l)
        except (
            OSError,
            ValueError,
            IndexError,
            TypeError,
            RuntimeError,
            MemoryError,
            KeyError,
            OverflowError,
            cv2.error,
            C.ArgumentError,
        ) as exc:
            self.paused = True
            self.error = f"Обработка остановлена. {type(exc).__name__}"
            if msg == 0xF:
                print(type(exc).__name__, file=sys.stderr)
                u.DestroyWindow(h)
                return 0
        u.InvalidateRect(h, None, False)
        return 0

    def show(self, file=None, class_name="ShiroOpticalRoom"):
        self.load(file)
        u = self.ui.u
        instance = self.ui.k.GetModuleHandleW(None)
        proc = CALL(self.dispatch)
        klass = WindowClass(
            3,
            C.cast(proc, C.c_void_p),
            0,
            0,
            instance,
            None,
            u.LoadCursorW(None, 32512),
            None,
            None,
            class_name,
        )
        if not u.RegisterClassW(C.byref(klass)):
            raise RuntimeError("Не удалось создать класс")
        w, h = SIZE
        width = u.GetSystemMetrics(0)
        height = u.GetSystemMetrics(1)
        fit = min(1.0, (width - 36) / w, (height - 106) / h)
        fw, fh = round(w * fit) + 16, round(h * fit) + 40
        handle = u.CreateWindowExW(
            0,
            klass.name,
            HEAD,
            0xCA0000,
            (width - fw) // 2,
            (height - fh) // 2,
            fw,
            fh,
            None,
            None,
            instance,
            None,
        )
        if not handle:
            raise RuntimeError("Не удалось открыть окно")
        self.ui.start(handle)
        u.ShowWindow(handle, 5)
        m = W.MSG()
        while u.GetMessageW(C.byref(m), None, 0, 0) > 0:
            u.TranslateMessage(C.byref(m))
            u.DispatchMessageW(C.byref(m))


def check(path=None):
    s = Sensor(HERE)
    r = Pursuit(Room(3703028, False), s, "fused")
    count = 0
    for i in range(60):
        if i == 35:
            r.select(1)
        r.tick(blocked=r.goal if i == 19 else -1)
        if i == 19 and r.command.any():
            raise ValueError("Поворот на пустой цели")
        count += int(r.error < 2)
    if count < 20:
        raise ValueError("Стенд не прошёл проверку")
    print("3D", count, 60, "OK")
    if path is not None:
        s.reset()
        m = Movie(path)
        report = {
            "backend": m.backend,
            "frames": 0,
            "valid": 0,
            "measured_turn": 0,
            "forecast_turn": 0,
            "measured_keys": 0,
            "forecast_keys": 0,
        }
        timings = []
        try:
            while report["frames"] < 180:
                t0 = time.perf_counter_ns()
                b = m.next()
                if b is None:
                    break
                rgb = cv2.resize(b, (128, 72), interpolation=cv2.INTER_AREA)
                f = s.update(cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB))
                timings.append((time.perf_counter_ns() - t0) / 1e6)
                report["frames"] += 1
                report["valid"] += int(f.valid)
                for name, guess in (("measured", f.actual), ("forecast", f.forecast)):
                    report[name + "_turn"] += int(guess.turn is not None)
                    report[name + "_keys"] += int(bool(guess.keys))
        finally:
            m.close()
        if not timings:
            raise ValueError("Нет кадров")
        timings.sort()
        report["read_and_predict_ms"] = {
            f"p{p}": round(timings[math.ceil(len(timings) * p / 100) - 1], 3)
            for p in (50, 95, 100)
        }
        print(json.dumps(report))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("movie", nargs="?")
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    if a.check:
        check(a.movie)
    else:
        App().show(a.movie)


if __name__ == "__main__":
    main()
