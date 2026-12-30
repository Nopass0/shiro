"""Стенд Windows для искусственных ведомостей. Только собственные HWND.

Протокол запускается из bench.office_choices_native. Процесс не читает
экран или клавиатуру. Пиксели получаются через PrintWindow своего окна.
"""

import base64
import ctypes as c
import json
import os
import random
import struct
import sys
import zlib
from ctypes import wintypes as w


def bind(lib, name, result, *arguments):
    fn = getattr(lib, name)
    fn.restype = result
    fn.argtypes = arguments
    return fn


def initialize():
    if os.name != "nt":
        raise RuntimeError("Нужна Windows.")
    u, g = (
        c.WinDLL("user32", use_last_error=True),
        c.WinDLL("gdi32", use_last_error=True),
    )
    u.SetProcessDPIAware()
    global \
        create, \
        destroy, \
        display, \
        send, \
        update, \
        move, \
        peek, \
        dispatch, \
        pid, \
        child, \
        is_child, \
        mapping, \
        client, \
        get_dc, \
        release_dc, \
        print_window
    global font, create_dc, create_dib, select, delete, delete_dc, flush
    H, I, U, S, P = c.c_void_p, c.c_int, c.c_uint32, c.c_wchar_p, c.c_ssize_t
    create = bind(u, "CreateWindowExW", H, U, S, S, U, I, I, I, I, H, H, H, H)
    destroy = bind(u, "DestroyWindow", I, H)
    display = bind(u, "ShowWindow", I, H, I)
    send = bind(u, "SendMessageW", P, H, U, c.c_size_t, P)
    update = bind(u, "RedrawWindow", I, H, H, H, U)
    move = bind(u, "MoveWindow", I, H, I, I, I, I, I)
    peek = bind(u, "PeekMessageW", I, c.POINTER(w.MSG), H, U, U, U)
    dispatch = bind(u, "DispatchMessageW", P, c.POINTER(w.MSG))
    pid = bind(u, "GetWindowThreadProcessId", U, H, c.POINTER(U))
    child = bind(u, "ChildWindowFromPointEx", H, H, w.POINT, U)
    is_child = bind(u, "IsChild", I, H, H)
    mapping = bind(u, "MapWindowPoints", I, H, H, c.POINTER(w.POINT), U)
    client = bind(u, "GetClientRect", I, H, c.POINTER(w.RECT))
    get_dc = bind(u, "GetDC", H, H)
    release_dc = bind(u, "ReleaseDC", I, H, H)
    print_window = bind(u, "PrintWindow", I, H, H, U)
    font = bind(g, "CreateFontW", H, I, I, I, I, I, U, U, U, U, U, U, U, U, S)
    create_dc = bind(g, "CreateCompatibleDC", H, H)
    create_dib = bind(g, "CreateDIBSection", H, H, H, U, c.POINTER(H), H, U)
    select = bind(g, "SelectObject", H, H, H)
    delete = bind(g, "DeleteObject", I, H)
    delete_dc = bind(g, "DeleteDC", I, H)
    flush = bind(g, "GdiFlush", I)


def own(handle):
    ident = c.c_uint32()
    if not handle or not pid(handle, c.byref(ident)) or ident.value != os.getpid():
        raise RuntimeError("Чужое или недоступное окно.")
    return handle


def require(ok):
    if not ok:
        raise c.WinError(c.get_last_error())
    return ok


def pump():
    msg = w.MSG()
    for _ in range(500):
        if not peek(c.byref(msg), None, 0, 0, 1):
            return
        if msg.hWnd:
            dispatch(c.byref(msg))


class Panel:
    def __init__(self):
        self.window = None
        self.fonts = []

    def close(self):
        if self.window:
            destroy(own(self.window))
            self.window = None
        for h in self.fonts:
            delete(h)
        self.fonts.clear()

    def start(self, names, mode, style, seed, counts=None, ledger=False):
        self.close()
        if (
            type(ledger) is not bool
            or ledger
            and counts is None
            or mode not in ("steady", "swap", "undo")
            or len(names) not in (6, 9)
            or any(len(s) > 28 for s in names)
        ):
            raise ValueError("Некорректное задание стенда.")
        if counts is not None and (
            not isinstance(counts, list)
            or len(counts) != len(names)
            or any(
                not isinstance(n, str)
                or len(n) > 10
                or n != ""
                and not (n.isascii() and n.isdigit())
                for n in counts
            )
        ):
            raise ValueError("Неверное поле количества.")
        face, height, width, spacing = style
        if face not in (
            "Segoe UI",
            "Arial",
            "Tahoma",
            "Times New Roman",
            "Calibri",
            "Verdana",
            "Courier New",
        ) or not (
            14 <= height <= 24
            and 560 <= width <= 910
            and 36 <= spacing <= 62
            and 206 + spacing * len(names) <= 700
        ):
            raise ValueError("Стиль не поддерживается.")
        rng = random.Random(seed)
        self.mode = mode
        self.events = []
        self.width = width
        self.spacing = spacing
        self.height = height
        self.values = []
        self.slots = [
            (rng.randint(43, 132), 115 + i * spacing) for i in range(len(names))
        ]
        # WS_EX_TOOLWINDOW | WS_EX_NOACTIVATE, типовое окно класса STATIC.
        self.window = own(
            create(
                0x08000080,
                "STATIC",
                "",
                0x80C00000,
                15,
                12,
                width,
                206 + spacing * len(names),
                None,
                None,
                None,
                None,
            )
        )
        for size, weight in [(height, 400), (max(20, height + 5), 600), (14, 400)]:
            self.fonts.append(
                require(font(-size, 0, 0, 0, weight, 0, 0, 0, 1, 0, 0, 4, 0, face))
            )

        def add(label, x, y, width, height, style=0, f=0):
            handle = own(
                create(
                    0,
                    "BUTTON" if style else "STATIC",
                    label,
                    0x50000000 | style,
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
            send(handle, 0x30, self.fonts[f], 1)
            return handle

        add(
            "Сверка вложения" if ledger else "Показатели за период",
            26,
            16,
            width - 60,
            35,
            f=1,
        )
        add(
            "Выберите показатели для сверки. Справа число заполненных строк."
            if ledger
            else "Отметьте, что включить в сводку. Числа справа даны для примера."
            if counts is None
            else "Отметьте строки по числу записей в правой колонке.",
            28,
            59,
            width - 60,
            32,
            f=2,
        )
        add("Столбец" if ledger else "Раздел", 29, 89, 123, 22, f=2)
        add("Записей", width - 140, 89, 104, 22, f=2)
        self.tools = []
        for i, (label, (x, y)) in enumerate(zip(names, self.slots, strict=True)):
            # BS_AUTOCHECKBOX, стандартная семантика изменения флажка.
            self.tools.append(add(label, x, y, width - x - 170, spacing - 6, 3))
            value = add(
                str(rng.randint(4, 7673)) if counts is None else counts[i],
                width - 136,
                y + (spacing - height) // 2 - 4,
                98,
                spacing - 10,
                f=2,
            )
            if counts is not None:
                self.values.append(value)
        add(
            "Локальная проверка   •   Вымышленные данные",
            30,
            spacing * len(names) + 125,
            width - 60,
            23,
            f=2,
        )
        display(self.window, 4)
        return self.frame()

    def frame(self):
        parent = own(self.window)
        require(update(parent, None, None, 0x0001 | 0x0004 | 0x0080 | 0x0100))
        pump()
        bounds = w.RECT()
        require(client(parent, c.byref(bounds)))
        width, height = bounds.right, bounds.bottom
        if not (300 <= width <= 960 and 250 <= height <= 700):
            raise ValueError("Неверная область клиента.")
        screen = require(get_dc(parent))
        dc = bitmap = old = None
        try:
            dc = require(create_dc(screen))
            header = struct.pack(
                "<IiiHHIIiiII", 40, width, -height, 1, 32, 0, 0, 0, 0, 0, 0
            )
            info = c.create_string_buffer(header)
            raw = c.c_void_p()
            bitmap = require(create_dib(screen, info, 0, c.byref(raw), None, 0))
            old = require(select(dc, bitmap))
            require(print_window(own(parent), dc, 1))
            flush()
            pixels = c.string_at(raw, width * height * 4)
            return {
                "w": width,
                "h": height,
                "pixels": base64.b64encode(zlib.compress(pixels, 1)).decode("ascii"),
            }
        finally:
            if old:
                select(dc, old)
            if bitmap:
                delete(bitmap)
            if dc:
                delete_dc(dc)
            release_dc(parent, screen)

    def click(self, x, y):
        if not (0 <= x < 960 and 0 <= y < 700 and len(self.events) < 9):
            raise ValueError("Неожиданный ввод.")
        point = w.POINT(x, y)
        parent = own(self.window)
        # Hit-testing только собственных видимых дочерних окон. Не сверяем
        # с целевыми ID или командами, правильное задание процесс не знает.
        which = child(parent, point, 3)
        if which not in self.tools or not is_child(parent, own(which)):
            self.events.append(None)
            return self.frame()
        self.events.append(self.tools.index(which))
        mapping(parent, which, c.byref(point), 1)
        message = (point.y << 16) | point.x
        send(own(which), 0x0201, 1, message)
        send(own(which), 0x0202, 0, message)
        pump()
        if len(self.events) == 1 and self.mode != "steady":
            if self.mode == "undo":
                # Искусственный сброс первого выбора, видимый на новом кадре.
                send(own(which), 0x00F1, 0, 0)
            for i, h in enumerate(self.tools):
                px, py = self.slots[(i + 2) % len(self.tools)]
                require(
                    move(own(h), px, py, self.width - px - 170, self.spacing - 6, 1)
                )
                if self.values:
                    require(
                        move(
                            own(self.values[i]),
                            self.width - 136,
                            py + (self.spacing - self.height) // 2 - 4,
                            98,
                            self.spacing - 10,
                            1,
                        )
                    )
        return self.frame()

    def finish(self):
        # Единственное чтение состояния приложения, после решения.
        selected = [
            i for i, h in enumerate(self.tools) if send(own(h), 0x00F0, 0, 0) == 1
        ]
        events = self.events
        self.close()
        return {"selected": selected, "events": events}


def main():
    initialize()
    panel = Panel()
    try:
        for line in sys.stdin.buffer:
            if len(line) > 8192:
                raise ValueError("Слишком длинное задание.")
            item = json.loads(line)
            command = item.pop("op")
            if command == "start":
                reply = panel.start(**item)
            elif command == "refresh" and panel.values:
                reply = panel.frame()
            elif command == "click":
                reply = panel.click(**item)
            elif command == "finish":
                reply = panel.finish()
            elif command == "stop":
                break
            else:
                raise ValueError("Неизвестная операция.")
            print(json.dumps(reply), flush=True)
    finally:
        panel.close()


if __name__ == "__main__":
    main()
