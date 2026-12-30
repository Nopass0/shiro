"""Временные окна LibreOffice. Отдельный профиль и Job для каждого просмотра.

Окна пользователя не подходят по PID. Весь ввод ограничен запуском
со строго заданными аргументами. Хэндлы, имена и команды не приходят из
документов. Нет глобального ввода, захвата монитора и буфера обмена.
"""

from __future__ import annotations

import ctypes as c
import os
import secrets
import struct
import subprocess
import time
from contextlib import contextmanager
from ctypes import wintypes as w
from pathlib import Path

import cv2
import numpy as np

from .statement import MAX_AUDIT, MAX_DOC, decoded, reopen

# Настройки действуют только в отдельном одноразовом профиле.
PROFILE = """<?xml version="1.0" encoding="UTF-8"?>
<oor:items xmlns:oor="http://openoffice.org/2001/registry">
<item oor:path="/org.openoffice.Setup/Product"><prop oor:name="ooSetupLastVersion" oor:op="fuse"><value>26.8</value></prop></item>
<item oor:path="/org.openoffice.Office.Common/Misc">
<prop oor:name="ShowTipOfTheDay" oor:op="fuse"><value>false</value></prop>
<prop oor:name="FirstRun" oor:op="fuse"><value>false</value></prop>
<prop oor:name="CrashReport" oor:op="fuse"><value>false</value></prop>
</item>
<item oor:path="/org.openoffice.Office.Common/History">
<prop oor:name="PickListSize" oor:op="fuse"><value>0</value></prop>
<prop oor:name="RecentDocsThumbnail" oor:op="fuse"><value>false</value></prop>
</item>
<item oor:path="/org.openoffice.Office.Update/Update"><prop oor:name="Enabled" oor:op="fuse"><value>false</value></prop></item>
<item oor:path="/org.openoffice.Office.Common/Security/Scripting"><prop oor:name="MacroSecurityLevel" oor:op="fuse"><value>3</value></prop></item>
<item oor:path="/org.openoffice.Office.Common/VCL"><prop oor:name="UseSkia" oor:op="fuse"><value>false</value></prop></item>
<item oor:path="/org.openoffice.Office.Linguistic/SpellChecking"><prop oor:name="IsSpellAuto" oor:op="fuse"><value>false</value></prop></item>
<item oor:path="/org.openoffice.Office.Linguistic/GrammarChecking"><prop oor:name="IsAutoCheck" oor:op="fuse"><value>false</value></prop></item>
<item oor:path="/org.openoffice.Office.Writer/Content/Zoom">
<prop oor:name="DefaultZoom" oor:op="fuse"><value>false</value></prop>
<prop oor:name="ZoomType" oor:op="fuse"><value>0</value></prop>
<prop oor:name="ZoomValue" oor:op="fuse"><value>{zoom}</value></prop>
</item>
<item oor:path="/org.openoffice.Office.Calc/Layout/Zoom">
<prop oor:name="Type" oor:op="fuse"><value>0</value></prop>
<prop oor:name="Value" oor:op="fuse"><value>{zoom}</value></prop>
</item>
</oor:items>
"""
KINDS = {
    "Calc": (".xlsx", "summary", MAX_AUDIT),
    "Writer": (".docx", "report", MAX_DOC),
}
H, U, I, S = c.c_void_p, c.c_uint32, c.c_int32, c.c_wchar_p


class Failure(ValueError):
    """Только внутренний тип стадии. Не возвращаем наружу текст исключения."""


def check(ok, stage):
    if not ok:
        raise Failure(stage)
    return ok


def bind(dll, name, result, *args):
    call = getattr(dll, name)
    call.restype = result
    call.argtypes = args
    return call


def regular(path, *, directory=False):
    return bool(
        path.is_absolute()
        and not str(path).startswith(("\\\\", "//"))
        and (path.is_dir() if directory else path.is_file())
        and all(
            not p.is_symlink() and not p.is_junction() for p in (path, *path.parents)
        )
    )


def installed():
    check(os.name == "nt" and c.sizeof(H) == 8, "os")
    # Системная папка Program Files, не PATH и не пользовательские ассоциации.
    known = bind(c.WinDLL("shell32"), "SHGetFolderPathW", I, H, I, H, U, S)
    name = c.create_unicode_buffer(1024)
    check(known(None, 0x0026, None, 0, name) == 0, "programs")
    return valid(Path(name.value) / "LibreOffice" / "program")


def valid(program):
    check(
        regular(program, directory=True)
        and all(
            regular(program / k) for k in ("soffice.exe", "soffice.bin", "mergedlo.dll")
        ),
        "installation",
    )
    return program


def validate(packet):
    # Ровно те же байты, которые создал бы клиент. Не выпускаем во внешнее
    # приложение CFB, формулы, удалённые связи или посторонние части ZIP.
    checked = reopen(packet)
    payloads = {
        kind: decoded(packet[key], limit) for kind, (_, key, limit) in KINDS.items()
    }
    return checked, payloads


def arguments(program, profile, copy):
    check(copy.suffix in (".xlsx", ".docx") and copy.is_absolute(), "document")
    return [
        str(program / "soffice.exe"),
        "-env:UserInstallation=" + profile.as_uri(),
        "--nologo",
        "--norestore",
        "--nofirststartwizard",
        "--view",
        str(copy),
    ]


def environment(program, root):
    system = Path(os.environ["SystemRoot"])
    check(regular(system, directory=True), "system")
    return {
        "SystemRoot": str(system),
        "WINDIR": str(system),
        "PATH": os.pathsep.join(map(str, (program, system / "System32", system))),
        "TEMP": str(root),
        "TMP": str(root),
        "USERPROFILE": str(root),
        "APPDATA": str(root / "Roaming"),
        "LOCALAPPDATA": str(root / "Local"),
        "OMP_NUM_THREADS": "1",
        "SAL_DISABLESKIA": "1",
    }


class Platform:
    def __init__(self):
        check(os.name == "nt" and c.sizeof(H) == 8, "os")
        k, u, g = (
            c.WinDLL(dll, use_last_error=True)
            for dll in ("kernel32", "user32", "gdi32")
        )
        u.SetProcessDPIAware()
        self.close = bind(k, "CloseHandle", I, H)
        self.new_job = bind(k, "CreateJobObjectW", H, H, S)
        self.limit = bind(k, "SetInformationJobObject", I, H, I, H, U)
        self.assign = bind(k, "AssignProcessToJobObject", I, H, H)
        self.resume = bind(k, "ResumeThread", U, H)
        self.kill = bind(k, "TerminateJobObject", I, H, U)
        self.query = bind(k, "QueryInformationJobObject", I, H, I, H, U, H)
        self.open = bind(k, "OpenProcess", H, U, I, U)
        self.inside = bind(k, "IsProcessInJob", I, H, H, c.POINTER(I))
        self.path = bind(k, "QueryFullProcessImageNameW", I, H, U, S, c.POINTER(U))
        self.iterate = c.WINFUNCTYPE(I, H, c.c_ssize_t)
        self.enum = bind(u, "EnumWindows", I, self.iterate, c.c_ssize_t)
        self.pid = bind(u, "GetWindowThreadProcessId", U, H, c.POINTER(U))
        self.ancestor = bind(u, "GetAncestor", H, H, U)
        self.window = bind(u, "GetWindow", H, H, U)
        self.visible = bind(u, "IsWindowVisible", I, H)
        self.enabled = bind(u, "IsWindowEnabled", I, H)
        self.iconic = bind(u, "IsIconic", I, H)
        self.title = bind(u, "GetWindowTextW", I, H, S, I)
        self.client = bind(u, "GetClientRect", I, H, c.POINTER(w.RECT))
        self.print = bind(u, "PrintWindow", I, H, H, U)
        self.create = bind(g, "CreateCompatibleDC", H, H)
        self.bitmap = bind(g, "CreateDIBSection", H, H, H, U, c.POINTER(H), H, U)
        self.select = bind(g, "SelectObject", H, H, H)
        self.remove = bind(g, "DeleteObject", I, H)
        self.drop = bind(g, "DeleteDC", I, H)
        self.flush = bind(g, "GdiFlush", I)

    def members(self, job):
        # JOBOBJECT_BASIC_PROCESS_ID_LIST для x64.
        data = (c.c_uint64 * 65)()
        check(self.query(job, 3, data, c.sizeof(data), None), "query")
        count = data[0] >> 32
        check(count <= 64, "processes")
        return set(data[1 : 1 + count])

    def owned(self, job, pid, binary):
        proc = self.open(0x1000, False, pid)
        if not proc:
            return False
        try:
            flag = I()
            path = c.create_unicode_buffer(32768)
            n = U(len(path))
            return bool(
                self.inside(proc, job, c.byref(flag))
                and flag.value
                and self.path(proc, 0, path, c.byref(n))
                and Path(path.value) == binary
            )
        finally:
            self.close(proc)

    def page(self, job, binary, stem, kind):
        # Ни заголовок, ни содержимое окна не читаются до проверки PID,
        # принадлежности нашему Job и расположения исполняемого файла.
        owners = {pid for pid in self.members(job) if self.owned(job, pid, binary)}
        found = []

        @self.iterate
        def each(hwnd, _):
            pid = U()
            if (
                self.pid(hwnd, c.byref(pid))
                and pid.value in owners
                and self.visible(hwnd)
                and not self.window(hwnd, 4)
                and self.ancestor(hwnd, 2) == hwnd
                and self.owned(job, pid.value, binary)
            ):
                text = c.create_unicode_buffer(1024)
                if (
                    self.title(hwnd, text, len(text))
                    and stem in text.value
                    and kind in text.value
                ):
                    found.append((hwnd, pid.value))
            return True

        check(self.enum(each, 0), "enumerate")
        check(len(found) <= 1, "ambiguous")
        if found:
            handle, pid = found[0]
            if self.enabled(handle) and not self.iconic(handle):
                rect = w.RECT()
                check(self.client(handle, c.byref(rect)), "client")
                if (
                    500 <= rect.right <= 4608
                    and 300 <= rect.bottom <= 2400
                    and rect.right * rect.bottom <= 10_000_000
                ):
                    return handle, pid, rect.right, rect.bottom
        return None

    @contextmanager
    def task(self, command, program, root):
        import _winapi

        # Job закрывает своё дерево процессов и при аварийном завершении.
        # JOBOBJECT_EXTENDED_LIMIT_INFORMATION для Win64, поле LimitFlags.
        job = check(self.new_job(None, None), "job")
        process = thread = None
        try:
            limits = c.create_string_buffer(144)
            struct.pack_into("<I", limits, 16, 0x2000)
            check(self.limit(job, 9, limits, c.sizeof(limits)), "limits")
            start = subprocess.STARTUPINFO()
            start.dwFlags = subprocess.STARTF_USESHOWWINDOW
            start.wShowWindow = 3
            process, thread, _, _ = _winapi.CreateProcess(
                command[0],
                subprocess.list2cmdline(command),
                None,
                None,
                False,
                4,
                environment(program, root),
                str(root),
                start,
            )
            try:
                check(self.assign(job, process), "assign")
                check(self.resume(thread) != 0xFFFFFFFF, "resume")
            except BaseException:
                _winapi.TerminateProcess(process, 1)
                raise
            yield job
        finally:
            if thread:
                self.close(thread)
            try:
                self.kill(job, 0)
                if process:
                    _winapi.WaitForSingleObject(process, 3000)
                    end = time.monotonic() + 3
                    while self.members(job) and time.monotonic() < end:
                        time.sleep(0.03)
                    check(not self.members(job), "close")
            finally:
                if process:
                    self.close(process)
                self.close(job)

    def image(self, verify, bound):
        hwnd, _, width, height = bound
        size = width * height * 4
        dc = check(self.create(None), "dc")
        bitmap = old = None
        try:
            header = c.create_string_buffer(
                struct.pack("<IiiHHIIiiII", 40, width, -height, 1, 32, 0, 0, 0, 0, 0, 0)
            )
            bits = H()
            bitmap = check(self.bitmap(dc, header, 0, c.byref(bits), None, 0), "bitmap")
            old = check(self.select(dc, bitmap), "select")
            check(verify() == bound, "changed")
            c.memset(bits, 0, size)
            check(self.print(hwnd, dc, 3) and self.flush(), "capture")
            check(verify() == bound, "changed")
            buffer = np.ctypeslib.as_array((c.c_ubyte * size).from_address(bits.value))
            return cv2.cvtColor(buffer.reshape(height, width, 4), cv2.COLOR_BGRA2BGR)
        finally:
            if old:
                self.select(dc, old)
            if bitmap:
                self.remove(bitmap)
            self.drop(dc)


def painted(frame):
    """Заливка заголовка и текст строки под ним должны уже появиться."""
    h, w = frame.shape[:2]
    mask = cv2.inRange(frame, (64, 47, 0), (126, 99, 50))
    ys = np.flatnonzero(np.count_nonzero(mask, axis=1) > min(310, w * 0.29))
    if len(ys) < 8 or ys[-1] >= h - 45:
        return False
    gray = cv2.cvtColor(frame[ys[-1] + 3 : ys[-1] + 73], cv2.COLOR_BGR2GRAY)
    return np.count_nonzero(gray < 132) > 65


class Session:
    """Внешней программе доступны только проверенные сводки без путей пользователя."""

    def __init__(self, packet, root, program):
        self.checked, self.payloads = validate(packet)
        self.program = valid(program)
        check(regular(root, directory=True) and not any(root.iterdir()), "directory")
        self.root = root
        self.api = Platform()

    def capture(self, kind, zoom=115, timeout=28.0, cancel=lambda: False, observe=None):
        check(kind in KINDS, "kind")

        def observe_one(_kind, image, index, ready):
            if observe is not None:
                observe(image, index, ready)

        return self._capture((kind,), zoom, timeout, cancel, observe_one)[kind]

    def pair(self, zoom=115, timeout=35.0, cancel=lambda: False, observe=None):
        return self._capture(tuple(KINDS), zoom, timeout, cancel, observe)

    def _capture(self, kinds, zoom, timeout, cancel, observe):
        check(type(zoom) is int and 95 <= zoom <= 150, "zoom")
        check(not cancel(), "cancel")
        root = self.root / (kinds[0] if len(kinds) == 1 else "Pair")
        root.mkdir()
        for name in ("Roaming", "Local"):
            (root / name).mkdir()
        profile = root / "private"
        user = profile / "user"
        user.mkdir(parents=True)
        (user / "registrymodifications.xcu").write_text(
            PROFILE.format(zoom=zoom), encoding="utf8"
        )
        docs = {}
        for kind in kinds:
            docs[kind] = root / ("Shiro-" + secrets.token_hex(6) + KINDS[kind][0])
            with docs[kind].open("xb") as out:
                out.write(self.payloads[kind])
        command = arguments(self.program, profile, docs[kinds[0]])
        command.extend(str(docs[k]) for k in kinds[1:])
        start = time.monotonic()
        images = {}
        with self.api.task(command, self.program, root) as job:
            for kind, doc in docs.items():
                images[kind] = self._visible(
                    job, kind, doc, start, timeout, cancel, observe
                )
        for kind, doc in docs.items():
            content = self.payloads[kind]
            check(
                regular(doc)
                and doc.stat().st_size == len(content)
                and doc.read_bytes() == content,
                "edited",
            )
        check(not cancel(), "cancel")
        return images

    def _visible(self, job, kind, doc, start, timeout, cancel, observe):
        def active():
            return self.api.page(job, self.program / "soffice.bin", doc.stem, kind)

        count = 0
        prev = None
        while time.monotonic() - start < timeout:
            check(not cancel(), "cancel")
            page = active()
            if page is not None:
                current = self.api.image(active, page)
                count += 1
                ready = painted(current)
                if observe is not None:
                    observe(kind, current, count, ready)
                if ready and prev is not None and current.shape == prev.shape:
                    # В окне может мигать каретка или обновляться часы.
                    delta = cv2.absdiff(current, prev)
                    if np.count_nonzero(np.max(delta, axis=2) > 12) < 180:
                        break
                prev = current if ready else None
            time.sleep(0.135)
        else:
            raise Failure("paint" if count else "window")
        return current, count
