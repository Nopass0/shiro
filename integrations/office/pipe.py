"""Личный канал только со своим процессом Chromium. Управляющий порт не нужен."""

from __future__ import annotations

import json
import os
import queue
import subprocess
import sys
import threading
import time
from contextlib import contextmanager
from pathlib import Path


class Closed(RuntimeError):
    """Сеанс прерван до следующей команды браузера."""


class NoReply(Closed):
    """На отправленную команду не пришло ответа за отведённое время."""


def start(command, read_end, write_end):
    """Передать дочернему процессу только его концы двух анонимных каналов."""
    options = {
        "stdin": subprocess.DEVNULL,
        "stdout": subprocess.DEVNULL,
        "stderr": subprocess.DEVNULL,
        "close_fds": True,
    }
    if os.name == "nt":
        import msvcrt

        handles = [msvcrt.get_osfhandle(fd) for fd in (read_end, write_end)]
        info = subprocess.STARTUPINFO()
        info.lpAttributeList = {"handle_list": handles}
        flag = "--remote-debugging-io-pipes=" + ",".join(str(n) for n in handles)
        try:
            for handle in handles:
                os.set_handle_inheritable(handle, True)
            return subprocess.Popen(
                [*command, flag],
                startupinfo=info,
                creationflags=subprocess.CREATE_NO_WINDOW,
                **options,
            )
        finally:
            for handle in handles:
                os.set_handle_inheritable(handle, False)
    # У Chromium под Linux зарезервированы дескрипторы 3 и 4. Дублируем их
    # в отдельном процессе, не меняя дескрипторы потоков приложения.
    bootstrap = (
        "import os,sys,fcntl\n"
        "fds=[fcntl.fcntl(int(n),fcntl.F_DUPFD_CLOEXEC,5) for n in sys.argv[1:3]]\n"
        "for n in sys.argv[1:3]:os.close(int(n))\n"
        "for k,n in enumerate(fds,3):os.dup2(n,k)\n"
        "os.execv(sys.argv[3],sys.argv[3:])"
    )
    return subprocess.Popen(
        [
            sys.executable,
            "-I",
            "-B",
            "-S",
            "-c",
            bootstrap,
            str(read_end),
            str(write_end),
            *command,
        ],
        pass_fds=(read_end, write_end),
        **options,
    )


@contextmanager
def connection(command):
    read_child, send = os.pipe()
    receive, write_child = os.pipe()
    process = None
    with (
        os.fdopen(receive, "rb", buffering=0) as source,
        os.fdopen(send, "wb", buffering=0) as sink,
    ):
        try:
            process = start(command, read_child, write_child)
        finally:
            os.close(read_child)
            os.close(write_child)
        transport = Pipe(process, source, sink)
        try:
            yield transport
        finally:
            if process.poll() is None:
                try:
                    transport.send("Browser.close")
                except (OSError, Closed):
                    pass
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=5)
            transport.reader.join(timeout=1)


class Pipe:
    """Ровно один ожидаемый ответ. При ошибке или переполнении останавливаемся."""

    def __init__(self, process, source, sink):
        self.process = process
        self.source = source
        self.sink = sink
        self.responses = queue.Queue(maxsize=256)
        self.serial = 0
        self.failed = threading.Event()
        self.reader = threading.Thread(target=self.read, daemon=True)
        self.reader.start()

    def read(self):
        data = bytearray()
        try:
            while part := self.source.read(65536):
                data.extend(part)
                if len(data) > 19 * 1024**2:
                    break
                while (end := data.find(0)) >= 0:
                    message = json.loads(data[:end])
                    if not isinstance(message, dict):
                        return
                    self.responses.put_nowait(message)
                    del data[: end + 1]
        except (ValueError, OSError, queue.Full):
            pass
        finally:
            self.failed.set()

    def send(self, method, params=None, session=None):
        if self.failed.is_set() or self.process.poll() is not None:
            raise Closed("Браузер закрыл канал.")
        self.serial += 1
        packet = {"method": method, "id": self.serial, "params": params or {}}
        if session:
            packet["sessionId"] = session
        data = memoryview(json.dumps(packet, ensure_ascii=False).encode("utf8") + b"\0")
        if len(data) > 32768:
            raise Closed("Слишком большая команда.")
        while data:
            n = self.sink.write(data)
            if not n:
                raise Closed("Не удалось передать команду.")
            data = data[n:]
        return self.serial

    def call(self, method, params=None, *, session=None, on_event=None, timeout=10):
        deadline = time.monotonic() + timeout
        token = self.send(method, params, session)
        while time.monotonic() < deadline:
            if self.failed.is_set() and self.responses.empty():
                raise Closed("Потеряна связь с учебным браузером.")
            try:
                message = self.responses.get(
                    timeout=min(0.1, max(0, deadline - time.monotonic()))
                )
            except queue.Empty:
                continue
            if "error" in message:
                raise Closed(f"Браузер отклонил команду {method}.")
            if "id" not in message:
                if on_event:
                    on_event(message)
                continue
            if message["id"] == token:
                return message["result"]
        raise NoReply(f"Истекло время ответа на {method}.")


def installed(kind):
    """В Windows используем только фиксированные пути системной установки."""
    if kind not in {"auto", "edge", "chrome"}:
        raise ValueError("Выбери Edge или Chrome.")
    paths = {
        "edge": Path("Microsoft/Edge/Application/msedge.exe"),
        "chrome": Path("Google/Chrome/Application/chrome.exe"),
    }
    if os.name == "nt":
        dirs = [
            os.getenv(n) for n in ("ProgramFiles", "ProgramFiles(x86)", "LOCALAPPDATA")
        ]
        for key, subpath in paths.items():
            if kind not in {"auto", key}:
                continue
            for base in dirs:
                if (
                    not base
                    or not Path(base).is_absolute()
                    or base.startswith(("\\\\", "//"))
                ):
                    continue
                p = Path(base) / subpath
                if p.is_file() and not p.is_symlink():
                    return p
    else:
        for name in ("chromium", "chromium-browser", "google-chrome"):
            path = Path("/usr/bin") / name
            if kind == "auto" and path.is_file():
                return path
    raise Closed(
        "Браузер не найден. Для локальной смены нужен установленный Edge или Chrome."
    )
