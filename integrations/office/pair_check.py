"""Отдельный локальный процесс сверки в окнах LibreOffice.

Не принимает пути к рабочим файлам, адреса и параметры запуска. Папку и
одноразовый профиль создаёт приложение. Изображения остаются в памяти.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import cv2

from .pair_pixels import Uncertain, WindowTable
from .pair_win import KINDS, Session, check, installed, regular
from .statement import MAX_COMMAND

MAX_LINES = 5


def analyze(packet, scratch, program, *, evidence=None, observe=None):
    session = Session(packet, scratch, program)
    check(1 <= len(session.checked["rows"]) <= MAX_LINES, "lines")
    reader = WindowTable()
    both = session.pair(observe=observe)
    result = {key: session.checked[key] for key in ("summary", "report")}
    for name in KINDS:
        frame, takes = both[name]
        check(2 <= takes <= 512, "takes")
        try:
            grid = reader.read(frame, name)
        except Uncertain:
            grid = []
        result[name.lower()] = grid
        if evidence is not None:
            evidence(name, frame, takes)
    return result


def disable_network(event, _):
    if event.startswith(("socket.", "smtplib.", "http.client.")):
        raise PermissionError("Нужна локальная проверка.")


def application(program=installed, *, evidence=None, observe=None):
    try:
        sys.addaudithook(disable_network)
        raw = sys.stdin.buffer.read(MAX_COMMAND + 1)
        check(1 < len(raw) <= MAX_COMMAND and raw.endswith(b"\n"), "packet")
        scratch = Path(os.environ["SHIRO_PAIR_TEMP"])
        check(regular(scratch, directory=True), "root")
        check(scratch.name.startswith("Shiro-Office-"), "root")
        reply = analyze(
            json.loads(raw), scratch, program(), evidence=evidence, observe=observe
        )
    except (
        ValueError,
        TypeError,
        RuntimeError,
        LookupError,
        OSError,
        OverflowError,
        RecursionError,
        EOFError,
        cv2.error,
    ):
        # Не выпускать через канал названия, пути или текст исключений.
        reply = {"failed": True}
    sys.stdout.buffer.write(json.dumps(reply, separators=(",", ":")).encode("ascii"))


if __name__ == "__main__":
    application()
