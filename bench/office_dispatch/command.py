"""Разбор закрытого поручения до открытия браузера и чтения ведомости."""

from __future__ import annotations

import re
from dataclasses import dataclass

from shira.read_target import normalized

DEPARTMENTS = ("возвраты", "поставки")
UNITS = [
    "ноль",
    "один",
    "два",
    "три",
    "четыре",
    "пять",
    "шесть",
    "семь",
    "восемь",
    "девять",
]
TENS = [
    "ноль",
    "десять",
    "двадцать",
    "тридцать",
    "сорок",
    "пятьдесят",
    "шестьдесят",
    "семьдесят",
    "восемьдесят",
    "девяносто",
]
FINISH = {
    "сделай сводку и черновик": True,
    "подготовь сводку и черновик": True,
    "сделай отчет и черновик": True,
    "подготовь отчет и черновик": True,
    "подготовь справку и черновик": True,
    "сделай только сводку": False,
    "нужна только сводка": False,
    "сделай сводку без письма": False,
    "подготовь только отчет": False,
    "подготовь записку без черновика": False,
    "сделай сводку без черновика": False,
    "оставь только сводку": False,
    "нужны отчет и черновик": True,
    "сохрани сводку и черновик": True,
}


@dataclass(frozen=True)
class Goal:
    kind: str
    order: int
    mail: bool


class Halt(ValueError):
    """Остановка. Изменять выбранные файлы нельзя."""


def check(rule, why):
    if not rule:
        raise Halt(why)


def parse(text):
    if not isinstance(text, str) or len(text) > 180:
        raise Halt("request")
    # Пунктуация внутри команды не позволяет присоединить ещё один номер.
    if not re.fullmatch(r"[\sа-яА-ЯЁё0-9.,!?№]+", text):
        raise Halt("request")
    match = re.fullmatch(
        r"(?:пожалуйста )?(?:проверь|сверь|разбери) (возвраты|поставки) по заявке (?:номер )?"
        rf"([2-9][0-9]|(?:{'|'.join(TENS[2:])})(?: (?:{'|'.join(UNITS[1:])}))?) (.*)",
        normalized(text),
    )
    if not match:
        raise Halt("request")
    kind, index, clause = match.groups()
    if not index.isdecimal():
        a, *tail = index.split()
        if a not in TENS[2:] or tail and tail[0] not in UNITS[1:]:
            raise Halt("request")
        index = 10 * TENS.index(a) + (UNITS.index(tail[0]) if tail else 0)
    check(clause in FINISH, "request")
    return Goal(kind, int(index), FINISH[clause])


def speech(action, base, listener, trace):
    from bench.office_request_turns import chunks

    from .voice import samples

    audio = samples(action)
    packets, elapsed = chunks(base, listener, audio)
    heard = [e["text"] for e in packets if e["event"] == "heard"]
    trace.update(
        file=action + ".wav",
        seconds=round(len(audio) / 16000, 3),
        cpu_ms=elapsed,
        heard=heard,
    )
    check(
        heard and all(p["event"] not in ("stop", "incomplete") for p in packets),
        "speech",
    )
    return parse(" ".join(heard))
