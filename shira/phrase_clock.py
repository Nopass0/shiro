"""Convert colloquial Russian clock expressions before generic number parsing."""

from __future__ import annotations
import re
from .grounding_time import normalize

ORDINAL = (
    "первого",
    "второго",
    "третьего",
    "четвертого",
    "пятого",
    "шестого",
    "седьмого",
    "восьмого",
    "девятого",
    "десятого",
    "одиннадцатого",
    "двенадцатого",
)
PERIOD = r"утра|дня|вечера|ночи"
HALF = re.compile(
    r"\b(?P<f>пол(?:овин[аеуы])?|четверть)\s*(?P<next>"
    + "|".join(ORDINAL)
    + r")(?: (?P<period>"
    + PERIOD
    + r"))?\b"
)
BEFORE = re.compile(
    r"\bбез (?P<span>четверти|четверть|[1-9]\d?)(?: минут\w*)? (?P<hour>1[0-2]|[1-9])(?: (?P<period>"
    + PERIOD
    + r"))?\b"
)
PART = re.compile(
    r"\b(?P<span>\d\d?)(?: минут\w*)? (?P<next>"
    + "|".join(ORDINAL)
    + r")(?: (?P<period>"
    + PERIOD
    + r"))?\b"
)
LIMIT = r"(?:(?:с|к|в|на|до|после|ровно|часов|вместо|будет|лучше) )?"


def absolute(h, period):
    if not 1 <= h <= 12:
        raise ValueError("hour")
    if period == "утра" and not 1 <= h <= 11:
        raise ValueError("period")
    if period == "ночи" and (5 <= h < 12):
        raise ValueError("period")
    if period == "дня" and 7 <= h < 12:
        raise ValueError("period")
    if period == "вечера" and h < 4:
        raise ValueError("period")
    return (h % 12 + (12 if period in ("дня", "вечера") else 0)) if period else h


def clocktext(total):
    return f"{total // 60:02}:{total % 60:02}"


def fraction(m):
    minute = m.groupdict().get("span")
    if minute is None:
        minute = 15 if m["f"] == "четверть" else 30
    if not 0 < int(minute) < 60:
        raise ValueError("fraction")
    # The ordinal names the NEXT hour. The part of day applies to the current hour.
    h = ORDINAL.index(m["next"]) or 12
    return clocktext(absolute(h, m["period"]) * 60 + int(minute))


def minus(m):
    n = 15 if m["span"] in ("четверти", "четверть") else int(m["span"])
    if not 0 < n < 60:
        raise ValueError("fraction")
    # «Без четверти двенадцать утра» still belongs to the morning.
    h = (
        12
        if m["hour"] == "12" and m["period"] == "утра"
        else absolute(int(m["hour"]), m["period"])
    )
    return clocktext((h * 60 - n) % 1440)


def spoken(value, delay=False):
    value = re.sub(r"\bполу?д(?:ень|ня|ню)\b", "12:00", value)
    value = re.sub(r"\bпол[у]?ноч(?:ь|и)\b", "00:00", value)
    value = HALF.sub(fraction, value)
    if not delay:
        value = re.sub(r"\bчас (?=(?:утра|ночи|дня|вечера)\b)", "один ", value)
        value = re.sub(
            r"(?<!\d )\bчас (?=(?:десять|пятнадцать|двадцать|тридцать|сорок|пятьдесят)\b)",
            "один ",
            value,
        )
    value = normalize(value)
    if delay:
        value = (
            re.sub(r"\bчас\b", "1 час", value)
            if not re.search(r"\b\d+ час\b", value)
            else value
        )
        return value
    value = BEFORE.sub(minus, value)
    value = PART.sub(fraction, value)
    value = re.sub(
        r"\b(\d\d?)(?: час(?:а|ов)?)? (\d\d)(?: минут\w*)? (" + PERIOD + r")\b",
        r"\1:\2 \3",
        value,
    )
    value = re.sub(
        r"\b(\d\d?) час(?:а|ов)? (\d\d?)(?: минут\w*)?\b",
        lambda m: f"{m[1]}:{int(m[2]):02}",
        value,
    )
    if re.search(
        r"\b(?:без четверти|пол(?:овин\w*|[а-я]+ого)|четверть|половине|четверти|полуночи|полудня|дюжин\w*)\b",
        value,
    ):
        raise ValueError("incomplete clock")
    return value
