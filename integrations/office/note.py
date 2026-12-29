"""Одна проверяемая записка из учебного вложения. Принимает только значения."""

from __future__ import annotations

import base64
import hashlib
import json
import sys

from bench.office_web.records import PROJECTS, TEAMS, ZONES
from shira.deskwork.office import document, read_document

MAX_BYTES = 64 << 10


def figure(v):
    return f"{v:,}".replace(",", " ")


def compose(packet):
    if type(packet) is not dict or set(packet) != {
        "rows",
        "project",
        "group",
        "fields",
    }:
        raise ValueError
    project, group, fields = (packet[k] for k in ("project", "group", "fields"))
    rows = packet["rows"]
    if (
        type(project) is not int
        or project not in range(len(PROJECTS))
        or type(group) is not int
        or group not in (0, 1)
        or type(fields) is not int
        or not 1 <= fields <= 7
        or type(rows) is not list
        or not 1 <= len(rows) <= 6
    ):
        raise ValueError
    seen = set()
    totals = [0, 0, 0]
    previous = 100_000_000
    labels = ("Заказов", "Объём", "Сумма, ₽")
    selected = [j for j in range(3) if fields & (1 << j)]
    grid = [[("Район", "Бригада")[group], *(labels[j] for j in selected)]]
    for row in rows:
        if (
            type(row) is not list
            or len(row) != 4
            or not all(type(v) is str for v in row)
            or row[0] not in (ZONES, TEAMS)[group]
            or row[0] in seen
        ):
            raise ValueError
        seen.add(row[0])
        nums = []
        for j, raw in enumerate(row[1:]):
            if len(raw) > 9 or not raw.isascii() or not raw.isdecimal():
                raise ValueError
            n = int(raw)
            if str(n) != raw or not 1 <= n <= 100_000_000:
                raise ValueError
            nums.append(n)
            totals[j] += n
        if nums[2] > previous:
            raise ValueError
        previous = nums[2]
        grid.append([row[0], *(figure(nums[j]) for j in selected)])
    grid.append(["Всего", *(figure(totals[j]) for j in selected)])
    title = f"Сверка по проекту «{PROJECTS[project]}»"
    summary = []
    for j in selected:
        prefix = ("Число заказов", "Общий объём", "Общая сумма")[j]
        suffix = " ₽" if j == 2 else ""
        summary.append(f"{prefix} — {figure(totals[j])}{suffix}.")
    paragraphs = [
        "Учебные данные. Итоги пересчитаны по строкам вложения.",
        " ".join(summary),
    ]
    caption = ("По районам", "По бригадам")[group]
    data = document(title, paragraphs, [(caption, grid)])
    if len(data) > MAX_BYTES or read_document(data) != (
        [title, *paragraphs, caption],
        [grid],
    ):
        raise ValueError
    return {
        "body": base64.b64encode(data).decode("ascii"),
        "sha256": hashlib.sha256(data).hexdigest(),
        "totals": totals,
        "fields": fields,
    }


def main():
    try:
        raw = sys.stdin.buffer.read(4097)
        if not 0 < len(raw) <= 4096:
            raise ValueError
        result = compose(json.loads(raw))
    except (TypeError, ValueError, RecursionError):
        result = {"ok": False}
    sys.stdout.buffer.write(json.dumps(result).encode("ascii"))


if __name__ == "__main__":
    main()
