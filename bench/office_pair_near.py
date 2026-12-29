"""Отдельный контроль на данных 12 новых станций без настройки порогов."""

import argparse
import calendar
import hashlib
import json
from collections import Counter
from datetime import date
from decimal import Decimal
from functools import partial
from pathlib import Path

from bench.office_calendar_policy import suggest
from bench.office_match_verify import SHA
from bench.office_pair_weather import COLUMNS
from integrations.office.matching import WEIGHTS
from integrations.office.reconcile import Export

PAIRS = {
    "Boston": ("USW00014739", "USW00014702"),
    "Bay Area": ("USW00023234", "USW00023230"),
    "Chicago": ("USW00014819", "USW00094846"),
    "Phoenix": ("USW00023183", "USW00003184"),
    "San Diego": ("USW00003131", "USW00003178"),
    "Atlanta": ("USW00013874", "USW00003888"),
}
HASH = {
    "USW00014739": "684b3fa53e9d36e2aed1e203b4a227aea1636679ccb05f7215f83de70f194414",
    "USW00014702": "6b07e8a4981afed16af4d284c966821f5a569568bb44b2a06f0d6bd75303b440",
    "USW00023234": "43e5deeab91a81fd8c0ab16276012cf5ea37892e546f2fec9e1af80aaa00464c",
    "USW00023230": "6c02eb760386479daf8b59d533878e11faec088a365e811fe5cdd2ccbe8ccfde",
    "USW00014819": "0ef4e0392560ae802c830b0b7510ed10c7dd97dbea83f35150022e9474a61843",
    "USW00094846": "8fdb7c99e24162cc56f36c03876875466a825d879156f0e150853e3710d4c155",
    "USW00023183": "29bddbc3ccd1e808c81f0eeeba88d3ee23fcade6832060f38d42429e6e56c6d8",
    "USW00003184": "22cd7c26eb9cced1bb96891956a10453d4132bfcbd28f40025f4c25074cabccc",
    "USW00003131": "5032c0500f0aa5adb513d58e042e8817ce5892d766714cb060930be63df939b8",
    "USW00003178": "770cad85d18d7b6ae89baff8d528a8aa618b460a8c62beebf68c26f912ed4dd6",
    "USW00013874": "faac6329de5e62d465af1b3d603b794b968235cde187891bad755e78a44f6b5c",
    "USW00003888": "b6bb330a9d17fc566e6ee5634655e499702e53d3ecbb67cafa6736e1652fa160",
}


def read(folder, code, start=2018, hashes=HASH):
    path = folder / (code + ".dly")
    if path.stat().st_size > 10_000_000:
        raise ValueError("Ожидалась копия NOAA Daily")
    relevant = [
        row
        for row in path.read_bytes().splitlines()
        if start <= int(row[11:15]) < start + 4 and row[17:21].decode() in COLUMNS
    ]
    if (
        hashlib.sha256(b"".join(row + b"\n" for row in relevant)).hexdigest()
        != hashes[code]
    ):
        raise ValueError("Изменился набор наблюдений " + code)
    data = {
        date(year, month, day).isoformat(): dict.fromkeys(COLUMNS)
        for year in range(start, start + 4)
        for month in range(1, 13)
        for day in range(1, calendar.monthrange(year, month)[1] + 1)
    }
    for row in relevant:
        year, month = int(row[11:15]), int(row[15:17])
        for i in range(calendar.monthrange(year, month)[1]):
            j = 21 + i * 8
            raw = int(row[j : j + 5])
            key = date(year, month, i + 1).isoformat()
            data.setdefault(key, {})[row[17:21].decode()] = (
                None
                if raw == -9999 or row[j + 6 : j + 7] != b" "
                else Decimal(raw) / 10
            )
    if len(data) != 1461 or any(set(v) != set(COLUMNS) for v in data.values()):
        raise ValueError("Неполный диапазон")
    return data


def table(fields, rows):
    return Export("", [], 0, "", fields, rows, None)


def run(folder, *, start=2018, hashes=HASH, groups_by_name=PAIRS, ceiling=False):
    if hashlib.sha256(WEIGHTS.read_bytes()).hexdigest() != SHA:
        raise ValueError("Изменились веса")
    methods = {
        "before": partial(suggest, periods=True),
        "adjusted": partial(suggest, periods=True, adjusted=True),
    }
    if ceiling:
        methods["bounded"] = partial(suggest, periods=True, adjusted=True, ceiling=True)
    counts = {name: Counter() for name in methods}
    locations = {}
    for region, (first, second) in groups_by_name.items():
        original = read(folder, first, start, hashes)
        nearby = read(folder, second, start, hashes)
        available = list(COLUMNS)
        groups = {name: Counter() for name in methods}
        trouble = []
        for year in range(start, start + 4):
            days = sorted(day for day in original if int(day[:4]) == year)
            left = table(
                ["Дата", "Максимум", "Минимум", "Осадки"],
                [[day, *[original[day][field] for field in available]] for day in days],
            )
            for i, field in enumerate(available, 1):
                for case, source in [
                    ("same", original),
                    ("controlled", original),
                    ("nearby", nearby),
                ]:
                    rows = []
                    for position, day in enumerate(reversed(days)):
                        number = source[day][field]
                        if (
                            case == "controlled"
                            and position % 10 == 6
                            and number is not None
                        ):
                            number += Decimal("0.30")
                        rows.append([number, day])
                    other = table(["Наблюдение", "День"], rows)
                    wanted = None if case == "nearby" else [[0, i], [1, 0]]
                    for name, method in methods.items():
                        choice = method(left, other)
                        if choice == wanted:
                            result = "accepted" if wanted else "refused"
                        else:
                            result = "missed" if choice is None else "wrong"
                            trouble.append([name, year, field, case, result])
                        counts[name][result] += 1
                        groups[name][result] += 1
        locations[region] = {
            "stations": [first, second],
            "totals": groups,
            "exceptions": trouble,
        }
    return {
        "sha256": SHA,
        "inputs": hashes,
        "cases": len(locations) * 36,
        "totals": counts,
        "locations": locations,
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    report = run(args.folder)
    print(report["totals"])
    with args.out.open("x", encoding="utf8") as f:
        print(json.dumps(report, indent=2, ensure_ascii=False), file=f)
