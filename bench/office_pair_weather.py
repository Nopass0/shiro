"""Сопоставить две опубликованные таблицы фактических наблюдений по календарю.

Нет сетевых запросов и записи источников. Пути и контрольные суммы опубликованы
вместе с методикой. Сравниваются только исходные значения в общих единицах.
"""

import argparse
import base64
import calendar
import csv
import hashlib
import json
from collections import Counter
from datetime import date
from decimal import Decimal
from functools import partial
from pathlib import Path

from bench.office_calendar_policy import suggest as dates
from bench.office_match_verify import SHA
from integrations.office.matching import WEIGHTS, suggest
from integrations.office.reconcile import load, process
from shira.deskwork.office import read_book, workbook

VEGA = "seattle-weather.csv"
BOTH = "weather.csv"
SEA = "USW00024233.dly"
NY = "USW00094789.dly"
PARK = "USW00094728.dly"
LGA = "USW00014732.dly"
EWR = "USW00014734.dly"
HASH = {
    BOTH: "27219f1ca8dbd94c9b6f4b9f4f52ab2f1eb33dfdcf719cd9fc6481ed50b74549",
    VEGA: "0845078a290b48e3149ab8639966824110a251db4e06fc144c06ebb534af23be",
    SEA: "c2787a740cde2a86497235a61ffa6b1f9605d701dc26a7845bd77181b8825efe",
    NY: "df6d48fffb860aa229e84d183dbfb85203104ced14efd7d33802a1a1ce8b82af",
    LGA: "3849237aafdcbb83449efefeffc90457c50d54c23621ab34494d134bc3d5a3d5",
    EWR: "58789ff0a627bfb19d7d3c4ec75791c78c822179941484a84b64d8c5dbdb4fa0",
    PARK: "03b0d26e71428c5fc4ddc0a9969f0d22bab13f075ff8730cfeaf077a8adc55af",
}
COLUMNS = {"TMAX": "temp_max", "TMIN": "temp_min", "PRCP": "precipitation"}


def checked(path, key):
    if path.stat().st_size > 10_000_000:
        raise ValueError("Слишком большая копия")
    raw = path.read_bytes()
    if key not in (VEGA, BOTH):
        lines = [
            row
            for row in raw.splitlines()
            if b"2012" <= row[11:15] <= b"2015"
            and row[17:21].decode("ascii") in COLUMNS
        ]
        raw = b"".join(line + b"\n" for line in lines)
    if hashlib.sha256(raw).hexdigest() != HASH[key]:
        raise ValueError("Изменилась контрольная сумма " + key)
    return raw


def station(raw):
    grouped = {}
    for row in raw.splitlines():
        year, month = int(row[11:15]), int(row[15:17])
        column = row[17:21].decode()
        for d in range(calendar.monthrange(year, month)[1]):
            start = 21 + 8 * d
            raw_value = int(row[start : start + 5])
            if raw_value == -9999 or row[start + 6 : start + 7] != b" ":
                raise ValueError("Получена отсутствующая или сомнительная запись")
            value = Decimal(raw_value) / 10
            ident = date(year, month, d + 1).isoformat()
            grouped.setdefault(ident, {})[column] = value
    return grouped


def file(raw, kind):
    return {
        "data": base64.b64encode(raw).decode("ascii"),
        "sheet": 0,
        "kind": kind,
        "separator": "," if kind == "csv" else "auto",
        "encoding": "auto",
    }


def check_amounts(files, expected, mapping):
    result = process(
        json.dumps({"files": files, "mapping": mapping, "confirm_unit": True}).encode()
    )
    if not result["ok"]:
        raise ValueError(result["error"])
    output = result["comparison"]
    sheet = read_book(base64.b64decode(output["output"]["data"]))["Сверка"]
    actual = {k: (v, w, d) for k, _, _, _, v, w, d in sheet[1:]}
    if len(sheet) != len(expected) + 1 or actual != expected:
        raise ValueError("Разметка не совпала с фактическими суммами")
    return {
        "same": output["counts"][0],
        "mismatch": output["counts"][1],
        "left_only": output["counts"][2],
    }


def experiment(folder, group):
    if hashlib.sha256(WEIGHTS.read_bytes()).hexdigest() != SHA:
        raise ValueError("Изменились веса")
    v = checked(folder / VEGA, VEGA)
    if group == NY:
        # Сохранить оригинальные заголовки, годы и исходный порядок.
        text = checked(folder / BOTH, BOTH).splitlines()
        v = (
            b"\n".join(
                [text[0]] + [line for line in text[1:] if line.startswith(b"New York,")]
            )
            + b"\n"
        )
    records = list(csv.DictReader(v.decode().splitlines()))
    head = list(records[0])
    counts = {
        name: Counter() for name in ("baseline", "calendar", "periods", "adjusted")
    }
    logs = []
    for location in (SEA, NY, PARK, LGA, EWR):
        src = station(checked(folder / location, location))
        if len(src) != len(records) or set(src) != {r["date"] for r in records}:
            raise ValueError("Разное покрытие по дням")
        for selection in [None, 2012, 2013, 2014, 2015]:
            days = sorted(d for d in src if not selection or int(d[:4]) == selection)
            for keys in [("TMAX",), ("TMIN",), ("PRCP",), tuple(COLUMNS)]:
                rows = [[*keys, "DATE"]] + [
                    [*(src[d][key] for key in keys), d] for d in days
                ]
                out = workbook({"GHCN": rows})
                docs = [file(v, "csv"), file(out, "xlsx")]
                profile = [load(doc) for doc in docs]
                wanted = None
                if location == group and len(keys) == 1:
                    wanted = [
                        [head.index("date"), head.index(COLUMNS[keys[0]])],
                        [1, 0],
                    ]
                entry = {"location": location, "year": selection, "keys": list(keys)}
                for label, method in [
                    ("baseline", suggest),
                    ("calendar", dates),
                    ("periods", partial(dates, periods=True)),
                    ("adjusted", partial(dates, periods=True, adjusted=True)),
                ]:
                    proposal = method(*profile)
                    if proposal == wanted:
                        state = "accepted" if wanted else "refused"
                    elif proposal is None:
                        state = "missed"
                    else:
                        state = "wrong"
                    counts[label][state] += 1
                    entry[label] = state
                if wanted:
                    target = COLUMNS[keys[0]]
                    eligible = set(days)
                    expected = {}
                    for r in records:
                        ident = r["date"]
                        value = Decimal(r[target])
                        other = src[ident][keys[0]] if ident in eligible else None
                        expected[ident] = (
                            value,
                            other,
                            other - value if other is not None else None,
                        )
                    entry["reference"] = check_amounts(docs, expected, wanted)
                logs.append(entry)
    return {
        "inputs": HASH,
        "sha256": SHA,
        "source_days": len(records),
        "totals": counts,
        "cases": logs,
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    notes = {city: experiment(args.folder, city) for city in (SEA, NY)}
    for key, obs in notes.items():
        print(key, obs["totals"], flush=True)
    with args.out.open("x", encoding="utf8") as f:
        print(json.dumps(notes, indent=2, ensure_ascii=False), file=f)
