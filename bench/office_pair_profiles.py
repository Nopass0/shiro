"""Проверка второго явно исправленного набора заголовков и отказа на смесях.

Ожидаемая роль задаётся до перестановки столбцов. На вход модели не передаются
значения строк или имена файлов. Две таблицы на вариант, два примера и запрос.
"""

import argparse
import hashlib
import json
import re
import subprocess
from collections import Counter
from pathlib import Path
from random import Random
from statistics import median

from bench.office_pair_memory import (
    BAD,
    UNITS,
    challenge,
    summarize,
    table_parts,
    unpack,
    wire,
)
from integrations.office.reconcile import UNITS as UNIT_WORDS

SOURCES = [Path(f"data/office-pair-aliases{suffix}.tsv") for suffix in ("", "-b")]


def variants(rng, schema, unit):
    # В названии вроде «литров по чекам» единица стоит в начале. Генератор
    # изменяет только единицу после удаления всех её прежних обозначений.
    schema = [
        re.sub(UNIT_WORDS[unit[0]], "", name, flags=re.IGNORECASE).strip(" ,.")
        if i % 2
        else name
        for i, name in enumerate(schema)
    ]
    a = schema[:4] + ["Отменённые работы", "Исключённые операции"]
    b = schema[4:] + a[-2:]

    def pair(names):
        return table_parts(rng, names, unit, "перестановка", None)

    x = pair(a)
    y = pair(b)
    # Точное повторение позиции ничего не доказывает. У каждой попытки новая
    # перестановка и другая пара лишних колонок, которых при обучении не было.
    for label, base in [("первая", a), ("вторая", b)]:
        vals = pair(base)
        for side in vals:
            side += [(5, "Часть архива"), (6, f"Корректировка {unit[0]}")]
            rng.shuffle(side)
        yield x, y, vals, label, None
        for kind in BAD:
            if kind == "урезанное название":
                continue
            for k in [0, 1]:
                v = table_parts(rng, base, unit, kind, k)
                yield x, y, v, kind, k * 2 + int(kind != "другое поле")
    for i in [0, 1]:
        mix = [pair(a)[0], pair(b)[1]] if not i else [pair(b)[0], pair(a)[1]]
        # Если сторона поменяла систему учёта раньше второй, для неё останутся
        # старые подписи. Обе выгрузки пока относятся к одной задаче.
        yield x, y, mix, "разные стороны", None
    combined = pair(a)
    extra = pair(b)
    for k in [0, 1]:
        combined[k] += [(i + 5, s) for i, s in extra[k] if i < 2]
        rng.shuffle(combined[k])
    yield x, y, combined, "обе схемы", None
    # Непоказанные сочетания. Слева остался старый макет, справа уже новый
    # либо наоборот. В каждой такой паре портим ровно одну сторону.
    for left, right in [(a, b), (b, a)]:
        for kind in BAD:
            if kind == "урезанное название":
                continue
            for k in (0, 1):
                broken = [
                    table_parts(rng, base, unit, kind, k)[i]
                    for i, base in enumerate((left, right))
                ]
                yield (
                    x,
                    y,
                    broken,
                    "новая пара, " + kind,
                    k * 2 + int(kind != "другое поле"),
                )


def index(value):
    if value == "-":
        return None
    a, b, c, d = map(int, value.split(","))
    return [[a, b], [c, d]]


def exercise(executable, seed):
    rng = Random(seed)
    jobs = []
    trials = []
    for path in SOURCES:
        for num, (unit, names) in enumerate(challenge(path)):
            for x, y, z, kind, changed in variants(rng, names, UNITS[unit]):
                old, m1 = unpack(x)
                new, m2 = unpack(y)
                target, expected = unpack(z)
                trials.append(wire(old, m1, []) + wire(new, m2, target))
                jobs.append(
                    {
                        "path": path.name,
                        "index": num,
                        "kind": kind,
                        "field": changed,
                        "wanted": expected
                        if kind in {"первая", "вторая", "разные стороны"}
                        else None,
                    }
                )
    bench = subprocess.run(
        [str(executable.resolve()), "--profiles"],
        text=True,
        capture_output=True,
        input="".join(trials),
        check=True,
    )
    lat_fit, lat_predict = [], []
    for j, s in zip(jobs, bench.stdout.splitlines(), strict=True):
        add, n, old, new, both, before, reason, fit, test, mixed = s.split("\t")
        j["n"] = int(n)
        assert j["n"] == 1 + int(add == "true")
        j["mask_before"] = int(before)
        j["mask_after"] = int(reason)
        j["out"] = {
            "first": index(old),
            "last": index(new),
            "combined": index(both),
            "same_task": index(mixed),
        }
        lat_fit.append(int(fit) / 1000)
        lat_predict.append(int(test) / 1000)
    masks = Counter(j["mask_before"] for j in jobs if j["kind"] == "первая")
    negatives = [j for j in jobs if j["field"] is not None]
    newly_mixed = [j for j in negatives if j["kind"].startswith("новая пара, ")]

    def stats(numbers):
        return {
            "p50": round(median(numbers), 1),
            "p95": round(sorted(numbers)[int(0.95 * len(numbers))], 1),
        }

    result = {
        "seed": seed,
        "inputs": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in SOURCES},
        "model_sha256": hashlib.sha256(
            Path("models/office-fields.bin").read_bytes()
        ).hexdigest(),
        "tasks": len(jobs),
        "profiles_added": sum(1 for j in jobs if j["kind"] == "первая" and j["n"] == 2),
        "masks_before": dict(masks),
        "damaged_fields": len(negatives),
        "new_mixed": summarize(newly_mixed),
        "found_issue": sum(
            1
            for j in negatives
            if j["mask_after"] < 16 and j["mask_after"] & (1 << j["field"])
        ),
        "exact_issue": sum(
            1 for j in negatives if j["mask_after"] == (1 << j["field"])
        ),
        "by_mode": {
            mode: summarize([j for j in jobs if j["kind"] == mode])
            for mode in sorted({j["kind"] for j in jobs})
        },
        "score": summarize(jobs),
        "us": {"add": stats(lat_fit), "predict": stats(lat_predict)},
    }
    return result, jobs


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("executable", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--seed", type=int, default=1001846)
    p.add_argument("--details", type=Path)
    args = p.parse_args()
    result, jobs = exercise(args.executable, args.seed)
    for path, obj in [(args.out, result), (args.details, jobs)]:
        if path:
            path.write_text(
                json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
            )
    print(result["score"], result["us"])
