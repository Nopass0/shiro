"""Одно показанное сопоставление. Новый порядок файловых полей и незнакомые формы слов.

Две согласованные числовые серии создают настоящую неоднозначность по данным.
Для всех методов один тестовый CSV и один XLSX. Эталон задаёт генератор до
перестановки столбцов. Внешний драйвер Rust видит лишь заголовки, обозначения
единиц измерения и пример. Данные пользователя и микрофон не требуются.
"""

import argparse
import hashlib
import json
import math
import re
import subprocess
from collections import Counter, defaultdict
from pathlib import Path
from random import Random
from statistics import median

from bench.office_match_verify import request
from integrations.office.matching import WEIGHTS
from integrations.office.reconcile import SUFFIX, explicit_unit
from shira.deskwork.office import workbook

# Каждая строка включает две равноправные числовые серии. По обеим есть
# достаточные основания для выбора без запроса или примера пользователя.
PILOT = [
    (
        0,
        [
            "Ключ заказа",
            "Выручка магазина",
            "Заказ отдела",
            "Начисления отдела",
            "Выручка склада",
            "Начисления склада",
        ],
    ),
    (
        0,
        [
            "Номер посылки",
            "Оценка товаров",
            "Почтовая отметка",
            "Взносы получателя",
            "Оценка доставки",
            "Взносы отправителя",
        ],
    ),
    (
        0,
        [
            "Код приёмки",
            "Платёж мастерской",
            "Документ приёмки",
            "Сумма мастерской",
            "Платёж посредника",
            "Сумма посредника",
        ],
    ),
    (
        2,
        [
            "Партия ткани",
            "Удержания за ткань",
            "Запись партии",
            "Сумма удержаний",
            "Стоимость ткани",
            "Сумма оплат",
        ],
    ),
    (
        1,
        [
            "Талон продажи",
            "Оплата склада",
            "Доставка заказа",
            "Поступления филиала",
            "Оплата поставщика",
            "Поступления магазина",
        ],
    ),
    (
        3,
        [
            "Код резерва",
            "Вес партии на складе",
            "Заявка склада",
            "Масса груза по заявке",
            "Вес партии в пути",
            "Масса груза по акту",
        ],
    ),
    (
        6,
        [
            "Запись поступления",
            "Объём поставки утром",
            "Талон выдачи",
            "Запасы поставщика утром",
            "Объём поставки вечером",
            "Запасы поставщика вечером",
        ],
    ),
    (
        0,
        [
            "Номер расчётного счёта",
            "Сумма расчётов за вычетом скидки",
            "Код расчётного счёта",
            "Начисления за вычетом скидки",
            "Сумма расчётов за вычетом премии",
            "Начисления за вычетом премии",
        ],
    ),
]
# Заранее заданные формы слов. Меняется число или падеж.
INFLECT = {
    "Выручка": "Выручки",
    "Цена": "Цены",
    "магазина": "магазинов",
    "заказа": "заказов",
    "Заказ": "Заказы",
    "отдела": "отделов",
    "Начисления": "Начисление",
    "посылки": "посылок",
    "Оценка": "Оценки",
    "Взносы": "Взнос",
    "приёмки": "приёмок",
    "Платёж": "Платежи",
    "Сумма": "Суммы",
    "Документ": "Документы",
    "Удержания": "Удержание",
    "Стоимость": "Стоимости",
    "продажи": "продаж",
    "Оплата": "Оплаты",
    "Доставка": "Доставки",
    "Поступления": "Поступление",
    "резерва": "резервов",
    "Заявка": "Заявки",
    "Масса": "Массы",
    "партии": "партий",
    "Запись": "Записи",
    "Объём": "Объёмы",
    "Талон": "Талоны",
    "Запасы": "Запас",
}
GOOD = ["перестановка", "запись", "порядок слов", "склонение", "смешанное"]
BAD = [
    "единица отсутствует",
    "смена единицы",
    "двойник",
    "другое поле",
    "отрицание",
    "урезанное название",
    "суффикс",
    "похожее поле",
]
UNITS = [
    ("₽", "руб."),
    ("$", "USD"),
    ("€", "евро"),
    ("кг", "kg"),
    ("ч", "часов"),
    ("л", "литров"),
    ("шт", "штук"),
]


def modify(s, mode):
    words = s.split()
    if mode == "перестановка":
        return s
    if mode == "запись":
        return "_".join(words).upper()
    if mode in {"склонение", "смешанное"}:
        for i, w in enumerate(words):
            if w in INFLECT:
                words[i] = INFLECT[w]
                break
    if mode in {"порядок слов", "смешанное"}:
        return " ".join(words[1:]) + " · " + words[0].lower()
    return " ".join(words)


def table_parts(rng, names, unit, mode, problem):
    titles = []
    for side in range(2):
        key, value = names[side * 2 : side * 2 + 2]
        alt = names[4 + side]
        measure = unit[1 if mode in {"запись", "смешанное"} else 0]
        key, value = (modify(name, mode) for name in (key, value))
        # Внешняя формулировка может уже содержать суффикс. Каждая
        # отрицательная проба обязана действительно удалить обозначение.
        if explicit_unit(value) == unit[0]:
            value = SUFFIX.sub("", value).rstrip(" ,")
        fields = [
            (0, key),
            (1, f"{value} {measure}"),
            (2, f"{alt} {measure}"),
            (3, "Участок"),
            (4, "Код отделения"),
        ]
        if problem == side:
            if mode == "единица отсутствует":
                fields[1] = (1, value)
                if explicit_unit(value) != "":
                    raise ValueError("Не удалось убрать единицу")
            if mode == "смена единицы":
                fields[1] = (1, f"{value} " + ("₽" if unit[0] != "₽" else "€"))
            if mode == "двойник":
                fields[2] = (2, f"{value} ({measure})")
            if mode == "другое поле":
                fields[0] = (0, "Сводка очереди")
            if mode == "отрицание":
                fields[1] = (1, f"не {value} {measure}")
            if mode == "урезанное название":
                fields[0] = (0, key.split()[0])
            if mode == "суффикс":
                fields[1] = (1, f"{value} 2 {measure}")
            if mode == "похожее поле":
                fields[1] = (1, f"{value} за месяц {measure}")
                fields[2] = (2, f"{value} за год {measure}")
        rng.shuffle(fields)
        titles.append(fields)
    return titles


def unpack(titles):
    return [[h for _, h in side] for side in titles], [
        [next(i for i, (v, _) in enumerate(side) if v == x) for x in (0, 1)]
        for side in titles
    ]


def materialize(rng, fields):
    data = [[h for _, h in c] for c in fields]
    rows = [[], []]
    for i in range(16):
        values = [
            f"S{rng.randrange(1_000_000):06d}-{i}",
            rng.randint(50, 1500),
            rng.randint(5, 500),
            str(i % 4),
            f"U-{i % 3}",
        ]
        for side in range(2):
            fresh = values.copy()
            if side == 1:
                fresh[1] += 1 if i % 9 == 0 else 0
                fresh[2] += 1 if i % 8 == 0 else 0
            rows[side].append([str(fresh[x]) for x, _ in fields[side]])
    rng.shuffle(rows[1])
    return "".join(
        ";".join(r) + "\r\n" for r in [data[0], *rows[0]]
    ).encode(), workbook({"Итог": [data[1], *rows[1]]})


def exact(x, chosen, y, normalize=lambda s: s.strip().casefold()):
    result = []
    for train, pair, test in zip(x, chosen, y, strict=True):
        columns = []
        for role, col in enumerate(pair):
            prev = train[col]
            target = normalize(prev)
            unit = explicit_unit(prev)
            if unit is None or (role == 1 and not unit):
                return
            winners = [
                i
                for i, h in enumerate(test)
                if explicit_unit(h) == unit and normalize(h) == target
            ]
            if len(winners) != 1:
                return
            columns.append(winners[0])
        if columns[0] == columns[1]:
            return
        result.append(columns)
    return result


def canon(label):
    return tuple(
        sorted(
            w
            for w in re.findall(r"[a-zа-яё0-9]+", label.casefold().replace("ё", "е"))
            if not explicit_unit(w)
        )
    )


def wire(x, chosen, y):
    lines = ["\t".join(str(j) for c in chosen for j in c)]
    for headers in x + y:
        line = []
        for s in headers:
            unit = explicit_unit(s)
            line.append(s + "\x1f" + (unit if unit is not None else "?"))
        lines.append("\t".join(line))
    return "\n".join(lines) + "\n"


def summarize(entries):
    methods = entries[0]["out"]
    result = {}
    for method in methods:
        count = Counter()
        for row in entries:
            out = row["out"][method]
            if out and row["wanted"] == out:
                count["exact"] += 1
            elif out:
                count["wrong"] += 1
            elif row["wanted"]:
                count["miss"] += 1
            else:
                count["refused"] += 1
        result[method] = {k: count[k] for k in ("exact", "wrong", "miss", "refused")}
    return result


def challenge(path):
    cases = []
    for line in path.read_text(encoding="utf8").splitlines():
        u, *titles = line.split("\t")
        assert len(titles) == 8
        unit = next(i for i, x in enumerate(UNITS) if x[0] == u)
        cases.append((unit, titles))
    return cases


def exercise(executable, names, seed, cycles, blind=False):
    rng = Random(seed)
    rows = []
    trials = []
    valid = ["перестановка", "внешняя пара"] if blind else GOOD
    invalid = BAD.copy()
    if blind:
        invalid.remove("урезанное название")
    modes = valid + invalid
    for _ in range(cycles):
        for u, schema in names:
            for mode in modes:
                unit = UNITS[u]
                labels = list(schema)
                if blind:
                    labels = labels[:4] + ["Отменённые работы", "Исключённые операции"]
                elif rng.choice((0, 1)):
                    labels[1], labels[4] = labels[4], labels[1]
                    labels[3], labels[5] = labels[5], labels[3]
                train = table_parts(rng, labels, unit, "перестановка", None)
                if mode == "внешняя пара":
                    labels[:4] = schema[4:8]
                test = table_parts(
                    rng, labels, unit, mode, rng.randrange(2) if mode in BAD else None
                )
                x, chosen = unpack(train)
                y, expected = unpack(test)
                answer = request(*materialize(rng, test))
                if not answer["ok"] and "однозначно" not in answer["error"]:
                    raise ValueError(answer["error"])
                trials.append(wire(x, chosen, y))
                rows.append(
                    {
                        "mode": mode,
                        "x": x,
                        "choice": chosen,
                        "y": y,
                        "wanted": expected if mode in valid else None,
                        "out": {
                            "stock": answer.get("suggestion"),
                            "exact": exact(x, chosen, y),
                            "tokens": exact(x, chosen, y, canon),
                        },
                    }
                )
    bench = subprocess.run(
        [str(executable.resolve())],
        text=True,
        capture_output=True,
        input="".join(trials),
        check=True,
    )
    latency = defaultdict(list)
    for row, line in zip(rows, bench.stdout.splitlines(), strict=True):
        ok, decided, fit, predict, cosine, stems = line.split("\t")
        row["fit"] = ok == "true"
        for k, v in [("fit", fit), ("predict", predict)]:
            latency[k].append(int(v) / 1000)
        for method, selection in [
            ("stems", stems),
            ("cosine", cosine),
            ("online", decided),
        ]:
            cur = None
            if selection != "-":
                a, b, c, d = map(int, selection.split(","))
                cur = [[a, b], [c, d]]
            row["out"][method] = cur
    result = {
        "seed": seed,
        "schemas": len(names),
        "cycles": cycles,
        "tasks": len(rows),
        "fit_count": sum(r["fit"] for r in rows),
        "weights_sha256": hashlib.sha256(WEIGHTS.read_bytes()).hexdigest(),
        "rust_sha256": hashlib.sha256(
            Path("src/deskwork/sheet/compare/memory.rs").read_bytes()
        ).hexdigest(),
        "score": summarize(rows),
        "by_mode": {
            mode: summarize([r for r in rows if r["mode"] == mode]) for mode in modes
        },
        "us": {
            label: {
                "p50": round(median(values), 2),
                "p95": round(sorted(values)[math.ceil(len(values) * 0.95) - 1], 2),
                "max": round(max(values), 2),
            }
            for label, values in latency.items()
        },
    }
    return result, rows


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("executable", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--details", type=Path)
    p.add_argument("--external", type=Path)
    p.add_argument("--seed", type=int, default=562931)
    p.add_argument("--cycles", type=int, default=1)
    args = p.parse_args()
    score, raw = exercise(
        args.executable,
        challenge(args.external) if args.external else PILOT,
        args.seed,
        args.cycles,
        bool(args.external),
    )
    if args.external:
        score["external_sha256"] = hashlib.sha256(
            args.external.read_bytes()
        ).hexdigest()
    args.output.write_text(
        json.dumps(score, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    if args.details:
        args.details.write_text(
            json.dumps(raw, ensure_ascii=False, indent=1), encoding="utf-8"
        )
    print(score["score"], score["us"])
