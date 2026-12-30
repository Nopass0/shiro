"""Тесты инверсии названий, ключей и отказов на обоих порядках файлов."""

from __future__ import annotations

import argparse
import json
from itertools import product
from pathlib import Path

from bench.office_intent_score import measure, report

# У каждой пары различные имена, одинаковая размерность, разный смысл.
PAIRS = [
    ("Плата за багаж", "Плата за доставку", "плату за багаж", "плату за доставку"),
    ("Цена до акции", "Цена после акции", "цену до акции", "цену после акции"),
    ("Доход чистый", "Доход валовый", "чистый доход", "валовый доход"),
    ("Расходы новые", "Расходы старые", "новые расходы", "старые расходы"),
    ("Премия водителя", "Премия механика", "премию водителя", "премию механика"),
    ("Скидка за стаж", "Скидка за объём", "скидку за стаж", "скидку за объём"),
    ("Цена в мае", "Цена в марте", "цену в мае", "цену в марте"),
    (
        "Надбавка за январь",
        "Надбавка за июль",
        "надбавку за январь",
        "надбавку за июль",
    ),
    ("Рекламные расходы", "Услуги печати", "рекламные расходы", "услуги печати"),
    ("Налог на имущество", "Налог на доход", "налог на имущество", "налог на доход"),
]


def cases():
    for (a, b, x, y), code in product(PAIRS, ("11", "12", "21", "22")):
        left = [f"{a} ₽", "Доплата ₽"]
        right = [f"{b} ₽", "Возвраты ₽"]
        if code[0] == "2":
            left.reverse()
        if code[1] == "2":
            right.reverse()
        l, r = "|".join(left), "|".join(right)
        for first, second, target in [(l, r, code), (r, l, code[::-1])]:
            i, j = (x, y) if first == l else (y, x)
            for ask in [
                f"Сопоставь {j} и {i}",
                f"{j} и {i} сможешь сравнить?",
                f"Сверь {j} из второго файла и {i} из первого",
                f"Сравни {j} справа и {i} слева. В письмо разницы больше 10 ₽",
                f"Сравни {i} и {j}. Рост больше 10 ₽",
                f"Сравни {i} и {j}. Снижение больше 10 ₽",
            ]:
                yield first, second, target, ask
            for invalid in [
                f"{j} из первого файла и {i} из второго",
                f"{j} и {i}. Рост больше 10 ₽",
                f"{j} и {i}. Снижение больше 10 ₽",
                f"{j} и {i}. Только во второй",
                f"{j} и {i}. Нет в первой",
                f"{j} и {i}. Сравнить в долларах",
                f"{j} и {i} из второго файла",
                f"{j} и {i}, в письмо разницы свыше 10 €",
                f"{j} и {i}, в письмо всё кроме расхождений",
                f"{j} и {i} и перешли в отдел",
                f"{j} или {i}",
            ]:
                yield first, second, "-", "Сверь " + invalid
        overlap = ["|".join(p) for p in [(f"{a} ₽", f"{b} ₽"), (f"{b} ₽", f"{a} ₽")]]
        for p, q in product(overlap, repeat=2):
            yield p, q, "-", f"Сравни {x} и {y}"
            yield p, q, "-", f"Сравни {y} и {x}"


def inspect(binary):
    unique = list(dict.fromkeys(cases()))
    results = {}
    for mode in ("ordered", "full"):
        observed = measure(binary, unique, mode)
        results[mode] = {k: v for k, v in observed.items() if k != "details"}
    for label in "abcd":
        results[label] = report(binary, Path(f"data/office-intent-{label}.tsv"))
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("binary", type=Path)
    print(json.dumps(inspect(p.parse_args().binary), ensure_ascii=False, indent=2))
