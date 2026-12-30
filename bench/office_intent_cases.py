"""Разработческие проверки. Формулировки и их ответы известны разработчику."""

import argparse
import json
from itertools import product
from pathlib import Path

from bench.office_intent_score import measure


def rows_for_review():
    groups = [
        ("Цена ₽", "Тариф ₽", "цену", "тариф", "тарифом"),
        ("Надбавка ₽", "Выплачено ₽", "надбавку", "выплачено", "выплаченным"),
        ("Вес нетто кг", "Масса груза кг", "вес нетто", "масса груза", "массой груза"),
        (
            "Количество шт",
            "Фактически получено шт",
            "количество",
            "фактически получено",
            "фактически полученным",
        ),
        (
            "Цена с налогом ₽",
            "Сумма заказа ₽",
            "цену с налогом",
            "сумма заказа",
            "суммой заказа",
        ),
        (
            "Расход за смену л",
            "По счётчику л",
            "расход за смену",
            "по счётчику",
            "по счётчику",
        ),
        (
            "Время прибытия ч",
            "Длительность перевозки ч",
            "время прибытия",
            "длительность перевозки",
            "длительностью перевозки",
        ),
        (
            "Расходы на аренду €",
            "Оплата офиса €",
            "расходы на аренду",
            "оплата офиса",
            "оплатой офиса",
        ),
        ("Отгружено шт", "Получено шт", "отгрузили", "получили", "полученными"),
        ("Комиссия ₽", "Сбор ₽", "комиссию", "сбор", "сбором"),
    ]
    rows = []
    for (a, b, x, y, z), order in product(groups, ("11", "12", "21", "22")):
        left = [a, "Количество шт" if a != "Количество шт" else "Цена ₽"]
        right = [b, "Возвращено ₽"]
        if order[0] == "2":
            left.reverse()
        if order[1] == "2":
            right.reverse()
        qs = [
            (f"Сверь {x} и {y}", order),
            (f"Проверь, совпадает ли {x} с {z}", order),
            (f"Сравни {x} и {y}, в письмо только дубли", order),
            (f"Сопоставь {x} и {y} и отправь в бухгалтерию", "-"),
            (f"Сопоставь {x} и {y} за январь", "-"),
            (f"Сопоставь {x} или {y}", "-"),
            (f"Сопоставь {x} и {y}, кроме первого", "-"),
            (f"Не сравнивай {x} и {y}", "-"),
            (f"Сверь {x} на складе и {y}", "-"),
            (f"Сверь {x} и {y} из первого файла", "-"),
            (f"Сверь {x} и {y} по номерам клиентов", "-"),
        ]
        for ask, gold in qs:
            rows.append(["|".join(left), "|".join(right), gold, ask])
        for ask in [f"Сверь {x} и {y}", f"Проверь, совпадает ли {x} с {z}"]:
            rows.append([f"{a}|{a}", "|".join(right), "-", ask])
            rows.append(["|".join(left), f"{b}|{b}", "-", ask])
    # При равных названиях их перестановка не меняет задачу.
    # Оставляем один экземпляр каждого набора полей, команды и ответа.
    return list(dict.fromkeys(tuple(r) for r in rows))


def inspect(binary):
    rows = rows_for_review()
    return {
        mode: {k: v for k, v in measure(binary, rows, mode).items() if k != "details"}
        for mode in ("direct", "forms", "full")
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    args = parser.parse_args()
    print(json.dumps(inspect(args.binary), ensure_ascii=False, indent=2))
