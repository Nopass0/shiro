"""Новые адреса и сходно звучащие отвлекающие реплики. Все заявки вымышленные."""

from __future__ import annotations

from random import Random

from .grid_speech import MODES, NUMS, SPEAKERS

VOICES = (*SPEAKERS, "vits0", "vits1")
FIELDS = (
    "Цена",
    "Итог",
    "Итого",
    "Сумма",
    "К оплате",
    "Остаток",
    "Долг",
    "Выручка",
    "Оплата",
    "Доход",
    "Расход",
    "Продажи",
    "Возврат",
    "Скидка",
    "Налог",
)


def fresh(seed, speaker):
    rng = Random(seed + VOICES.index(speaker) * 65537)
    positive = list(FIELDS) + rng.sample(FIELDS, 9)
    rng.shuffle(positive)
    for i in range(48):
        valid = i % 2 == 0
        j = i // 2
        length = 4 + (j % 6) if valid else rng.randint(4, 7)
        code = "".join(rng.choices("0123456789", k=length))
        if j % 4 == 0:
            code = "00" + code[2:]
        elif j % 4 == 1:
            code = code[:2] + code[1] + code[3:]
        if code == "003291":
            code = "003297"
        sep = rng.choice((" ", ", "))
        nums = [NUMS[int(x)] for x in code]
        s = sep.join(nums)
        label = positive[j] if valid else rng.choice(FIELDS)
        key = rng.choice(("заявка", "номер", "строка"))
        col = rng.choice(("столбец", "колонка"))
        a = f"{key} {s}"
        b = f"{col} {label.lower()}"
        text = f"{a}, {b}" if rng.getrandbits(1) else f"{b}, {a}"
        if not valid:
            text = (
                f"{key} {sep.join(nums[:3])}, {b}",
                f"{b}, {key} {sep.join((nums * 3)[:10])}",
                f"{key} не {s}, {b}",
                f"не {a}, {b}",
                f"{a}, {col} сумма или долг",
                f"{a}, {col} сцена",
                f"{a}, {col} доска",
                f"{a}, {col} налоговый",
                f"{a}, {col} итоги",
                f"{a}, {col} скидки",
                f"{a}, {col} уценка",
                f"{a}, {b}, отправь письмо",
                f"{a}, {b}, нет, отмени",
                f"{a}, {b}, удали",
                f"{key} {nums[0]} сто {sep.join(nums[1:])}, {b}",
                f"{b}, {key} десять {s}",
                f"{b}, {key} {nums[0]} или {s}",
                f"{b}, {key} восемнадцать {s}",
                f"в строке {s} был другой {b}",
                f"{a} или номер {sep.join(reversed(nums))}, {b}",
                f"сколько стоит {b}",
                f"{a}, код не знаю",
                f"{key} ноль семь, {b}, не открывай",
                f"укажи {b} внизу таблицы",
            )[j]
        text = text.capitalize() + "."
        if speaker == "cl15":
            text = text.replace("ноль", "н+оль").replace("итого", "ит+ого")
        yield {
            "id": i,
            "speaker": speaker,
            "text": text,
            "target": [code, label] if valid else None,
            "mode": MODES[(i + (j // 2)) % 4],
            "scale": (1.05, 0.89, 1.0, 1.08)[(i + (j // 2)) % 4],
            "seed": rng.randrange(200000, 999999),
        }


FOILS = ("cl15", "denis", "natasha", "dmitri")


def neighbors(seed, speaker):
    """Контроль близких терминов после первого независимого прогона."""
    rng = Random(seed + FOILS.index(speaker) * 821)
    labels = [
        "цена",
        "сцена",
        "цены",
        "цену",
        "стена",
        "сена",
        "долг",
        "долги",
        "оплата",
        "оплаты",
        "сумма",
        "сумки",
        "скидка",
        "скидки",
        "итого",
        "итоги",
    ]
    for i in range(32):
        label = labels[i // 2]
        n = "".join(rng.choices("0123456789", k=rng.randint(4, 7)))
        if i % 2 == 0:
            n = "0" + n[1:]
        question = rng.choice(("номер", "заявка", "строка"))
        field = rng.choice(("столбец", "колонка"))
        digits = rng.choice((" ", ", ")).join(NUMS[int(x)] for x in n)
        a, b = question + " " + digits, field + " " + label
        text = (f"{b}, {a}" if i % 2 else f"{a}, {b}").capitalize() + "."
        if speaker == "cl15":
            text = text.replace("ноль", "н+оль").replace("итого", "ит+ого")
        yield {
            "id": i,
            "speaker": speaker,
            "text": text,
            "target": [n, label.capitalize()] if label.capitalize() in FIELDS else None,
            "mode": MODES[i % 4],
            "scale": rng.choice((0.96, 1.06, 1.0)),
            "seed": rng.randrange(200000, 999999),
        }
