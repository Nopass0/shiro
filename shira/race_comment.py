"""Convert a fixed array of simulator counters to short-lived chat context."""

import re

from .language import clean


def counters(value):
    limits = (6, 460, 460, 1, 1, 460)
    if not (
        isinstance(value, list)
        and len(value) == len(limits)
        and all(
            type(n) is int and 0 <= n <= limit
            for n, limit in zip(value, limits, strict=True)
        )
    ):
        raise ValueError("expected six valid slalom counters")
    passed, jumps, contacts, colour, switch, ticks = value
    where = "янтарные" if colour else "бирюзовые"
    instruction = "после ворот менять цвет" if switch else "держать выбранный цвет"
    return (
        "Снимок на момент вопроса. Идёт учебный слалом. Ты ведёшь бегуна. "
        f"Пройдено ворот {passed} из 6, осталось {6 - passed}. Цель — {where} ворота. "
        f"План — {instruction}. Прыжков {jumps}. Касаний планки {contacts}. "
        f"Игровое время {ticks // 20} с. Ответь коротко. Не утверждай, что выполнила новые действия."
    )


def sound_question(text):
    q = clean(text)
    if re.fullmatch(
        r"(?:широ )?(?:что (?:сейчас )?(?:ты )?(?:слышишь|слышно|слышала)(?: сейчас)?|что за звук|какие звуки (?:ты )?слышишь)",
        q,
    ):
        return q
    return None
