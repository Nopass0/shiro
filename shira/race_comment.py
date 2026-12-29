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


_SCENE = re.compile(
    r"\b(?:беж\w*|бег\w*|ворот\w*|трасс\w*|игр\w*|слалом\w*|"
    r"пов[ао]р[ао]\w*|рули\w*|прыж\w*|прыг\w*|планк\w*|забег\w*|"
    r"поверн\w*|полос\w*|финиш\w*|гонк\w*|скорост\w*|быстр\w*|"
    r"медлен\w*|темп\w*|препятств\w*|ударил\w*|столк\w*|маршрут\w*|"
    r"прошл[аи]|заезд\w*|тормоз\w*|бирюзов\w*|янтарн\w*|черед\w*)\b"
)
_DEICTIC = re.compile(
    r"\b(?:здесь|тут|впереди|дальше|сейчас|остал\w*|там|эти цвета|этих цветов)\b"
)


def relevant(text, value):
    """Select only the relevant group of live facts for a text-only reply."""
    counters(value)  # Validate even when no facts are needed.
    q = clean(text)
    if not _SCENE.search(q) and not _DEICTIC.search(q):
        return ""
    passed, jumps, contacts, colour, switch, ticks = value
    fields = ["Слалом, бег пешком."]
    if re.search(r"\b(?:пры\w*|касани\w*|планк\w*|удар\w*|столк\w*)\b", q):
        fields.append(f"Прыжков {jumps}, касаний планки {contacts}.")
    if re.search(r"\b(?:скорост\w*|быстр\w*|медлен\w*|темп\w*|врем\w*|секунд\w*)\b", q):
        fields.append(f"За {ticks // 20} с пройдено {passed} из 6 ворот.")
    if re.search(r"\b(?:цвет\w*|выбор\w*|черед\w*|бирюзов\w*|янтарн\w*)\b", q):
        target = "янтарные" if colour else "бирюзовые"
        plan = "чередовать" if switch else "сохранить"
        fields.append(f"Цель — {target} ворота, задание — {plan} цвет.")
    if len(fields) == 1:
        fields.append(f"Впереди ворот — {6 - passed}.")
    return " ".join(fields)
