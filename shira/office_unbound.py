"""Проверка, не потерялась ли часть поручения при разборе.

Может только вернуть запрос уточнения. Не добавляет и не меняет цели.
"""

import re

import numpy as np

from . import office_request as p

# Только общий словарь категорий. Неизвестные имена и глаголы не входят
# в списки исключений, и конкретные искажения слов ASR не исправляются.
PADDING, KNOWN, FIELD, PREDICATE, NEGATIVE, BREAK, AND, AUX, MODIFIER, UNKNOWN = range(
    10
)
WINDOW = 3
N_CLASSES = UNKNOWN + 1
QUESTION = (
    "Не удалось разобрать все части задания. Что нужно проверить или подготовить? "
    "Укажи показатели и нужные документы. Ничего не запущено."
)
MINIMUM = 0.2
AUXILIARY = frozenset(
    [
        "учебная",
        "учебной",
        "учебное",
        "учебную",
        "учебного",
        "уточнения",
        "смену",
        "весь",
        "последнее",
        "последнюю",
        "последний",
        "новый",
        "новая",
        "новую",
        "копию",
        "широ",
        "привет",
        "пожалуйста",
        "сейчас",
        "сразу",
        "сначала",
        "еще",
        "все",
        "снова",
        "вот",
        "тоже",
        "вместе",
        "самый",
        "только",
        "просто",
        "меня",
        "мне",
        "да",
        "бы",
        "же",
        "по",
        "я",
        "ты",
        "он",
        "браузере",
        "браузера",
        "браузер",
        "районам",
        "бригадам",
        "поставок",
        "файл",
        "файлы",
        "директор",
        "директора",
        "коллег",
        "позициям",
        "проекта",
        "строки",
        "строкам",
        "компанией",
        "отправителя",
        "клиент",
        "три",
        "проекту",
        "проект",
        "результат",
        "никаких",
        "никакой",
        "никакого",
    ]
)
MODIFIERS = re.compile(
    r"(?:количеств|числ|общ|итогов|кратк|денежн|последн|полн|суммарн|нов|коротк|един|учебн)\w*"
)
VERBS = re.compile(
    r"(?:найд|найт|прочит|прочт|требу|посмотр|давай|взглян|перепроверь|увид|учти|разбери)\w*"
)
TITLES = {p.normal(item) for item in p.PROJECTS}


def category(w):
    w = p.INFLECTION.get(w, w)
    key = p.classify(w)
    if key in (1, 2, 3, 14):
        return FIELD
    if key in (4, 5, 6, 13, 15) or w in TITLES:
        return KNOWN
    if key in (9, 18):
        return BREAK
    if key == 7:
        return NEGATIVE
    if key == 8:
        return AND
    if key in (17, 19, 20) or w in AUXILIARY:
        return AUX
    if MODIFIERS.fullmatch(w):
        return MODIFIER
    if key in (10, 11) or VERBS.fullmatch(w):
        return PREDICATE
    return UNKNOWN


def classes(text):
    q = p.NEG_SEND.sub("", p.normal(text)).partition("если")[0]
    return [category(w) for w in p._words(q)]


def predicate(tokens):
    """Интерпретируемое сравнение. Нужен явный объект или вопрос."""
    previous = PADDING
    for i, t in enumerate(tokens):
        if t == UNKNOWN:
            if previous in (PREDICATE, UNKNOWN):
                return False
            if i + 1 == len(tokens) and previous in (AND, NEGATIVE):
                return False
        if t not in (MODIFIER, AUX):
            previous = t
    return True


def windows(tokens):
    x = np.asarray(tokens, np.uint8)
    padded = np.pad(x, (WINDOW, WINDOW))
    return np.lib.stride_tricks.sliding_window_view(padded, 2 * WINDOW + 1)[
        x == UNKNOWN
    ]


def probability(tokens, net):
    """Классифицируем лишь позиции со словом вне словаря, с общими весами."""
    if UNKNOWN not in tokens:
        return 0.0
    batch = windows(tokens)
    hidden = np.tanh(
        net["embedding"][np.arange(2 * WINDOW + 1), batch].sum(1) + net["bias"]
    )
    logit = (hidden @ net["output"] + net["offset"]).max()
    return float(1 / (1 + np.exp(-logit)))


def complete(text, net):
    """Проверка проводится на тех же фразах, которые получает разметчик.

    К этому моменту из команды уже выделено условие и раскрыты «все поля».
    Не угадываем пункт между двумя соединительными словами, в том числе
    потерянное в слитной речи название одного из показателей.
    """
    words = p._words(text)
    # Если граница перед «не» исчезла, корневое совпадение с названием
    # поля может развернуть запрет в положительную команду. Обратное
    # разбиение неоднозначно. Повторяем запрос без догадки о намерении.
    if any(
        w.endswith(suffix) and 1 <= p.classify(w[: -len(suffix)]) <= 6
        for w in words
        for suffix in ("не", "ни", "нее")
    ):
        raise p.Clarify(QUESTION)
    tokens = [category(w) for w in words]
    if UNKNOWN not in tokens:
        return
    # В перечислении нельзя потерять и последний пункт. «Почта с ...»
    # не является списком целей, а «заказы и ...» уже является.
    if any(
        tokens[i] == AND
        and 1 <= p.classify(words[i - 1]) <= 6
        and tokens[i + 1] == UNKNOWN
        for i in range(1, len(tokens) - 1)
    ):
        raise p.Clarify(QUESTION)
    if (
        not predicate(tokens)
        or any(
            left == AND and mid == UNKNOWN and right == AND
            for left, mid, right in zip(tokens, tokens[1:], tokens[2:])
        )
        or not probability(tokens, net) < MINIMUM
    ):
        raise p.Clarify(QUESTION)
