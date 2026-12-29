"""Small, optional reading corrections for unmarked Russian speech.

Only the spoken copy is changed. Non-ambiguous ё readings come from an
offline-filtered RUAccent table. More ambiguous cases are restricted to
local grammatical contexts. Explicit plus and acute accents take priority.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np

from .pronounce import key

SHA256 = "4b665e30b5e8336cb10447acb5af66627987933f3efd394c052f73e771fb92e1"
SIZE = 74137
COMMON = {
    "ее": "её",
    "объем": "объём",
    "подъем": "подъём",
    "сохранен": "сохранён",
    "такая": "так+ая",
    "почту": "п+очту",
    "устали": "уст+али",
    "побегу": "побег+у",
    "бегу": "бег+у",
    "пора": "пор+а",
}


def _words(s):
    return frozenset(s.split())


PREPOSITION = _words(
    "от до у около вблизи возле мимо после без внутри вдоль из для кроме "
    "вместо вне середина середины центре центр краю краем край края ширина "
    "ширину размер высоту высота границы границу начало начала начале конец "
    "конца конце название заголовок заголовка заголовке тема тему темы текст "
    "текста тембр разбор чтение проверка карта карту карте карты часть части "
    "поле берега берег теме темой углу угол краев краёв размеру размере месте "
    "повод шрифт одного два две три четыре оба обе содержание содержимое "
    "содержимого смещение продолжение открытия закрытия окончание окончания "
    "пределы насчёт насчет относительно близ вокруг"
)
ENDING = {
    "слова": "сл+ова",
    "поля": "п+оля",
    "адреса": "+адреса",
    "берега": "б+ерега",
    "края": "кр+ая",
    "окна": "окн+а",
    "острова": "+острова",
    "письма": "письм+а",
    "игры": "игр+ы",
    "голоса": "г+олоса",
    "года": "г+ода",
    "города": "г+орода",
    "строки": "строк+и",
    "цвета": "цв+ета",
    "числа": "числ+а",
    "дома": "д+ома",
    "дела": "д+ела",
    "вечера": "в+ечера",
    "утра": "утр+а",
    "счета": "счёта",
    "часа": "ч+аса",
}
ADJECTIVE = re.compile(r"[а-яё]+(?:ого|его|ей|ой)")
LEADING = {"с", "со", "из", "у", "до", "от", "возле", "мимо", "около", "вдоль", "без"}
TIME = _words(
    "час часа часов два три четыре пять шесть семь восемь девять десять "
    "одиннадцать двенадцать пол половина первого второго третьего четвёртого "
    "пятого шестого седьмого восьмого девятого десятого одиннадцатого "
    "двенадцатого двух трёх четырех четырёх пяти шести семи восьми девяти "
    "десяти одиннадцати двенадцати"
)
INTENSIVE = _words(
    "начала конца края центра основания утра вечера дома берега окна верха "
    "низа входа выхода леса моря угла"
)
SINGULAR = _words(
    "этого прошлого позапрошлого нового будущего текущего следующего "
    "предыдущего первого каждого последнего"
)
ALL = _words(
    "готово получилось исправлено сохранено сработало открылось осталось "
    "совпало интереснее проще равно ещё еще таки ясно понятно идёт идет решено "
    "вышло сделано было будет сломано запомнила запомню вижу поняла "
    "исправила сохранила проверила проверю решила знаю узнаю покажу покажем "
    "слышно собрано собрала сошлось нашла закончилось изменилось "
    "двигается началось получится заработало работает думаю говорю заново "
    "время же"
)


def lookup(path):
    """Map a fixed-width dictionary lazily. The installer checks its SHA-256."""
    if path is None:
        return None
    q = Path(path)
    if not q.is_file() or q.stat().st_size != SIZE * 8:
        return None
    return np.memmap(q, mode="r", dtype="<u8")


def restored(word, index):
    if "е" not in word or "ё" in word or len(word) >= 64:
        return word
    code = key(word)
    i = int(index.searchsorted(np.uint64(code)))
    if i < len(index):
        pos = int(index[i]) - code
        if 0 <= pos < len(word) and word[pos] == "е":
            return word[:pos] + "ё" + word[pos + 1 :]
    return word


def lexical(words, i, index):
    word = words[i]
    prev = words[i - 1] if i else ""
    left = words[i - 2] if i >= 2 else ""
    following = words[i + 1] if i + 1 < len(words) else ""
    after = words[i + 2] if i + 2 < len(words) else ""
    if word == "все" and (
        (following in ALL and prev not in {"мы", "вы", "они", "здесь", "тут", "люди"})
        or (
            not following
            and prev in {"и", "вот", "это", "сделала", "проверила", "поняла", "сказала"}
        )
        or (following == "на" and after in {"месте", "своём", "своем"})
        or (
            following == "обязательно"
            and after in {"наладится", "получится", "сложится"}
        )
        or (following == "сначала" and not after)
        or (following == "как" and after == "есть")
        or (following == "и" and after in {"было", "есть", "будет"})
        or (
            following == "на"
            and after == "своих"
            and i + 3 < len(words)
            and words[i + 3] == "местах"
        )
        or (following in {"верно", "правильно", "хорошо"} and i + 2 == len(words))
    ):
        return "всё"
    if word == "самого" and (
        (prev in LEADING and following in INTENSIVE)
        or following.endswith(("ого", "его"))
    ):
        return "с+амого"
    if word == "пора" and (
        prev in {"кожная", "закупоренная", "расширенная"} or following == "кожи"
    ):
        return "п+ора"
    if (
        word == "почту"
        and following == "за"
        and i + 2 < len(words)
        and words[i + 2] in {"честь", "благо", "счастье"}
    ):
        return "почт+у"
    if word == "устали" and prev == "без":
        return "+устали"
    if word == "бегу" and prev in {"по", "к"}:
        return "б+егу"
    if word == "побегу" and prev in {"по", "к", "этому"}:
        return "поб+егу"
    if word in {"нем", "чем", "моем", "твоем", "своем", "всем"} and prev in {
        "о",
        "в",
        "на",
        "при",
    }:
        return word.replace("е", "ё")
    if word == "нее" and prev in {
        "в",
        "на",
        "из",
        "для",
        "без",
        "у",
        "за",
        "про",
        "от",
        "до",
        "после",
        "через",
        "с",
    }:
        return "неё"

    if word == "дома" and prev in {
        "я",
        "ты",
        "он",
        "она",
        "уже",
        "мы",
        "они",
        "живу",
        "живёт",
        "живет",
        "живём",
        "живем",
        "сидим",
        "сижу",
        "работаю",
        "работает",
        "остаться",
        "остались",
        "был",
        "была",
        "были",
        "буду",
        "будем",
        "будешь",
        "сейчас",
    }:
        return "д+ома"
    if word == "таки" and prev in {"все", "всё"}:
        return "т+аки"
    if word in ENDING:
        governing = left if ADJECTIVE.fullmatch(prev) and prev != "одного" else prev
        if i >= 3 and ADJECTIVE.fullmatch(left) and ADJECTIVE.fullmatch(prev):
            governing = words[i - 3]
        if word == "часа" and prev in {"два", "три", "четыре", "оба"}:
            return "час+а"
        if word in {"утра", "вечера"} and prev in TIME:
            return ENDING[word]
        if word == "года" and prev in SINGULAR:
            return "г+ода"
        if governing in PREPOSITION or (
            governing in {"с", "со"}
            and word
            in {
                "берега",
                "края",
                "острова",
                "поля",
                "игры",
                "адреса",
                "письма",
                "утра",
                "вечера",
            }
        ):
            return ENDING[word]
    return COMMON.get(word) or restored(word, index)


def normalize(normalized, index):
    """Read one punctuation-delimited clause without crossing its boundary."""
    if index is None:
        return normalized

    def clause(m):
        raw = m[0].split(" ")
        words = [w.replace("+", "") for w in raw]
        return " ".join(
            w if "+" in w or not w else lexical(words, i, index)
            for i, w in enumerate(raw)
        )

    normalized = re.sub(
        r"(^|[.?!] )все(?=, (?:хватит|стоп|готово|я сдаюсь)\b)", r"\1всё", normalized
    )
    return re.sub(r"[а-яё+ ]+", clause, normalized)
