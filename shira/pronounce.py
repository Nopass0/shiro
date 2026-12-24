"""Russian text front-end. Single paged, sorted stress table. No model downloads."""

from __future__ import annotations

import hashlib
import re
from functools import lru_cache
from pathlib import Path

import numpy as np

ALPHABET = "абвгдеёжзийклмнопрстуфхцчшщъыьэюя"
SYMBOLS = {
    " ": 0,
    "_": 1,
    ":": 2,
    **{c: i + 3 for i, c in enumerate(ALPHABET)},
    ".": 36,
    "!": 37,
    "?": 38,
    ",": 39,
    "+": 40,
}
DIGITS = "ноль один два три четыре пять шесть семь восемь девять десять одиннадцать двенадцать тринадцать четырнадцать пятнадцать шестнадцать семнадцать восемнадцать девятнадцать".split()
TENS = "- - двадцать тридцать сорок пятьдесят шестьдесят семьдесят восемьдесят девяносто".split()
HUNDREDS = (
    "- сто двести триста четыреста пятьсот шестьсот семьсот восемьсот девятьсот".split()
)
VOWELS = set("аеиоуыэюяё")
SPECIAL = dict(
    шира="ш+ира",
    ширу="ш+иру",
    ширы="ш+иры",
    шире="ш+ире",
    широй="ш+ирой",
    браузер="бр+аузер",
    онлайн="онл+айн",
    письма="п+исьма",
    входящих="вход+ящих",
    почте="п+очте",
    доски="доск+и",
    минут="мин+ут",
    новые="н+овые",
    включи="включ+и",
    звонит="звон+ит",
    запомнила="зап+омнила",
    проверю="пров+ерю",
    выбери="в+ыбери",
    параметры="пар+аметры",
    готово="гот+ово",
    поняла="понял+а",
    покажу="покаж+у",
    нашла="нашл+а",
    загрузки="загр+узки",
    введите="введ+ите",
    посмотрю="посмотр+ю",
)
NAMES = {
    "shira": "шира",
    "gmail": "джимейл",
    "mail": "мейл",
    "windows": "виндовс",
    "runpod": "ранпод",
    "rust": "раст",
    "github": "гитхаб",
    "minecraft": "майнкрафт",
    "gpu": "джи пи ю",
    "cpu": "си пи ю",
    "ssd": "эс эс ди",
    "ok": "окей",
    "ctrl": "контрол",
    "enter": "энтер",
    "tab": "таб",
    "alt": "альт",
    "shift": "шифт",
    "esc": "эскейп",
    "space": "пробел",
    "outlook": "аутлук",
    "chrome": "хром",
    "edge": "эдж",
    "firefox": "фаерфокс",
    "youtube": "ютуб",
}
EN = dict(
    zip(
        "abcdefghijklmnopqrstuvwxyz",
        "эй би си ди и эф джи эйч ай джей кей эл эм эн оу пи кью ар эс ти ю ви даблъю икс уай зет".split(),
    )
)


def number(match):
    s = match.group()
    if len(s) > 6 or (len(s) > 1 and s.startswith("0")):
        return " ".join(DIGITS[int(c)] for c in s)

    def group(n, female=False):
        out = []
        if n >= 100:
            out.append(HUNDREDS[n // 100])
            n %= 100
        if n >= 20:
            out.append(TENS[n // 10])
            n %= 10
        if n:
            out.append(["", "одна", "две"][n] if female and n < 3 else DIGITS[n])
        return out

    n = int(s)
    if not n:
        return DIGITS[0]
    k, r = divmod(n, 1000)
    out = group(k, True)
    if k:
        out.append(
            "тысяч"
            if 10 <= k % 100 <= 19
            else (
                "тысяча" if k % 10 == 1 else ("тысячи" if 2 <= k % 10 <= 4 else "тысяч")
            )
        )
    return " ".join(out + group(r))


def key(w):
    return (
        int.from_bytes(
            hashlib.blake2b(w.encode("utf8"), digest_size=8).digest(), "little"
        )
        & ~63
    )


class Pronouncer:
    def __init__(self, path):
        self.table = (
            np.memmap(path, mode="r", dtype="<u8")
            if path and Path(path).is_file()
            else None
        )

    @lru_cache(maxsize=2048)
    def accent(self, w):
        if w in SPECIAL:
            return SPECIAL[w]
        if self.table is None or "ё" in w or sum(c in VOWELS for c in w) < 2:
            return w
        k = key(w)
        i = int(self.table.searchsorted(np.uint64(k)))
        if i < len(self.table):
            j = int(self.table[i]) - k
            if 0 <= j < len(w) and w[j] in VOWELS:
                return w[:j] + "+" + w[j:]
        return w

    def stress(self, text):
        s = (
            text.casefold()
            .replace("—", ", ")
            .replace("…", ".")
            .replace("%", " процентов ")
            .replace("=", " равно ")
            .replace("+", " плюс ")
            .replace("&", " и ")
        )
        s = re.sub(
            r"[a-z]+",
            lambda m: (
                " " + NAMES.get(m.group(), " ".join(EN[c] for c in m.group())) + " "
            ),
            s,
        )
        s = re.sub(r"\d+", number, s)
        s = re.sub("[^а-яё.,?!: ]+", " ", s)
        s = " ".join(s.split())
        s = re.sub(r"\s*([,.:?!])[,.:?! ]*", r"\1 ", s).strip(" ,:")
        if not re.search("[а-яё]", s):
            return ""
        if s[-1] not in ".?!":
            s += "."
        return re.sub("[а-яё]+", lambda m: self.accent(m.group()), s)

    def encode(self, text):
        s = self.stress(text)
        ids = np.zeros(2 * len(s) + 1, np.int64)
        ids[1::2] = [SYMBOLS[c] for c in s]
        return ids


def chunks(s, limit=78):
    parts = []
    for sentence in re.split(r"(?<=[!?\.])\s+|\n+", s.strip()):
        while len(sentence) > limit:
            pos = sentence.rfind(", ", limit // 2, limit)
            pos = pos + 1 if pos != -1 else sentence.rfind(" ", 1, limit)
            if pos < 1:
                pos = limit
            parts.append(sentence[:pos])
            sentence = sentence[pos:].strip()
        if sentence:
            parts.append(sentence)
    return parts
