"""Optional Russian read-aloud front end. Same alphabet and IDs as Pronouncer.

Use only on text intended for speech. Display strings, commands and the
training pipeline do not change. No additional dictionary or model download.
"""

from __future__ import annotations

import re
import unicodedata

from .pronounce import DIGITS, EN, HUNDREDS, NAMES, TENS, Pronouncer

# Marks are temporarily moved out of the way of the mathematical plus sign.
_MARK = "\ue000"
_VOWELS = "аеёиоуыэюя"
_WORD = re.compile(r"[а-яё+]+")


def _words(s):
    """Compact inflection tables, kept in ordinary Russian word order."""
    return s.split()


_GDIGITS = _words(
    "нуля одного двух трёх четырёх пяти шести семи восьми девяти десяти "
    "одиннадцати двенадцати тринадцати четырнадцати пятнадцати шестнадцати "
    "семнадцати восемнадцати девятнадцати"
)
_GTENS = _words(
    "- - двадцати тридцати сорока пятидесяти шестидесяти семидесяти восьмидесяти девяноста"
)
_GHUNDREDS = _words(
    "- ста двухсот трёхсот четырёхсот пятисот шестисот семисот восьмисот девятисот"
)
_ORDINALS = _words(
    "нулевой первый второй третий четвёртый пятый шестой седьмой восьмой девятый "
    "десятый одиннадцатый двенадцатый тринадцатый четырнадцатый пятнадцатый "
    "шестнадцатый семнадцатый восемнадцатый девятнадцатый"
)
_TENS_ORDER = _words(
    "- - двадцатый тридцатый сороковой пятидесятый шестидесятый семидесятый восьмидесятый девяностый сотый"
)
_SCALES = (
    (),
    ("тысяча", "тысячи", "тысяч"),
    ("миллион", "миллиона", "миллионов"),
    ("миллиард", "миллиарда", "миллиардов"),
)
_GENITIVE = frozenset(
    _words(
        "из от до после без для около вместо свыше больше меньше более менее кроме порядка"
    )
)
_ACCUSATIVE = frozenset(
    _words(
        "через за на спустя подожди жди найди нашла открой выбери добавь закрой вижу покажи"
    )
)
_FEMININE = frozenset(
    _words(
        "секунда секунды минута минуты задача задачи вкладка вкладки кнопка кнопки "
        "секунд минут миллисекунда миллисекунды миллисекунд "
        "микросекунда микросекунды микросекунд "
        "ошибка ошибки папка папки запись записи строка строки попытка попытки "
        "ячейка ячейки деталь детали фигура фигуры фотография фотографии "
        "копия копии страница страницы партия партии игра игры часть части "
        "картинка картинки заметка заметки подсказка подсказки точка точки "
        "команда команды клетка клетки доска доски позиция позиции клавиша клавиши "
        "сетка сетки сеток задач записей ошибок папок деталей страниц вкладок"
    )
)
_NEUTER = frozenset(
    _words(
        "окно окна поле поля сообщение сообщения письмо письма изображение изображения "
        "задание задания предложение предложения слово слова действие действия "
        "число числа место места правило правила уведомление уведомления "
        "приложение приложения нажатие нажатия совпадение совпадения "
        "время имя знамя семя бремя такси меню"
    )
)
_AMBIGUOUS = frozenset(
    _words(
        "или либо если при пути люди сегодня вчера завтра пока справа слева сюда туда "
        "было стало далее уже после ещё кофе мужчина папа дядя дедушка юноша судья "
        "января февраля марта апреля мая июня июля августа сентября октября ноября декабря"
    )
)
# Gender plus singular, small-number genitive and plural genitive.
_UNITS = {
    "%": ("m", "процент", "процента", "процентов"),
    "мс": ("f", "миллисекунда", "миллисекунды", "миллисекунд"),
    "мкс": ("f", "микросекунда", "микросекунды", "микросекунд"),
    "с": ("f", "секунда", "секунды", "секунд"),
    "мин": ("f", "минута", "минуты", "минут"),
    "ч": ("m", "час", "часа", "часов"),
    "м": ("m", "метр", "метра", "метров"),
    "см": ("m", "сантиметр", "сантиметра", "сантиметров"),
    "мм": ("m", "миллиметр", "миллиметра", "миллиметров"),
    "км": ("m", "километр", "километра", "километров"),
    "кг": ("m", "килограмм", "килограмма", "килограммов"),
    "руб": ("m", "рубль", "рубля", "рублей"),
    "шт": ("f", "штука", "штуки", "штук"),
    "узл": ("m", "узел", "узла", "узлов"),
    "пкс": ("m", "пиксель", "пикселя", "пикселей"),
    "°": ("m", "градус", "градуса", "градусов"),
    "тыс": ("f", *_SCALES[1]),
    "млн": ("m", *_SCALES[2]),
    "млрд": ("m", *_SCALES[3]),
}
for _symbol, _prefix in (
    ("б", ""),
    ("кб", "кило"),
    ("мб", "мега"),
    ("гб", "гига"),
    ("тб", "тера"),
    ("киб", "киби"),
    ("миб", "меби"),
    ("гиб", "гиби"),
):
    _UNITS[_symbol] = ("m", _prefix + "байт", _prefix + "байта", _prefix + "байтов")
for _symbol, _prefix in (("гц", ""), ("кгц", "кило"), ("мгц", "мега"), ("ггц", "гига")):
    _UNITS[_symbol] = ("m", _prefix + "герц", _prefix + "герца", _prefix + "герц")
for _symbol, _target in {
    "сек": "с",
    "ms": "мс",
    "min": "мин",
    "sec": "с",
    "₽": "руб",
    "kb": "кб",
    "mb": "мб",
    "gb": "гб",
    "tb": "тб",
    "mib": "миб",
    "gib": "гиб",
    "hz": "гц",
    "khz": "кгц",
    "mhz": "мгц",
    "ghz": "ггц",
    "px": "пкс",
}.items():
    _UNITS[_symbol] = _UNITS[_target]

_FOREIGN = {
    **NAMES,
    "win": "вин",
    "word": "ворд",
    "excel": "экс" + _MARK + "ель",
    "outlook": "аутл" + _MARK + "ук",
    "powerpoint": "пауэрпойнт",
    "microsoft": "майкрос" + _MARK + "офт",
    "onedrive": "уандрайв",
    "pageup": "пейдж ап",
    "pagedown": "пейдж даун",
    "home": "хоум",
    "end": "энд",
    "space": "пробел",
    "esc": "эск" + _MARK + "ейп",
    "backspace": "бэкспейс",
    "delete": "дел" + _MARK + "ит",
    "del": "дел" + _MARK + "ит",
    "pdf": "пи ди эф",
    "jpeg": "джейпег",
    "jpg": "джейпег",
    "png": "пи эн джи",
    "wav": "вэйв",
    "pcm": "пи си эм",
    "usb": "ю эс би",
    "html": "эйч ти эм эл",
    "float": "флоат",
    "train": "трейн",
    "test": "тест",
    "shiroblocks": "широ блокс",
    "shironeedle": "широ нидл",
}
_ABBR = {
    "ПК": "пэ ка",
    "ИИ": "и и",
    "ОС": "о эс",
    "ОЗУ": "о зэ у",
    "ЦП": "цэ пэ",
    "РФ": "эр эф",
    "ЛКМ": "эл ка эм",
    "ПКМ": "пэ ка эм",
    "ФИО": "эф и о",
}
_DOTTED = {"е": "то есть", "д": "так далее", "п": "тому подобное", "к": "так как"}
_CASE = re.compile(r"[а-яё]+$")
_HEAD = re.compile(r"\s*([а-яё]+)(?:[ \t]+([а-яё]+))?", re.IGNORECASE)
_NUMBER = re.compile(
    r"(?P<whole>[0-9]+)(?:[.,](?P<frac>[0-9]+))?"
    r"(?:[ \t]*(?P<unit>"
    + "|".join(map(re.escape, sorted(_UNITS, key=len, reverse=True)))
    + r")(?![а-яёa-z]))?",
    re.IGNORECASE,
)
_FILES = dict(zip("abcdefgh", _words("а бэ цэ дэ е эф жэ аш")))
_FILES.update(dict(zip("абсдефжн", _FILES.values(), strict=True)))
_CHESS = re.compile(
    r"(?<!\w)([a-hабсдефжн])([1-8])(?:\s*(?:[-–—→]|на)\s*)?([a-hабсдефжн])([1-8])(?!\w)",
    re.IGNORECASE,
)
_PIECES = {"N": "конь", "B": "слон", "Q": "ферзь", "R": "ладья", "K": "король"}
_EXTENSION = re.compile(
    r"(?<=\w)[ \t]*\.(?=(?:jpg|jpeg|png|wav|pdf|txt|exe|zip)\b)", re.IGNORECASE
)
_CLOCK = re.compile(r"(?<![\d:])([01]?\d|2[0-3]):([0-5]\d)(?![\d:])")
_GROUPED = re.compile(r"(?<![\d.,])([1-9]\d{0,2}(?:[ \u00a0\u202f]\d{3})+)(?!\d)")
_UNIT_PERIOD = re.compile(
    r"(?<=\d)([ \t]*(?:мин|сек|мс|мкс|руб|шт|узл|тыс|млн|млрд))\.(?=[,;!?]|[ \t]+[а-яё0-9•·])"
)
_ORDINAL = re.compile(r"(?<!\w)(100|[1-9]?[0-9])-(й|я|е|ю|го|му|м)\b", re.IGNORECASE)
_RATIO = re.compile(
    r"\b(примеры?|задач[аи]|сч[её]т|готово|оценка|выполнено|прогресс|проверено|этап)"
    r"\s*(:?)\s*(\d+)\s*/\s*(\d+)",
    re.IGNORECASE,
)
_SYMBOLS = str.maketrans(
    {
        "=": " равно ",
        "+": " плюс ",
        "&": " и ",
        "%": " процентов ",
        "₽": " рублей ",
        "№": " номер ",
        "−": " минус ",
        "—": ", ",
        "–": ", ",
        "…": ".",
        "•": ", ",
        "·": ", ",
        ";": ", ",
    }
)
_EXTRA_STRESS = {"бэкспейс": "бэксп+ейс"}


def _form(n):
    """Index of singular, paucal or plural form for a nonnegative integer."""
    if 11 <= n % 100 <= 14:
        return 2
    return 0 if n % 10 == 1 else (1 if 2 <= n % 10 <= 4 else 2)


def _cardinal(n, gender="m", gen=False):
    """Cardinal numbers in the common UI cases, with agreement per triad."""
    if n == 0:
        return "нуля" if gen else "ноль"
    if not 0 < n < 10**12:
        raise ValueError("number outside supported cardinal range")
    result = []
    for level in reversed(range(4)):
        group = n // (1000**level) % 1000
        if not group:
            continue
        g = gender if not level else ("f" if level == 1 else "m")
        rem = group
        if rem >= 100:
            result.append((_GHUNDREDS if gen else HUNDREDS)[rem // 100])
            rem %= 100
        if rem >= 20:
            result.append((_GTENS if gen else TENS)[rem // 10])
            rem %= 10
        if rem == 1 and g in ("f", "a"):
            result.append("одной" if gen else ("одну" if g == "a" else "одна"))
        elif rem == 1 and g == "n" and not gen:
            result.append("одно")
        elif rem == 2 and g in ("f", "a") and not gen:
            result.append("две")
        elif rem:
            result.append((_GDIGITS if gen else DIGITS)[rem])
        if level:
            index = _form(group)
            result.append(_SCALES[level][min(index + int(gen), 2)])
    return " ".join(result)


def _decimal(n, frac, gen):
    whole = _cardinal(n, "f", gen)
    adj = ("целой" if gen else "целая") if _form(n) == 0 else "целых"
    value = int(frac)
    part = _cardinal(value, "f", gen)
    scale = ("десят", "сот", "тысячн", "десятитысячн", "стотысячн", "миллионн")[
        len(frac) - 1
    ]
    ending = ("ой" if gen else "ая") if _form(value) == 0 else "ых"
    return f"{whole} {adj} {part} {scale}{ending}"


def _ordinal(m):
    """Read explicit ordinal endings. Never guess a case for a bare ID."""
    n, suffix = int(m[1]), m[2].lower()
    prefix = ""
    if n < 20:
        word = _ORDINALS[n]
    elif n % 10:
        prefix = TENS[n // 10] + " "
        word = _ORDINALS[n % 10]
    else:
        word = _TENS_ORDER[n // 10]
    if suffix == "й":
        left = m.string[max(0, m.start() - 24) : m.start()].lower().rstrip()
        prev = _CASE.search(left)
        noun = _HEAD.match(m.string[m.end() : m.end() + 40])
        locative = noun and noun[1].lower().endswith(("е", "и"))
        if prev and (
            prev[0] in _GENITIVE or (prev[0] in {"на", "в", "к"} and locative)
        ):
            return prefix + ("третьей" if word == "третий" else word[:-2] + "ой")
        return prefix + word
    if word == "третий":
        return (
            prefix
            + "треть"
            + {"я": "я", "е": "е", "ю": "ю", "го": "его", "му": "ему", "м": "ем"}[
                suffix
            ]
        )
    return (
        prefix
        + word[:-2]
        + {"я": "ая", "е": "ое", "ю": "ую", "го": "ого", "му": "ому", "м": "ом"}[suffix]
    )


def _gender(right, acc, tail=None):
    m = _HEAD.match(right)
    if not m:
        return "m"
    noun = m[1].lower()
    if noun.endswith(("ые", "ие", "ых", "их", "ой", "ого", "ей")) and m[2]:
        noun = m[2].lower()
    if noun in _AMBIGUOUS:
        return "m"
    if noun.endswith(("ую", "юю")) or (
        noun.endswith(("у", "ю"))
        and noun[:-1] + ("а" if noun.endswith("у") else "я") in _FEMININE
    ):
        return "a"
    if noun in _FEMININE or noun.endswith(("ая", "яя")):
        return "a" if acc else "f"
    if noun in _NEUTER or noun.endswith(("ое", "ее")):
        return "n"
    # For otherwise unknown regular nouns, use the supplied *counted* form.
    # These endings distinguish e.g. two feminine nouns from masculine ones.
    if tail is not None and tail not in (11, 12) and len(noun) >= 3:
        if tail % 10 == 2 and noun.endswith(("ы", "и")):
            return "f"
        if tail % 10 == 1:
            if noun.endswith(("а", "я")):
                return "f"
            if noun.endswith(("о", "е", "ё")):
                return "n"
    return "m"


def _identifier(m):
    parts = []
    for segment in m[0].split("."):
        if len(segment) > 12 or segment.startswith("0"):
            parts.append(" ".join(DIGITS[int(d)] for d in segment))
        else:
            parts.append(_cardinal(int(segment)))
    return " " + " точка ".join(parts) + " "


def _quantity(m):
    whole, frac, key = m["whole"], m["frac"], m["unit"]
    left = m.string[max(0, m.start() - 48) : m.start()].lower().rstrip()
    prev = _CASE.search(left)
    prev = prev[0] if prev else ""
    gen = prev in _GENITIVE
    acc = prev in _ACCUSATIVE
    right = m.string[m.end() : m.end() + 48]
    unit = _UNITS.get(key.lower()) if key else None
    # Standalone "с" can introduce a noun, e.g. a numbered item with a tag.
    suffix = ""
    if (
        key == "с"
        and not frac
        and re.match(r"\s+(?!(?:и|до|после|на|за)\b)[а-яё]", right, re.IGNORECASE)
        and prev not in ("через", "за", "спустя", "подожди", "жди")
    ):
        unit = None
        suffix = " с"
    gender = unit[0] if unit else _gender(right, acc, None if gen else int(whole[-2:]))
    if prev == "от" and unit is None:
        end = re.match(r"\s+до\s+", right, re.IGNORECASE)
        bound = _NUMBER.match(right, end.end()) if end else None
        if bound:
            gender = (
                _UNITS[bound["unit"].lower()][0]
                if bound["unit"]
                else _gender(right[bound.end() :], False)
            )
    if unit and gender == "f" and acc:
        gender = "a"
    if (
        (whole.startswith("0") and len(whole) > 1)
        or len(whole) > 12
        or prev in ("код", "пин")
    ):
        phrase = " ".join(DIGITS[int(d)] for d in whole)
        if frac:
            phrase += " точка " + " ".join(DIGITS[int(d)] for d in frac)
        n = int(whole[-2:])
    elif frac and len(frac) > 6:
        phrase = (
            _cardinal(int(whole)) + " запятая " + " ".join(DIGITS[int(d)] for d in frac)
        )
        n = int(whole)
    else:
        n = int(whole)
        phrase = _decimal(n, frac, gen) if frac else _cardinal(n, gender, gen)
    if unit:
        idx = 1 if frac else min(_form(n) + int(gen), 2)
        label = unit[1 + idx]
        if gender == "a" and idx == 0:
            label = label[:-1] + "у"
        phrase += " " + label
    return " " + phrase + suffix + " "


def _clock(m):
    hours, minutes = map(int, m.groups())
    if re.search(
        r"(?i)\bсч[её]т(?:ом)?\s*$", m.string[max(0, m.start() - 14) : m.start()]
    ):
        return _cardinal(hours) + " " + _cardinal(minutes)
    # A compact 24-hour reading keeps the zero in single-digit minutes.
    if minutes == 0:
        return _cardinal(hours) + " " + _UNITS["ч"][1 + _form(hours)]
    return _cardinal(hours) + (" ноль " if minutes < 10 else " ") + _cardinal(minutes)


def _dotted(m):
    end = m.string[m.end() : m.end() + 32].lstrip()
    key = m[1].lower()
    return _DOTTED[key] + ("." if key in "дп" and end and end[0].isupper() else "")


def _foreign(m):
    word = m[0].lower()
    return (
        " "
        + (_FOREIGN[word] if word in _FOREIGN else " ".join(EN[c] for c in word))
        + " "
    )


class RussianFront(Pronouncer):
    """Drop-in, opt-in alternative to Pronouncer for already authored strings."""

    def __init__(self, path=None):
        super().__init__(path)

    @staticmethod
    def normalize(text):
        """Normalize to the speech alphabet without adding automatic accents."""
        s = (
            unicodedata.normalize("NFC", text)
            .replace(_MARK, " ")
            .replace("\u00a0", " ")
            .replace("\u202f", " ")
        )
        s = re.sub(rf"([{_VOWELS}])\u0301", _MARK + r"\1", s, flags=re.IGNORECASE)
        s = re.sub(
            rf"(?<![0-9A-Za-z+])\+(?=[{_VOWELS}])", _MARK, s, flags=re.IGNORECASE
        )
        s = re.sub(r"\bт\.\s*([едпк])\.", _dotted, s, flags=re.IGNORECASE)
        s = _UNIT_PERIOD.sub(r"\1", s)
        s = _GROUPED.sub(lambda m: "".join(m[0].split()), s)
        s = _ORDINAL.sub(_ordinal, s)
        s = _RATIO.sub(r"\1\2 \3 из \4", s)
        # Multiple dots denote a version or an address. Do not mistake
        # the first two fields for a decimal, or a dot for a sentence end.
        s = re.sub(r"(?<!\d)\d+(?:\.\d+){2,}", _identifier, s)
        s = _CHESS.sub(
            lambda m: (
                f" {_FILES[m[1].lower()]} {m[2]} на {_FILES[m[3].lower()]} {m[4]} "
            ),
            s,
        )
        s = re.sub(
            r"\b([NBQRK])([a-h])([1-8])\b",
            lambda m: f"{_PIECES[m[1]]} на {_FILES[m[2]]} {m[3]}",
            s,
        )
        s = _CLOCK.sub(_clock, s)
        s = re.sub(r"(?<=\d)\s*[×хx]\s*(?=\d)", " на ", s, flags=re.IGNORECASE)
        s = re.sub(r"(?<!\d)(\d+)\s*–\s*(?=\d)", r"от \1 до ", s)
        s = re.sub(r"(?<!\w)[-–](?=\d)", " минус ", s)
        s = re.sub(r"(?<=\d)\s*°[СC]\b", "° по цельсию ", s, flags=re.IGNORECASE)
        s = re.sub(r"\b(?:[А-ЯЁ]{2,})\b", lambda m: _ABBR.get(m[0], m[0]), s)
        s = _NUMBER.sub(_quantity, s)
        s = _EXTENSION.sub(" точка ", s)
        s = re.sub(r"[A-Za-z]+", _foreign, s)
        s = s.casefold().translate(_SYMBOLS).replace(_MARK, "+")
        s = re.sub(r"[^а-яё+.,?!: ]+", " ", s)
        s = " ".join(s.split())
        s = re.sub(r"\s*([,.:?!])[,.:?! ]*", r"\1 ", s).strip(" ,:")
        if not re.search("[а-яё]", s):
            return ""
        return s if s[-1] in ".?!" else s + "."

    def stress(self, text):
        """Apply the existing table except where an accent is explicit."""
        s = self.normalize(text)

        def accent(m):
            w = m[0]
            if "+" in w:
                return w
            if w in ("окна", "письма", "начала", "хода", "часа"):
                before = _CASE.search(
                    s[max(0, m.start() - 30) : m.start()].replace("+", "").rstrip()
                )
                prev = before[0] if before else ""
                if w == "начала" and prev in ("я", "она", "ты"):
                    return "начал+а"
                if w == "хода" and prev in _GENITIVE:
                    return "х+ода"
                if w == "часа" and prev in {"два", "три", "четыре"}:
                    return "час+а"
                if w in ("окна", "письма") and prev in _GENITIVE | {
                    "два",
                    "три",
                    "четыре",
                    "одного",
                }:
                    return w[:-1] + "+а"
            if w.startswith(("кибибайт", "мебибайт", "гибибайт")):
                return w.replace("байт", "б+айт")
            return _EXTRA_STRESS.get(w) or self.accent(w)

        return _WORD.sub(accent, s)
