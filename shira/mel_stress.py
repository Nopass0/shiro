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


# Use a little agreement, not a bag of words across the sentence. For
# example "какого цвета" takes genitive singular, but "все цвета" does
# not. Arbitrary -его endings also include ничего, чего, всего, него.
AGREEMENT = {
    **ENDING,
    "стороны": "сторон+ы",
    "реки": "рек+и",
    "горы": "гор+ы",
    "воды": "вод+ы",
    "земли": "земл+и",
    "головы": "голов+ы",
}
GENITIVE_M = _words(
    "слова поля адреса берега края окна острова письма голоса года города "
    "цвета числа дома дела утра вечера счета"
)
GENITIVE_F = _words("строки стороны реки горы воды земли головы игры")
GENITIVE_SUFFIX = re.compile(r"[а-яё]{2,}(?:ого|его)")
GENITIVE_PRONOUN = _words(
    "моего твоего нашего вашего своего чьего какого этого того самого"
)
NOT_ADJECTIVE = _words(
    "много немного недорого дорого строго всего ничего отчего нечего никого итого"
)
COUNT = _words("два две три четыре оба обе")
COUNT_SUFFIX = re.compile(r"[а-яё]{2,}(?:ых|их|ые|ие)")
POSSESSION = _words(
    "номер номера нумерацию нумерации основание подножия подножие дно дне границы "
    "поверхность поверхности верх вершина вершины склона склоне склон течение течения "
    "уровень уровня берег берегу берега берегом течению берегов исток устье"
)
WATER = _words(
    "мало много немного ведро стакан стакана глоток капля капли добудь нужно налей принеси набери зачерпни"
)
SIZE_FORM = {
    "большая": "больш+ая",
    "большую": "больш+ую",
    "большие": "больш+ие",
    "большим": "больш+им",
    "большими": "больш+ими",
    "больших": "больш+их",
}
SHARE = _words(
    "часть части частью доля долю доли половина половину половиной "
    "сторону мере пропорция пропорцию степень степени долей вероятность "
    "шансом преимуществом числом количеством весом значением перевесом"
)
COMPARISON = _words("всё гораздо намного заметно значительно несравненно куда ещё еще")
MASS = {"снега": "сн+ега", "сахара": "с+ахара", "места": "м+еста"}
QUANTITY = _words(
    "сколько столько мало много немного хватает хватит нет достаточно "
    "недостаточно побольше больше меньше поменьше"
)
FEW = _words(
    "времени денег дней лет часов минут сил писем опыта работы терпения вопросов "
    "попыток очков данных информации людей слов букв страниц памяти света "
    "еды воды воздуха топлива шансов места сахара снега"
)
MEASURE = _words(
    "кусок куска кусочек кусочка стакан стакана полстакана ложка ложки ложку грамм грамма "
    "килограмм килограмма щепотка щепотку слой слоя ком комок сугроб сантиметров"
)


def everyday(word, prev, left, following, after):
    """Contrast adjectival size and comparison, and counted mass nouns."""
    if word in SIZE_FORM:
        # «две больши́е чашки», but «бо́льшую часть», «всё бо́льшие»
        # and «бо́льшая из двух». Keep comparative-only forms like большего.
        if (
            prev in COMPARISON
            or (prev == "все" and following in {"суммы", "расходы", "права"})
            or following in SHARE
            or following in {"из", "чем"}
            or after == "чем"
            or following.startswith(("размер", "затрат", "усили"))
        ):
            return None
        return SIZE_FORM[word]
    if word == "мало" and following in FEW:
        return "м+ало"
    if word not in MASS:
        return None
    head = left if prev.endswith(("ого", "его")) and prev not in NOT_ADJECTIVE else prev
    if (
        head in QUANTITY
        or head in {"без", "из", "для", "от", "до", "вместо"}
        or following in {"нет", "хватит", "мало", "много", "достаточно"}
        or (
            following in {"почти", "уже", "пока", "совсем"}
            and after in {"нет", "мало", "много"}
        )
    ):
        return MASS[word]
    if word == "места":
        if (
            head in COUNT
            or (left in COUNT and COUNT_SUFFIX.fullmatch(prev))
            or prev in {"свободного", "рабочего", "своего", "этого", "одного"}
            or (head == "осталось" and left in {"сколько", "столько", "немного"})
        ):
            return MASS[word]
    elif head in MEASURE or (
        word == "сахара"
        and head in {"добавь", "добавить", "положи", "добавим", "насыпь"}
    ):
        return MASS[word]
    return None


TOOL = {
    "кирка": "кирк+а",
    "кирку": "кирк+у",
    "киркой": "кирк+ой",
    "кирке": "кирк+е",
    "кирками": "кирк+ами",
}
MINING = _words(
    "взять возьми достань достать сделай сделать скрафти скрафтить добудь каменная "
    "каменную деревянная деревянную железная железную золотая золотую алмазная "
    "алмазную каменной деревянной железной золотой алмазной копай копать добыть "
    "разбей сломай работай"
)
LOCK = {"замок": "зам+ок", "замка": "замк+а", "замке": "замк+е", "замки": "замк+и"}
MECHANISM = _words(
    "дверной дверного дверном дверные навесной навесного навесном навесные кодовый кодового "
    "кодовом кодовые висячий висячего висячем висячие врезной врезного врезном врезные"
)
PLACE = _words(
    "на у возле около рядом слева справа в за перед вдоль между посреди неподвижно прямо"
)
OBJECT = _words(
    "сундук блок дверь рычаг стул стол дом шкаф стойка машина фигура пешка ферзь "
    "ладья конь король слон игрок корабль камень факел вагонетка кнопка башня "
    "фонарь тележка табличка замок человек"
)


GATE_COUNT = _words(
    "двое трое четверо пятеро шестеро семеро двоих троих четверых двух трёх трех "
    "четырёх четырех пяти шести семи восьми девяти десяти пять шесть "
    "семь восемь девять десять одиннадцать двенадцать тринадцать четырнадцать "
    "пятнадцать шестнадцать семнадцать восемнадцать девятнадцать двадцать "
    "тридцать сорок пятьдесят шестьдесят семьдесят восемьдесят девяносто сто "
    "несколько сколько много пара пары часть половина половину ряд ряда "
    "число количество пройдено осталось створка створки"
)
GATE_MODIFIER = re.compile(r"[а-яё]+(?:ых|их)")
# Leave the second meaning of «во́рот» intact even when its owner has
# a word ending in -их, as in «у них ворот рубашки».
GARMENT = _words("платья рубашки пальто свитера куртки кофты халата плаща шубы")
COLOUR_DATIVE = _words(
    "по к благодаря вопреки согласно соответствует соответствуют соответствовать "
    "соответствовал соответствовала подобен подобна"
)
DATIVE_ADJECTIVE = re.compile(r"[а-яё]+(?:ому|ему)")
COLOUR_SOURCE = _words(
    "выбор выбора смена смены смену изменение изменения изменении замену замена "
    "оттенок яркость насыщенность определение определения название подбор подбора "
    "совпадение распознавание распознавания различие символ значение значения "
    "проверку проверке смене сменой определению установку настройку настройка выбору "
    "сопоставление коррекция корректировка совпадения"
)
COLOUR_PLURAL = _words(
    "какие эти те все разные другие новые основные яркие нужны выберу выбери "
    "сравни перечисли назови запомни покажи повтори различаю"
)
GATE_TINT = _words(
    "мяч блок флаг флажок шар шарик деталь метка краска линия оттенка рамка "
    "лента полоска образец код"
)


def counted(word, prev, following):
    """Plural «воро́т» versus «во́рот рубашки». Mark stressed е after ш."""
    if (
        word == "ворот"
        and following not in GARMENT
        and (
            prev in GATE_COUNT
            or prev in LEADING
            or prev in {"напротив", "после", "цвет", "цвета", "цвету", "цветом"}
            or GATE_MODIFIER.fullmatch(prev)
        )
    ):
        return "вор+от"
    if word == "шесть" and following:
        return "ш+есть"
    return None


def colour(word, prev, left, following, earlier):
    """Dative, singular genitive and plural. Leave «я цвету́» untouched."""
    if word == "цвету":
        if (
            prev in COLOUR_DATIVE
            or following == "ворот"
            or DATIVE_ADJECTIVE.fullmatch(prev)
            and left in COLOUR_DATIVE
            or earlier in COLOUR_DATIVE
            and DATIVE_ADJECTIVE.fullmatch(left)
            and (prev == "же" or DATIVE_ADJECTIVE.fullmatch(prev))
        ):
            return "цв+ету"
    elif word == "цвета":
        if prev in COLOUR_SOURCE or following == "ворот" and prev in GATE_TINT:
            return "цв+ета"
        if following == "ворот" and (
            not prev or prev in COLOUR_PLURAL or prev.endswith("ые")
        ):
            return "цвет+а"
    return None


_TRAIN = _words(
    "прибытия отправления движения отправление прибытие отправка отправки "
    "расписание номер номера номеру маршрут маршрута остановки остановку "
    "стоянка стоянки стоянку вагон вагона вагоне машинист машиниста "
    "салон скорость скорости задержка задержку задержки "
    "приближение приближения отправлению прибытию прибытии отправлении"
)
_PARTS = _words(
    "все эти обе две три четыре остальные последние первые разные нужные "
    "правой левой нижней верхней передней задней средней центральной "
    "первой второй третьей последней отдельной следующей этой той одной "
    "большей маленькой каждой любой правые левые нижние верхние "
    "собери соберу собрать собираю сложи сложим сложить соедини соединю "
    "соединить переставь разложи найди найти покажи выдели перемести на по"
)
_CLIPBOARD = _words(
    "история истории историю журнал журнала журнале содержимое содержимого "
    "содержимым размер размера объём объёма очистка очистки данные данных "
    "синхронизация синхронизации настройки настройках из для до после"
)


def agreement(word, prev, left, following, after):
    """Return only context-sensitive overrides, leaving the dictionary fallback."""
    # Genitive singular in «история буфера» vs. plural «вагонные буфера».
    if word == "буфера" and (following == "обмена" or prev in _CLIPBOARD):
        return "б+уфера"
    # Plural and singular forms of «часть» share an accent. A bare
    # imperative in «не части!» belongs to the verb «частить».
    if word == "части" and (
        prev in _PARTS
        or prev not in {"не", "ты"}
        and following
        in {
            "пазла",
            "рисунка",
            "изображения",
            "фотографии",
            "окна",
            "экрана",
            "панели",
            "документа",
            "таблицы",
            "задания",
        }
    ):
        return "ч+асти"
    # «Номер пóезда» and «прибытие нашего пóезда» are singular.
    # Do not propagate this to «все поездá» or «расписание. Поездá…».
    if word == "поезда" and (
        prev in _TRAIN
        or prev
        in {"нашего", "моего", "этого", "вашего", "последнего", "первого", "следующего"}
        or left in _TRAIN
        and prev.endswith(("ого", "его"))
    ):
        return "п+оезда"
    if word in {"ворот", "шесть"}:
        return counted(word, prev, following)
    if word in TOOL and (
        prev in MINING or following in {"сломалась", "сломана", "затупилась"}
    ):
        return TOOL[word]
    if word in LOCK and (
        prev in MECHANISM
        or left in {"ключ", "ключи", "ключом"}
        and prev in {"в", "от"}
        or following == "на"
        and after == "двери"
        or following == "с"
        and after == "кодом"
    ):
        return LOCK[word]
    if (
        word == "стоит"
        and not (
            {prev, left} & {"сколько", "почём", "почем", "дешево", "дёшево", "дорого"}
        )
        and (
            following in OBJECT
            or (prev == "где" or left == "где" or following in PLACE)
            and (prev in OBJECT or prev in {"он", "она", "оно", "кто", "что"})
        )
    ):
        return "сто+ит"
    if word not in AGREEMENT:
        return None
    if word in GENITIVE_M and (
        prev in GENITIVE_PRONOUN
        or GENITIVE_SUFFIX.fullmatch(prev)
        and prev not in NOT_ADJECTIVE
    ):
        return AGREEMENT[word]
    adjective = ADJECTIVE.fullmatch(prev) and prev not in NOT_ADJECTIVE
    head = left if adjective else prev
    if word in GENITIVE_F and (
        head in LEADING
        or head in {"после", "внутри", "для", "кроме", "вокруг", "вместо"}
        or word in {"строки", "стороны"}
        and prev
        in {
            "какой",
            "этой",
            "первой",
            "последней",
            "одной",
            "другой",
            "правой",
            "левой",
        }
    ):
        return AGREEMENT[word]
    if prev in POSSESSION or head in POSSESSION or word == "воды" and head in WATER:
        return AGREEMENT[word]
    if word in ENDING and left in COUNT and COUNT_SUFFIX.fullmatch(prev):
        return "час+а" if word == "часа" else ENDING[word]
    return None


def lexical(words, i, index, *, contextual=True):
    word = words[i]
    prev = words[i - 1] if i else ""
    left = words[i - 2] if i >= 2 else ""
    following = words[i + 1] if i + 1 < len(words) else ""
    after = words[i + 2] if i + 2 < len(words) else ""
    if contextual:
        everyday_mark = everyday(word, prev, left, following, after)
        if everyday_mark:
            return everyday_mark
        if word in {"цвету", "цвета"}:
            mark = colour(word, prev, left, following, words[i - 3] if i >= 3 else "")
            if mark:
                return mark
        override = agreement(word, prev, left, following, after)
        if override:
            return override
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


def normalize(normalized, index, *, contextual=True):
    """Read one punctuation-delimited clause without crossing its boundary."""
    if index is None:
        return normalized

    def clause(m):
        raw = m[0].split(" ")
        words = [w.replace("+", "") for w in raw]
        return " ".join(
            w if "+" in w or not w else lexical(words, i, index, contextual=contextual)
            for i, w in enumerate(raw)
        )

    normalized = re.sub(
        r"(^|[.?!] )все(?=, (?:хватит|стоп|готово|я сдаюсь)\b)", r"\1всё", normalized
    )
    return re.sub(r"[а-яё+ ]+", clause, normalized)
