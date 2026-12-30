"""Scope checks independent of checkpoint or score.

These checks cannot turn an unknown answer into a generated value. Range
adjustments only attach existing prepositions, keeping original offsets.
"""

from __future__ import annotations

import re
from dataclasses import replace

from .memo_context import required
from .span_confidence import roots, words

ORDINAL = re.compile(
    r"\b(перв|втор|трет|четверт|пят|шест|седьм|восьм|девят|десят)(?:ь?[яюеий]|ый|им|ом|ьей|ьем|ьего|ое|ые|ая|ую|ого|ему|ому|ых|ым|ой|ыми)\b"
)
REQUIRED_NOUN = re.compile(
    r"\b(адрес|серийн|марка|марки|модел|автор|заголов|разрешени|расширени|формат|названи|логотип|владел|парол|фамили|почт|возраст|телефон|размер|ширин|высот|длин[аыу]|цвет|операционн|заряд|громкост)\w*"
)
DRY = re.compile(r"^[^\W\d_]+(?:\s+[^\W\d_]+)?$")
REF = re.compile(r"\b(?:номер|идентификатор|код)\b")
TIME = re.compile(r"(?<!\d)\d{1,2}[:.]\d{2}(?!\d)")
ABSENT = re.compile(
    r"\b(?:нет сведений|не указан[аоы]?|неизвест\w*|отсутств\w*|не сообщ\w*|неизвестно|не нашли|ищем|не представл\w*)\b"
)
REPEAT = re.compile(
    r"\b(?:называ\w*|фамили\w*|имя|как подписан\w*|кто так\w*|как зовут)\b"
)
WHY = re.compile(r"\b(?:почему|из за чего|из-за чего|по какой причине|причин[аыуе])\b")
PREFIX = re.compile(r"(?i)\b(?:из-за|по причине|потому что|из за|ввиду)\s+$")
WEEK = re.compile(r"\b(?:будн\w*|выходн\w*|праздн\w*)\b")
NOT_POSSIBLE = re.compile(
    r"\b(?:без|не)\s+(?:[а-я]+\s+)?(?:считая|учитывая|правильн\w*|нужн\w*|включая)\b"
)
NEG_Q = re.compile(r"\b(?:не|кроме|нельзя|без)\b")
CALC = re.compile(
    r"\b(?:итоговая сумма|каков остаток|сколько (?:еще )?остал[ио]\w*|на сколько (?:дороже|дешевле|меньше|больше)|средн\w+ (?:значение|арифметическое|стоимость|размер)|процент от|разниц\w*|разни[цч]\w*)\b"
)


ARTICLE = re.compile(
    r"\b(?:кто так\w*|что так\w*|кто явля\w*|определени\w*|что знач\w*|кем явля\w*|в какой стране|в каком году|впервые)\b"
)


def narrative(q, c):
    """Keep article-style, long, or footnoted text on the general reader."""
    return (
        len(c) <= 310
        and len(c.split()) <= 48
        and not re.search(r"[()\[\]\u0301]", c)
        and not ARTICLE.search(q.lower().replace("ё", "е"))
    )


def initial(q, c):
    q = q.lower().replace("ё", "е")
    c = c.lower().replace("ё", "е")
    if CALC.search(q) or NEG_Q.search(q) or NOT_POSSIBLE.search(c):
        return False
    for k in ORDINAL.findall(q):
        if k not in ORDINAL.findall(c) and not re.search(r"\d-й\b", c):
            return False
    for token in WEEK.findall(q):
        if token[:5] not in c:
            return False
    return True


def anchored(q, c, e):
    query = q.lower().replace("ё", "е")
    value = e.quote(c)
    raw = value.lower().replace("ё", "е")
    source = c.lower().replace("ё", "е")
    if ABSENT.search(raw) or len(TIME.findall(raw)) > 1:
        return False
    if (
        REF.search(query)
        and not any(ch.isdigit() for ch in raw)
        and not re.search(r"[A-ZА-Я]{2,}", value)
        and not re.search(
            r"\b(?:перв|втор|трет|четверт|пят|шест|седьм|восьм|девят|десят|ноль|один|два|три|четыре|пять|шесть|семь)\w*",
            raw,
        )
        and not re.search(r"\b(?:где|куда|откуда|чей|кто|как найти)\b", query)
    ):
        return False
    if (
        REPEAT.search(query)
        and DRY.fullmatch(value)
        and roots(words(raw)) <= roots(words(query))
    ):
        return False
    missing = required(q) - required(c)
    if len(missing) >= 2 and REQUIRED_NOUN.search(query):
        return False
    if "остальн" in query:
        # Do not attach the share of the first group to the other members.
        bound = source.rfind("остальн", 0, e.begin)
        if bound == -1 or re.search(r"[.?!;]", source[bound : e.begin]):
            return False
    return not (
        re.search(r"\b(?:перенес\w*|сдвин\w*|заменил\w*)\s+с\s*$", source[: e.begin])
        and not re.search(r"\b(?:стар\w*|изначаль\w*|раньше|преж\w*)\b", query)
    )


def attach(q, c, e):
    if e and WHY.search(q.lower().replace("ё", "е")):
        mark = PREFIX.search(c[: e.begin])
        if mark and e.end - mark.start() <= 112:
            return replace(e, begin=mark.start())
    return e


# The general reader must not infer an object from a task, an owner from
# a recipient or a current value from something that has explicitly stopped.
CUE = re.compile(
    r"(?i)\b(?:справк\w*|сводк\w*|получател\w*|заказ[ауы]?|заявк\w*|накладн\w*|в реестре|выдача на имя|номер поставки|распорядител\w*|смет[ауы]\w*|сумм[ау]\w*)\b"
)
DEVICE = re.compile(r"(?<!\w)[А-ЯЁA-Z]{1,5}[ -]?\d{2,6}\b")
LOCATE = re.compile(
    r"\b(?:с собой|с собою|захват\w*|взять|принес\w*|при себе|прихват\w*|что брать)\b"
)
BRING = re.compile(
    r"\b(?:с собой|при себе|вз[яе]\w*|бер[еи]\w*|возьм\w*|при[хн]\w*|захват\w*|потребу\w*|нужен|нужна|обязател\w*|понадоб\w*|без)\b"
)
OWN = re.compile(
    r"\b(?:в ответе|ответств\w*|отвеча\w*|занима\w*|ведет|ведут|главн\w*)\b"
)
OWNER = re.compile(
    r"\b(?:назнач\w*|вед[еу]\w*|занима\w*|отвеча\w*|ответств\w*|главн\w*|в ответе|руковод\w*|координ\w*|поруч\w*|закреп\w*|организ\w*)\b"
)
REJECT = re.compile(
    r"\b(?:передум\w*|аннулир\w*|больше не|уже не|не (?:лежит|работает|осталось|хватает|оказалось|нашл\w*|появил\w*|приед\w*|получ\w*|состо\w*|буд\w*|подош\w*|удалось)|законч\w*|отказал\w*|отказались от|отмен\w*)\b"
)
REFS = re.compile(
    r"\b(сегодня|завтра|вчера|суббот|воскресен|четверг|пятниц|понедельник|вторник|среду|будн|праздн|выходн)\w*\b"
)
CONTRAST = re.compile(
    r"\b(?:где|куда|откуда|кто|что|кому|как|когда|во сколько|како\w+)\b"
)
SPEAKER = re.compile(r"\b(?:мне|меня|мой|моя|мои|мое|я)\b")
OTHER = re.compile(r"\b(?:ты|теб[ея]|тво\w*)\b")
UNIT = re.compile(
    r"(?i)\s+(?:экз(?:емпляр\w*|\.?)|кг|минут[уаы]?|сантиметр\w*|рублей|рубля|рубль|часа|часов|грамм\w*|мин\.|метров|тысяч\w*|км|литр\w*|процент\w*|миллион\w*|суток)\b"
)


def local_fact(q, c, e):
    """Check the proposed sentence itself whenever a competing fact is nearby."""
    if not e:
        return False
    question = q.casefold().replace("ё", "е")
    source = c.lower().replace("ё", "е")
    left = re.split(r"[.?!;\n]\s*", source[: e.begin])[-1]
    right = re.split(r"[.?!;\n]\s*", source[e.end :])[0]
    local = left + source[e.begin : e.end] + right
    return not (
        REJECT.search(local)
        or (CUE.search(c) or DEVICE.search(c))
        and len(re.findall(r"\d+", c)) >= 2
        or LOCATE.search(question)
        and not BRING.search(local)
        or OWN.search(question)
        and not OWNER.search(local)
        or SPEAKER.search(question)
        and OTHER.search(local)
        and SPEAKER.search(local)
        or CONTRAST.search(question)
        and not set(REFS.findall(question)) & set(REFS.findall(source))
        <= set(REFS.findall(local))
    )


def complete(q, c, e):
    """A measurement or adjective can have its unit immediately to the right."""
    if e is None:
        return None
    raw = e.quote(c)
    if raw.isdigit():
        unit = UNIT.match(c[e.end :])
        if unit:
            return replace(e, end=e.end + unit.end())
    if re.fullmatch(r"(?i)[а-яё]{2,}(?:ый|ий|ой|ая|яя|ое|ые|ую)", raw):
        after = re.match(r" [а-яё]{3,25}\b", c[e.end :])
        if after and after[0].strip() in re.findall(r"[а-яё]+", q.lower()):
            return replace(e, end=e.end + after.end())
    return e
