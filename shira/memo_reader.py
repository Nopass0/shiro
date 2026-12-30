"""Additional confidence check for a short, unstructured Russian note.

Only accepts a literal subrange. Neither the query nor the note enters any
persistent store. The trained score is conditional on seeing this type of note.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np

from .field_reader import PERIOD, REGION_HEAD
from .record_scope import HEADER, NAME
from .span_confidence import SPLIT, indicators, portion, roots, words

MEMO = "reader_memos.onnx"
REVIEW = "reader_review.onnx"
CHECK = "reader_memo_quality.npz"
CANON = re.compile(r"[^\W_]+")
NUMBER = re.compile(
    r"\d|\b(?:один|одн[ао]|два|двое|две|обе|три|трое|четыре|пять|шесть|семь|восемь|девять|десять|"
    r"\w+надцать|\w+дцать|сорок|сто|тысяч\w*|пол\w*|дважды|трижды|пару|пара|несколько|много|мало|ноль|ни одного)\b"
)
MONEY = re.compile(
    r"(?:₽|€|\$|руб\w*|копе[йек]\w*|евро|доллар\w*|тысяч\w*|сотен|миллион\w*)"
)
DATE = re.compile(
    r"\d|\b(?:сегодн\w*|завтра\w*|вчера\w*|утр\w*|днем|ноч\w*|вечер\w*|обед\w*|сезон\w*|полд\w*|полун\w*|"
    r"зим\w*|летом|весн\w*|осен\w*|понед\w*|вторн\w*|сред[ауые]|четверг\w*|пятниц\w*|суббот\w*|воскрес\w*|"
    r"минут\w*|час\w*|полчас\w*|недел\w*|дн\w*|день|месяц\w*|пол[а-я]{3,})\b"
)
WHICH_TIME = re.compile(
    r"\b(?:когда|каког\w*\s+числа|какую дату|скольк\w+\s+(?:час\w*|времени)|како[ейм]\s+(?:время|день|час)|какого\s+(?:времени|часа|дня)|во сколько|со скольки|до скольки)\b"
)
WHICH_MONEY = re.compile(
    r"\b(?:почем|стоимость|цен[аеуы]|стоит|обош\w*|денег|рубле\w*|сумм\w*|аванс\w*|заплат\w*|плат[ия]\w*|внес\w*|бюджет\w*|стои[лт]\w*)\b"
)
WHICH_COUNT = re.compile(
    r"\b(?:скольк\w*|количеств\w*|весит|размер\w*|длительност\w*|длин[аыу]|тираж\w*)\b"
)
WHICH_PERSON = re.compile(r"\b(?:кто|кем|кого|кому|чей|чья|чье)\b")
WHICH_PLACE = re.compile(r"\b(?:где|куда|откуда|каком месте)\b")
PREP = re.compile(
    r"^(?:у|в|на|во|через|к|под|над|по|из|с|около|за|вдоль|возле|от|после|рядом)\s"
)
REPLACE = re.compile(
    r"\b(?:теперь|уже|вместо|в итоге|затем|только|именно|все же|перенес\w*|все-таки|решили|окончательно)\b"
)
RETIRED = re.compile(
    r"\b(?:планир\w*|но|отмен\w*|был\w*|раньше|хоте\w*|сначала|стар\w*|ошиб\w*|замен\w*|отказ\w*|не|лишь|преж\w*)\b"
)
SKIP = re.compile(
    r"\b(?:сравн\w*|разниц\w*|всего|суммарн\w*|вместе взятых|в сумме|осталось ли|насколько|во сколько раз|процент\w* от|посчит\w*|парол\w*|логин\w*|пинкод\w*|секретн\w+ ключ|код подтверждения)\b"
)
STRUCTURED = re.compile(
    r"(?im)(?:^|[;.\n]\s*)\s*(?:[^\W\d_][\w-]*\s*){1,4}[:—]\s*(?:[^\s])"
)
REVOKED = re.compile(
    r"(?i)\b(?:недейств\w*|неверн\w*|ошибоч\w*|замен[её]н\w*|исправл\w*|отозва\w*|отмен[её]н\w*|аннулир\w*|устар\w*)\b"
)
DATE_STAMP = re.compile(r"(?<!\d)\d{1,2}[:.]\d{2}(?!\d)")
ATOMS = re.compile(r"[\d]+(?:[,.:]\d+)*")
# Avoid changing any implicit scope if a structured field was refused.
BUSINESS = re.compile(
    r"(?i)\b(?:проект[аеуы]?|заказ[ауе]? №|бюджет\w*|приказ\w*|ведомост\w*|заявк\w*|поставк\w*|счет №|счёт №|контракт\w*|акт №|смет[аеуы]|отдел[ауе]?|исполнител\w*)\b"
)


def acceptable(query, context):
    if (
        len(context) > 450
        or len(query) > 176
        or len(context.split()) < 6
        or len(context.split()) > 68
        or len(context.splitlines()) > 5
        or len(query.split()) < 2
        or not query.strip()
        or HEADER.search(context)
        or NAME.search(query)
        or REGION_HEAD.search(context)
        or STRUCTURED.search(context)
        or PERIOD.search(query)
        or REVOKED.search(context)
        or BUSINESS.search(query + " " + context)
        or SKIP.search(query.casefold().replace("ё", "е"))
    ):
        return False
    return set(ATOMS.findall(query)) <= set(ATOMS.findall(context))


def types(query, value):
    money = bool(WHICH_MONEY.search(query))
    time = not money and bool(WHICH_TIME.search(query))
    count = not money and not time and bool(WHICH_COUNT.search(query))
    has_num = bool(NUMBER.search(value))
    has_currency = bool(MONEY.search(value))
    has_time = bool(DATE.search(value))
    return time, count, money, has_num, has_currency, has_time


def usable(question, text, e):
    if not e or not 0 <= e.begin < e.end <= len(text):
        return False
    span = e.quote(text)
    q = question.lower().replace("ё", "е")
    a = span.lower().replace("ё", "е")
    when, count, money, num, currency, timed = types(q, a)
    return not (
        not span.strip()
        or len(span) > 112
        or len(span.split()) > 12
        or re.search(r"[!?;\n]|\.\s+[А-ЯЁ]", span)
        or count
        and (not num or currency or DATE_STAMP.search(span))
        or when
        and (currency or not (timed or num))
        or money
        and (not num or DATE_STAMP.search(span))
        or re.search(r"(?:\bне|\bвместо|\bбез)\s*$", text[: e.begin].lower())
        or re.match(
            r"^\s*(?:отмен\w*|не\s+подош\w*|перенес\w*|больше не|не будет|устар\w*)\b",
            text[e.end :].lower().replace("ё", "е"),
        )
        or re.search(
            r"(?i)\b(?:прежни[йея]|стары[йех]|отменили|раньше|сначала|планировали|хотели)\s+[^.?!;]{0,36}$",
            text[: e.begin],
        )
        and not re.search(
            r"\b(?:раньше|сначала|изначально|первоначально|вначале|прежде)\b", q
        )
    )


def factors(question, text, e, other):
    q = question.lower().replace("ё", "е")
    value = e.quote(text)
    span = value.lower().replace("ё", "е")
    when, count, money, num, currency, timed = types(q, span)
    person = bool(WHICH_PERSON.search(q))
    place = bool(WHICH_PLACE.search(q))
    before = SPLIT.split(text[: e.begin])[-1].lower().replace("ё", "е")
    after = SPLIT.split(text[e.end :])[0].lower().replace("ё", "е")
    right = re.split(r"[,;]|(?:\s(?:но|зато|а)\s)", after)[0]
    left = re.split(r"[,;]|(?:\s(?:но|зато|а)\s)", before)[-1]
    local = roots(words(left + " " + right))
    near = roots(words(before + " " + after))
    related = roots(words(q))
    all_words = roots(words(text))
    another = set()
    for part in SPLIT.split(text):
        if value not in part:
            another |= roots(words(part))
    nterms = len(related)
    here = portion(related, local)
    upper = any(w[0].isupper() for w in CANON.findall(value))
    prep = bool(PREP.search(span))
    decimal = bool(DATE_STAMP.search(span))
    similar = int(other is not None and (other.begin, other.end) == (e.begin, e.end))
    contains = int(
        other is not None and max(other.begin, e.begin) < min(other.end, e.end)
    )
    uncertain = bool(RETIRED.search(left + " " + right))
    replacement = bool(REPLACE.search(left))
    present = bool(other is not None and other.score > 0)
    facts = np.array(
        [
            when,
            count,
            money,
            num,
            currency,
            timed,
            decimal,
            person,
            place,
            upper,
            prep,
            when and (timed or num),
            count and num,
            money and currency,
            person and upper,
            place and prep,
            place and (upper or prep),
            (when and currency)
            or (count and (currency or decimal))
            or money
            and decimal,
            len(related - local) / 5,
            here,
            portion(related, near),
            portion(related, another),
            here - portion(related, another),
            nterms > 0 and related <= all_words,
            nterms > 0 and related <= local,
            nterms > 0 and related <= another,
            nterms > 0 and not related & all_words,
            replacement,
            uncertain,
            bool(RETIRED.search(right)),
            bool(REPLACE.search(after)),
            here * min(e.score, 25) / 10,
            similar,
            contains,
            present,
            similar and present,
            contains and present,
            np.clip(other.score if other is not None else -20, -20, 20) / 10,
            (min(other.boundary, 9) / 4 if other is not None else 0) * similar,
            usable(question, text, e),
        ],
        np.float32,
    )
    return np.concatenate((indicators(question, text, e), facts))


class MemoCheck:
    def __init__(self, models):
        with np.load(Path(models) / CHECK, allow_pickle=False) as z:
            self.beta = z["beta"].astype(np.float64)
            self.cut = float(z["cut"].item())
        if (
            self.beta.shape != (141,)
            or not np.isfinite(self.beta).all()
            or not np.isfinite(self.cut)
        ):
            raise ValueError("invalid short-note weights")

    def score(self, query, text, e, general, extra):
        x = np.concatenate([factors(query, text, e, general), extra])
        if not np.isfinite(x).all():
            return -np.inf
        return float(x @ self.beta[:-1] + self.beta[-1])


class Notes:
    def __init__(self, base, models, encoder):
        from .span_reader import Reader

        self.base = base
        self.models = models
        self.encoder = encoder
        self.check = MemoCheck(models)
        self.reader = Reader(base, models, filename=MEMO)
        self.other = None

    def predict(self, q, c, prose, cancel):
        from .memo_context import echo
        from .memo_scope import anchored, attach, complete, local_fact
        from .span_reader import Reader

        hit = self.reader.predict(q, c, cancel)
        selected = attach(q, c, hit)
        if (
            cancel()
            or not usable(q, c, selected)
            or not anchored(q, c, selected)
            or not local_fact(q, c, selected)
        ):
            return None
        if self.other is None:
            self.other = Reader(self.base, self.models, filename=REVIEW)
        alt = self.other.predict(q, c, cancel)
        if cancel():
            return None
        regular = prose()
        if cancel():
            return None
        extra = echo(q, c, hit, alt, self.encoder, cancel)
        if extra is None or cancel():
            return None
        score = self.check.score(q, c, hit, regular, extra)
        if score < self.check.cut or not np.isfinite(score) or cancel():
            return None
        selected = complete(q, c, selected)
        return selected if usable(q, c, selected) else None
