"""Constrained updates to a user-supplied quote.

Pronouns carry no identity. They are only eligible for an immediate update of
the one related statement in focus. A question cannot manufacture such an
identity. Completion is an exact slice of the original correction.
"""

from __future__ import annotations

import re

from .episodes import _safe
from .fact_turn import ADMIN, NEGATIVE, QUESTION, REJECT, allowed
from .language import clean

PAUSE = re.compile(r"[.!]\s+")
# A modal verb, another assertion, or an instruction cannot be hidden in
# the unparsed half. Internal e-mail, link and sensitive input checks apply to
# the complete message even when only one fragment will be interpreted.
INTRO = re.compile(
    r"(?:я )?(?:ошиб(?:лась|ся|лись)|перепутал[аи]?|не так записа[лн][аи]?|неверно записа[лн][аи]?|"
    r"наврал[аи]?|соврал[аи]?|уточняю|ошибка|поправка|все изменилось|пришло уточнение)"
    r"(?: в (?:одной )?(?:цифре|букве|имени|фамилии|отчестве|адресе)| (?:дату|время|имя|фамилию|отчество|место))?"
)
NO_REPLACEMENT = re.compile(
    r"(?:(?:(?:нов\w*|друг\w*|точн\w*) )?(?:дат[ауы]|времен[ия]|время|места?|ответственн\w*|срок[аи]?|подробност\w+|новост\w+|замены)"
    r"(?: и (?:места|времени|даты))? (?:пока |еще )?(?:нет|неизвестн\w*|не назначен\w*|не определен\w*|не выбра\w*)|"
    r"пока (?:без (?:замены|новостей|подробностей)|не знаю|ничего не известно)|"
    r"(?:уточню|напишу|скажу|расскажу) (?:позже|потом|завтра)|(?:уже )?ничего не известно)"
)
VOID = re.compile(
    r"\b(?:отмен(?:ен\w*|ил\w*|яет\w*)|больше (?:нет|не|там)|не состоится|не будет|переименов\w*|"
    r"поменял\w*|сменил\w*|устар\w*|неизвестн\w*|уже не|не там|забрал\w*|унесл\w*|ошиб\w*|перепут\w*|"
    r"неверно|отлож\w*|не жив\w*|переехал\w*|по другому|перенес\w*|отозвал\w*)\b"
)
BARRIER = re.compile(
    r"\b(?:отмен\w*|больше не|уже не|не (?:будет|состои\w*|там|жив\w*)|неизвестн\w*|"
    r"имя .{1,64} (?:не так|неверно)|унесл\w*|забрал\w*|отлож\w*|переименов\w*|сменил\w*|пропал\w*|устар\w*)\b"
)
RETAIN = re.compile(
    r"\b(?:не|нет|никто не|не стали|не будут|не собирались|все же не|пока не)\s+(?:отмен\w*|перенос\w*|перенес\w*|меня\w*|замен\w*|переимен\w*|отклады\w*|отлож\w*|забрал\w*|перепута\w*|ошиб\w*|унес\w*)\b"
)
PREAMBLE = re.compile(
    r"^(?:хотя нет|ну нет|нет|все таки нет|кстати нет|ой ошибся|ой ошиблась|я ошиблась|я ошибся|я перепутала|я перепутал|это я перепутала|это я перепутал)\s+"
)
NEW_VALUE = re.compile(
    r"^(?:хотя нет|ну нет|нет|поправка|уточняю|точнее|вернее|исправляю|не так|ой ошибся|ой ошиблась)\b"
)
BRIEF = {
    "name": re.compile(
        r"(?:(?:его|её|ее|меня|их) (?:всё же |на самом деле )?(?:зовут|назвали)|(?:его |её |ее |моё |мое )?(?:имя|кличка))[\s—–,:-]+([а-яё-]{2,24}(?:\s+[а-яё-]{2,24})?)",
        re.IGNORECASE,
    ),
    "owner": re.compile(
        r"(?:(?:за (?:него|неё|нее|них|это) )?отвечает|ответственн(?:ый|ая)|руководитель|куратор)[\s—–,:-]+([а-яё-]{2,24}(?:\s+[а-яё-]{2,24})?)",
        re.IGNORECASE,
    ),
    "storage": re.compile(
        r"(?:он|она|оно|они)\s+(?:(?:сейчас|теперь|всё же|все же)\s+)?(?:(?:стоит|лежит|лежат|находится|находятся)\s+)?((?:у|в|на|во|за|под|внутри|около|возле|над|рядом с|перед)\s+[а-яё-]{2,26}(?:\s+[а-яё-]{2,26}){0,4})",
        re.IGNORECASE,
    ),
}
CUE = re.compile(
    r"^(?:хотя\s+нет|ну\s+нет|нет|поправка|уточняю|точнее|вернее|исправляю|не\s+так|ой[, ]+\s*ошиб(?:ся|лась))"
    r"(?:\s*[,:—–!-]\s*|\s+)",
    re.IGNORECASE,
)
BLOCK = re.compile(
    r"\b(?:и|или|но|ли|что|вообще|нас|этом|на самом деле|я|он|она|это|ты|там|там же|кто|правда|хорошо|"
    r"понятно|стоп|опять|вчера|больше|же|предлагаю|уже|еще|все|совсем|недавно|срочно|кажется|наверное|"
    r"плохо|за|другой|правильно|снова|пока|сегодня|утром|сейчас|отсюда|позже|сразу|вот|ладно|извини)\b"
)


def interpretation(text):
    """Keep exactly one clause, or abstain. Never concatenate two clauses."""
    if not isinstance(text, str) or len(text) > 200 or not _safe(text) or "?" in text:
        return None
    pieces = PAUSE.split(text.rstrip(".! "))
    if len(pieces) == 2:
        first, second = pieces
        if re.fullmatch(r"(?:выяснилось |оказалось )?" + INTRO.pattern, clean(first)):
            value = second
        elif relocation(text) or (
            VOID.search(clean(first))
            and NO_REPLACEMENT.fullmatch(clean(second))
            and not RETAIN.search(clean(first))
        ):
            value = first
        else:
            return None
    elif len(pieces) == 1:
        value = pieces[0]
    else:
        return None
    match = CUE.match(value)
    if match and clean(match.group()) in {"хотя нет", "ну нет"}:
        value = value[match.end() :]
    return value if allowed(value) else None


def binding(kind):
    return "name" if kind == "pet" else kind


def short_value(text, kind, voice=False):
    from .fact_context import HOUR_ONLY, short_time, spoken_time, validate

    if not allowed(text) or "?" in text:
        return None
    if kind == "time":
        value = short_time(text)
        if not value or not voice and HOUR_ONLY.fullmatch(value.casefold()):
            return None
        return spoken_time(value)
    pattern = BRIEF.get(binding(kind))
    pre = CUE.match(text.strip())
    if not pre or pattern is None:
        return None
    s = text.strip()[pre.end() :].rstrip(".! ")
    m = pattern.fullmatch(s)
    if not m:
        return None
    value = m[1]
    q = clean(value)
    if (
        ADMIN.search(q)
        or REJECT.search(q)
        or QUESTION.search(q)
        or NEGATIVE.search(q)
        or not validate(binding(kind), value)
    ):
        return None
    if binding(kind) in ("name", "owner"):
        if BLOCK.search(q):
            return None
        if any(
            x
            in {
                "буду",
                "куда",
                "встреча",
                "окно",
                "команда",
                "ответ",
                "выход",
                "имя",
                "кто-то",
                "кличка",
                "выполни",
                "работа",
                "минут",
                "поезд",
                "дома",
                "родители",
                "никто",
                "раньше",
                "любой",
            }
            for x in q.split()
        ):
            return None
        # Mononyms are common in unpunctuated ASR. A two-word proper name
        # needs title case in typed text to exclude a free verb phrase.
        if len(q.split()) > 1 and not all(w[0].isupper() for w in value.split()):
            return None
    return value


def brief_kind(text):
    if not allowed(text) or "?" in text or not NEW_VALUE.match(clean(text)):
        return ""
    return next((k for k in BRIEF if short_value(text, k)), "")


CORRECTABLE = {"name", "pet", "owner", "storage", "time"}


def concerns(text, original, kind):
    if binding(kind) != "name":
        return True
    first_person = re.search(
        r"\b(?:меня зовут|мое (?:полное )?имя|зови меня|называй меня)\b",
        clean(original),
    )
    own = re.search(r"\b(?:меня зовут|мое имя)\b", clean(text))
    return bool(first_person) == bool(own)


def focus_kind(text, raw):
    from .fact_context import NAME_CUE, OWNER, STORAGE

    if (
        not raw
        or raw.mode != "tell"
        or raw.kind == "none"
        or not raw.subject
        or not raw.value
        or raw.mode_gap < 2.5
    ):
        return None
    q = clean(text)
    if VOID.search(q) or NEGATIVE.search(q):
        return None
    if NAME_CUE.search(q) and raw.kind in {"name", "pet", "owner"}:
        # The two name heads can disagree strongly over person vs animal.
        # A literal naming verb and a single explicit referent are enough
        # to keep the short correction bound to this one field.
        if raw.kind_gap >= 1.2 or (
            raw.kind in {"name", "pet"}
            and re.fullmatch(
                r"(?:(?:моего|мою|нашего|нашу|моей|нашей) )?[а-я-]{3,26}(?: [а-я-]{3,26}){0,3} (?:зовут|назвали) [а-я-]{2,24}(?: [а-я-]{2,24})?",
                q,
            )
            and clean(raw.subject) in q.split(" зовут ")[0]
            and q.endswith(clean(raw.value))
        ):
            return "name"
        return None
    if raw.kind_gap < 2.5:
        return None
    if OWNER.search(q) and raw.kind == "owner":
        return "owner"
    if STORAGE.search(q) and raw.kind == "storage":
        return "storage"
    return None


def correction(text, raw):
    if not allowed(text) or "?" in text:
        return False
    q = clean(text)
    if (
        ADMIN.search(q)
        or QUESTION.search(q)
        or REJECT.search(q)
        or re.search(
            r"\b(?:что если|ли|можно|думаю|кажется|сможешь|прошу|планирую|предлагаю)\b",
            q,
        )
    ):
        return False
    if RETAIN.search(q):
        return False
    if VOID.search(q) and (
        BARRIER.search(q)
        or re.search(r"\b(?:имя|кличку|время|дату|день|место|название)\b", q)
    ):
        return True
    return bool(
        raw
        and raw.mode == "tell"
        and raw.kind in {"name", "pet", "likes", "owner"}
        and raw.subject
        and raw.value
        and min(raw.kind_gap, raw.mode_gap) > 2.5
        and re.search(
            r"\b(?:сказал\w*|решил\w*|выяснил\w*|написал\w*|перепутал\w*)\b", q
        )
    )


# A compact, signed-off storage construction that has an explicit direct
# referent in clause one. Both sides stay in the same original sentence pair.
RELOCATE = re.compile(
    r"для ((?:[а-яё\-]{2,28}\s+){0,4}[а-яё\-]{3,28}) (?:я |мы )?(?:наш[её]л|нашл[аи]|выбра[лн][аи]?|подобрал[аи]?) (?:новое |другое )?место(?: получше)?",
    re.IGNORECASE,
)
NOW = re.compile(
    r"(?:теперь|сейчас) (?:он|она|они|оно) ((?:под|за|в|на|над|у|внутри|рядом с|около)\s+[а-яё\-]{2,26}(?:\s+[а-яё\-]{2,26}){0,4})",
    re.IGNORECASE,
)


def relocation(text):
    """An optional two-clause source. Return separate anchor and location."""
    if not isinstance(text, str) or len(text) > 200 or "?" in text or not _safe(text):
        return None
    parts = PAUSE.split(text.strip().rstrip(".!"))
    if len(parts) != 2:
        return None
    a, b = parts
    m = RELOCATE.fullmatch(a)
    z = NOW.fullmatch(b)
    if not m or not z or not allowed(a) or not allowed(b):
        return None
    if any(p.search(clean(text)) for p in (REJECT, ADMIN, QUESTION, NEGATIVE, VOID)):
        return None
    return m[1], z[1]


COMPLEMENT = re.compile(
    r"\b(?:под|за|над|из|перед|возле|рядом с|около|внутри|слева от|справа от|между|на|в|у) +[а-яё\-]{2,26}(?: +[а-яё\-]{2,26}){0,3} +$",
    re.IGNORECASE,
)
RELATION = re.compile(
    r"\b(?:убрал\w*|леж\w*|оставил\w*|положил\w*|спрятал\w*|хран\w*|держал\w*|отн[её]с\w*|стоит|переложил\w*)[\s,:-]+$",
    re.IGNORECASE,
)


def extend_location(text, begin, end):
    """Only include a second locative licensed by an adjacent storage verb."""
    value = text[begin:end]
    match = COMPLEMENT.search(text[:begin])
    if not match or not RELATION.search(text[: match.start()]):
        return value
    prefix = clean(match[0]).split()
    if any(
        w
        in {
            "вчера",
            "сегодня",
            "потом",
            "позже",
            "утром",
            "который",
            "этот",
            "час",
            "дня",
            "часов",
            "днем",
            "вечером",
            "назад",
            "время",
            "а",
            "когда",
            "или",
        }
        for w in prefix
    ):
        return value
    if not re.match(
        r"(?i)^(?:за|под|в|на|у|возле|около|справа от|слева от|внутри|рядом с)\s+",
        value,
    ):
        return value
    return text[match.start() : end]
