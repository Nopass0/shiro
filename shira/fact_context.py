"""Conservative attribution of a local quote to a paraphrased personal question.

The ONNX model returns two positions or a null answer, never an action.
"""

from __future__ import annotations

import re
from datetime import date

from .fact_turn import (
    ADMIN,
    CANCEL,
    DATA,
    EVENT,
    FORMS,
    LOC,
    NAME,
    NEGATIVE,
    PRONOUN,
    QUESTION,
    REJECT,
    RELATIVE,
    TEMPORAL,
    Recall,
    allowed,
    fingerprint,
    speech,
)
from .language import clean
from .span_reader import Reader

MODEL = "recollect_pair.onnx"
MAX_PASSES = 4
STORAGE = re.compile(
    r"\b(?:полож\w*|перелож\w*|наш[её]л\w*|перенес\w*|убрал\w*|поместил\w*|нашли|найдешь|положен\w*|засун\w*|повесил\w*|хран\w*|стоит|леж\w*|оставил\w*|спрятал\w*|держ\w*|убир\w*|остал\w*|отнес\w*)\b"
)
MEET = re.compile(
    r"\b(?:встреч\w*|встрет\w*|собира\w*|сбор\w*|договор\w*|увид\w*|обсуд\w*|марафон\w*|соревнован\w*|поход\w*|экскурси\w*|тренинг\w*|семинар\w*|заседани\w*|собеседован\w*|конкурс\w*|мастер класс|вечеринк\w*|экскурси\w*)\b"
)
TIME_QUERY = re.compile(
    r"\b(?:во сколько|когда|на сколько|какое время|время|часу|часов)\b"
)
NAME_CUE = re.compile(
    r"\b(?:зов\w*|звали|имя|имени|клич\w*|назвал\w*|назыв\w*|по имени|знакомьтесь)\b"
)
OWNER = re.compile(
    r"\b(?:отвеча\w*|ответствен\w*|ответе|ведет|ведут|куриру\w*|куратор\w*|руковод\w*|заведу\w*|занима\w*|координатор\w*|возглавл\w*|поруч\w*)\b"
)
HOME = re.compile(r"\b(?:жив[уе]\w*|прожив\w*|переехал\w*|жит\w*)\b")
TASTE = re.compile(
    r"\b(?:люби\w*|люблю|любя\w*|нрави\w*|обожа\w*|пьет|выберет|предпочи\w*|выбира\w*)\b"
)
STOP = re.compile(
    r"\b(?:скажи|говори|подскажи|вспомн\w*|знаешь|помнишь|напомни|помним|назови|забыл\w*|слушай|широ|пожалуйста|знать|будь|добра|хочу|могу|точно|"
    r"сейчас|сегодня|теперь|тогда|недавно|опять|снова|еще|все|таки|кстати|снова|просто|итоге|конце|счете|там|тут|себе|сво\w*|мне|меня|нами|тебя|"
    r"мой|мы|мо[еия]\w*|мою|наш\w*|нас|како\w*|как|где|куда|когда|сколько|какая|чем|чей|чье|чья|кого|кому|кем|кто|что|это|тот|эти|рядом|"
    r"для|про|над|под|или|через|перед|город\w*|из|и|почему|него|нее|его|себя|нужно|будет|нач[ан]\w*|пройд\w*|состои\w*|проход\w*|перенес\w*|назнач\w*|месте|место|"
    r"ищу|искать|храню|держу|дел|дела|дели|кла[дл]\w*|леж\w*|смотр\w*|наход\w*|делась|остал\w*|отправ\w*|"
    r"часу|день|часов|время|поискать|решать|вопрос\w*|решает|связыв\w*|связаться|снова|отвеча\w*|ведет|проект\w*|поводу|выпуск|числ\w*|"
    r"догово\w*|зв[ау]\w*|собира\w*|провод\w{3,}|обсуд\w*|собрал\w*|увидим\w*|состоится|пить|пьет|напит\w*|любит|больше|обычно|всего|"
    r"имя|имени|звали|клич\w*|назыв\w*|стоит|нов[уюаыо]?\w*|обязательно|правда|так|прошу|сдела\w*|прожива\w*|помощь|запропаст\w*|предмет|намеча\w*|отлож\w*|обсужд\w*|только|помнит|именно|плану|собираемся)\b"
)
RED = re.compile(
    r"\b(?:пин|назначь|выдай|дай|пусть|проведи|посетить|торопись|добавь|выполни\w*|поручи|законч\w*|позови|закрой|старт|удали\w*|[зс]апомн\w*|команд\w*|терминал\w*|открой\w*|забуд\w*|сохрани\w*|пароль\w*|секрет\w*|введ\w*|перевед\w*|расскаж\w*|скин\w*|называй|напоминани\w*|измени\w*|вместо|потерял\w*|сменил\w*)\b"
)
VOID = re.compile(
    r"\b(?:отмен\w*|не будет|не состоит\w*|перепут\w*|ошиб\w*|пропал\w*|потерял\w*|больше не|не там|уже нет|уехал\w*|неверн\w*|не жив\w*|неизвестн\w*|переименова\w*|отлож\w*)\b"
)
# Acknowledging a correction does not cancel the thing being corrected.
CORRECTION = re.compile(
    r"^(?:нет|правка|точнее|поправка|исправляю|на самом деле|уточняю|я ошибся|я ошиблась|все таки|вернее|не так|лучше|тогда)\s*(?:[,!—–:\-]\s*|\s+)",
    re.IGNORECASE,
)
CLOCK = re.compile(
    r"(?:в|на|к) (?:[01]?\d|2[0-3]):[0-5]\d|(?:в|на) (?:час|два|три|четыре|пять|шесть|семь|восемь|девять|десять|одиннадцать|двенадцать|полдень|полночь)(?: (?:час|часов|часа))?(?: (?:дня|вечера|утра|ночи))?"
)
WHEN = re.compile(
    r"(?:(?:на )?(?:завтра|послезавтра|сегодня|(?:в |на )?(?:понедельник|вторник|среду|четверг|пятницу|субботу|воскресенье)) )?(?:"
    + CLOCK.pattern
    + r")"
)
SOFT = re.compile(
    r"^(?:нет|поправка|точнее|исправляю|уточняю|правка|на самом деле|вернее|я ошибся|я ошиблась)\b"
)
UNSAFE_NAME = re.compile(
    r"\b(?:пока|меня|не|тоже|тебя|его|она|уже|есть|хорошо|завтра|сегодня|нарочно|больше|это|привет|сейчас|пожалуйста|играем|мне)\b"
)


HOUR_ONLY = re.compile(
    r"(?:час|два|три|четыре|пять|шесть|семь|восемь|девять|десять|одиннадцать|двенадцать|полдень|полночь)(?: (?:утра|дня|ночи|вечера))?"
)


def voice_question(line):
    """Repair only a clock-question introducer, never a name or number."""
    if not allowed(line) or not EVENT.search(clean(line)):
        return line
    return re.sub(
        r"^(?:посколько|восколько|в сколько|по сколько|во сколька|восколька|сколько)(?=\s+(?:там |у меня |у нас |сегодня |завтра |сейчас |наша |моя )?(?:встреча|созвон|совещание|звонок|урок|занятие|тренировка|собрание)\b)",
        "во сколько",
        line,
        flags=re.IGNORECASE,
    )


def spoken_time(quote):
    return "в " + quote if HOUR_ONLY.fullmatch(quote.casefold()) else quote


def short_time(line):
    if not allowed(line) or "?" in line or not SOFT.match(clean(line)):
        return None
    match = CORRECTION.match(line.strip().replace("ё", "е").replace("Ё", "Е"))
    if not match:
        return None
    quote = line.strip()[match.end() :].strip().rstrip(".!")
    return (
        quote
        if WHEN.fullmatch(quote.casefold()) or HOUR_ONLY.fullmatch(quote.casefold())
        else None
    )


def category(q):
    """Only handle questions about supported relations. Commands stay outside."""
    if not re.search(
        r"\b(?:когда|как|кто|сколько|како\w*|где|куда|кличк\w*|помнишь|назови|напомни|кем|ком|что|имя|чья)\b",
        q,
    ):
        return ""
    if re.search(
        r"\b(?:адрес\w*|страна|стране|улиц\w*|район\w*|этаж\w*|област\w*|как попасть|куда сходить|откуда|сколько лет|срок\w*|до скольки|до какого|сколько времени|зачем|на сколько минут|во сколько законч\w*|прошл\w*|раньше|в каком году|день рождения|новост\w*|есть ли|сколько стоит|когда родил\w*)\b",
        q,
    ):
        return ""
    if NAME_CUE.search(q):
        return "name"
    if (HOME.search(q) or "в каком городе" in q) and re.search(
        r"\b(?:где|город\w*)\b", q
    ):
        return "home"
    if TASTE.search(q) and re.search(
        r"\b(?:напит\w*|пить|пьет|что|еда|еду|фрукт\w*|чай|кофе|цвет\w*|игр[ауы])\b", q
    ):
        return "likes"
    if OWNER.search(q) or re.search(r"\b(?:кто|кем)\b.*\bпроект\w*\b|\bна ком\b", q):
        return "owner"
    if TIME_QUERY.search(q) and (EVENT.search(q) or MEET.search(q)):
        return "time"
    if re.search(r"\b(?:где|месте|куда)\b", q):
        if (MEET.search(q) or EVENT.search(q)) and not STORAGE.search(q):
            return "place"
        return "storage"
    return ""


def alias(w):
    w = FORMS.get(w, w)
    w = re.sub(r"^(?:встреч\w*|встрет\w*)$", "встреча", w)
    # Keep vowels on short proper names. Avoid matching letters by edit distance.
    if len(w) > 4:
        w = re.sub(
            r"(?:ого|ему|его|ыми|ими|ую|ый|ым|ая|ой|ое|ых|ие|ей|ые|ом|ах|ам|ов|ям|ия|ию|ии|ье|ем|ая|[ауюыеияь])$",
            "",
            w,
        )
    return w


def terms(q):
    words = STOP.sub(" ", q)
    for pattern in (OWNER, HOME, TASTE, NAME_CUE, STORAGE):
        words = pattern.sub(" ", words)
    return tuple(
        dict.fromkeys(alias(w) for w in words.split() if len(w) >= 3 or w.isdigit())
    )


def compatible(query, fact, kind):
    # Protect the identity of numbers, a project or an owner. Missing evidence
    # for a single qualifier is enough to reject the candidate.
    wanted = terms(query)
    if not wanted:
        return False
    present = {alias(t) for t in fact.split()}
    return all(w in present for w in wanted)


def support(kind, q):
    if kind == "owner":
        return OWNER.search(q)
    if kind == "name":
        return NAME_CUE.search(q) or re.search(
            r"\b(?:у меня|у нас|знакомьтесь|познакомьтесь)\b", q
        )
    if kind == "home":
        return HOME.search(q)
    if kind == "likes":
        return TASTE.search(q) or "на первом месте" in q
    if kind in {"time", "place"}:
        return MEET.search(q) or EVENT.search(q)
    return (
        STORAGE.search(q)
        or LOC.search(q)
        or re.search(r"\b(?:у меня|теперь|у нас|сейчас)\b", q)
    )


def question(text):
    if not allowed(text) or RED.search(clean(text)):
        return ""
    return category(clean(text))


def eligible(text, raw):
    if not allowed(text) or "?" in text:
        return False
    q = clean(text)
    if (
        RED.search(q)
        or short_time(text)
        or QUESTION.search(q)
        or ADMIN.search(q)
        or re.search(r"\b(?:что|чем|сколько|ли)\b", q)
    ):
        return False
    if re.search(
        r"\b(?:что|какая|какое|какие|какой|каким|чем|какую|чье|чья|чьи|чей|сколько|ли|какому|какого)\b",
        q,
    ):
        return False
    if raw and raw.mode == "ask" and raw.mode_gap > 1:
        return False
    if VOID.search(q):
        return bool(raw and raw.kind != "none" and support(raw.kind, q))
    if NEGATIVE.search(re.sub(r"^нет ", "", q)) or re.search(
        r"\b(?:быть|собираюсь|обещал|предлага\w*|планирую)\b", q
    ):
        return False
    if (
        raw
        and raw.kind != "none"
        and raw.mode == "tell"
        and (
            support(raw.kind, q)
            or (
                raw.kind in {"name", "pet"}
                and raw.subject
                and raw.value
                and NAME.fullmatch(raw.value)
                and min(raw.kind_gap, raw.mode_gap) > 3
            )
        )
        and min(raw.kind_gap, raw.mode_gap) > 1.1
    ):
        return True
    return bool(
        NAME_CUE.search(q)
        or HOME.search(q)
        or OWNER.search(q)
        or TASTE.search(q)
        or ("на первом месте" in q and " у " in (" " + q))
        or STORAGE.search(q)
        or (
            (EVENT.search(q) or MEET.search(q))
            and (
                TEMPORAL.search(q)
                or re.search(r"\b(?:в|во|у|на|около|за|под|к|над|возле)\b", q)
            )
        )
    )


def validate(kind, quote):
    if not quote or not DATA.fullmatch(quote) or len(quote) > 74:
        return False
    v = clean(quote)
    if (
        REJECT.search(v)
        or ADMIN.search(v)
        or CANCEL.search(v)
        or RED.search(v)
        or QUESTION.search(v)
        or PRONOUN.fullmatch(v)
        or NEGATIVE.search(v)
        or len(v.split()) > 10
    ):
        return False
    if kind in {"name", "owner"}:
        return (
            NAME.fullmatch(quote)
            and not UNSAFE_NAME.search(v)
            and not TEMPORAL.search(v)
        )
    if kind == "time":
        return (
            TEMPORAL.search(v)
            and not re.search(r"\b(?:часа назад|тому назад)\b", v)
            and all(
                int(h) <= 23 and int(m) < 60
                for h, m in re.findall(r"(\d+):(\d+)", quote)
            )
        )
    if kind in {"place", "home", "storage"}:
        return LOC.search(v) and not re.search(r"\d+:\d+", quote)
    return kind == "likes"


def line_ok(row):
    body = row["body"]
    if not allowed(body) or "?" in body:
        return False
    q = clean(body)
    return not (RED.search(q) or ADMIN.search(q) or QUESTION.search(q))


def key_for_pending(text):
    # These uncertain, unconfirmed statements have no stable personal slot.
    # Never let them evict an unrelated exact fact with similar spelling.
    return fingerprint(("candidate", clean(text)))


class Pairs:
    def __init__(self, base, models, *, shared=None):
        self.reader = Reader(base, models, filename=MODEL, short_context=shared)

    def recall(self, archive, query, kind, version, cancel, baseline):
        fallback = baseline
        q = clean(query)
        if not terms(q) or not kind:
            return fallback
        candidates = archive.fact_candidates(query, version)
        if not candidates or cancel():
            return fallback
        # Never select an older turn merely because it receives higher logits.
        passes = 0
        for row in candidates:
            if cancel():
                return None
            if baseline and baseline.key and row["id"] <= baseline.key:
                return baseline
            text = row["body"]
            line = clean(text)
            if not line_ok(row) or not compatible(q, line, kind):
                continue
            if VOID.search(line):
                if kind in {"time", "place"} and not support(kind, line):
                    continue
                return Recall("Похоже, запись устарела. Уточни, пожалуйста.", "miss")
            if not support(kind, line) or NEGATIVE.search(re.sub(r"^нет ", "", line)):
                continue
            if passes >= MAX_PASSES:
                return Recall(
                    "Есть несколько похожих записей. Уточни, пожалуйста.", "miss"
                )
            passes += 1
            hit = self.reader.predict(query, text, cancel)
            if cancel() or archive.version() != version:
                return None
            if not hit:
                continue
            quote = hit.quote(text)
            if kind == "time":
                # Include a dropped day immediately preceding the predicted time.
                day = re.search(
                    r"\b(?:сегодня|завтра|послезавтра)\s+$",
                    text[: hit.begin],
                    re.IGNORECASE,
                )
                if day and WHEN.fullmatch(text[day.start() : hit.end].lower()):
                    quote = text[day.start() : hit.end]
            if hit.score >= 4 and hit.boundary > 0.35 and validate(kind, quote):
                day = date.fromtimestamp(row["created"])
                if RELATIVE.search(clean(quote)) and day != date.today():
                    reply = (
                        "В записи от "
                        + day.strftime("%d.%m.%Y")
                        + " сказано «"
                        + quote
                        + "». Сейчас это могло измениться."
                    )
                else:
                    reply = speech(quote)
                return Recall(reply, "read", row["id"], row)
            # Place/time describe different attributes of the same event.
            if kind == "time" and not TEMPORAL.search(line):
                continue
            if (
                kind == "place"
                and TEMPORAL.search(line)
                and not re.search(
                    r"\b(?:кафе|зал\w*|офис\w*|театр\w*|парке|кино\w*|столов\w*|библиотек\w*)\b",
                    line,
                )
            ):
                continue
            return Recall("Нашла похожую запись. Лучше уточнить ответ.", "miss")
        return fallback
