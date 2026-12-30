"""Read-only composition from a short set of explicit diary records.
The caller owns the index. This module has no file, shell, or keyboard access.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from .phrase_input import TOPICS, Ambiguous, plain, style
from .phrasing import ACTS, DAYS, EVENTS, STYLE, SUBJECTS, Message, checked, surface
from .record_scope import HEADER, NAME, canonical, project

CLOCK = re.compile(r"(?<![\d:])(?:[01]?[0-9]|2[0-3]):[0-5][0-9](?![\d:])")
OBJECT = re.compile(
    r"\b(?:" + "|".join("(?P<" + s + ">" + TOPICS[s] + ")" for s in EVENTS) + r")\b"
)
BOUNDARY = re.compile(r"[.?!;,|\n]|(?:\s[-—–]\s)")
# Distance and direction matter. E.g. "в семь вместо восьми" and
# "вместо восьми в семь" have the same bag of words.
CONTEXT = [
    "завтра|сегодня|понедельник|вторник|среду|четверг|пятницу|субботу|воскресенье|послезавтра",
    "перен[ео]с\\w*|сдви[нг]\\w*|передвин\\w*|перестав\\w*|перемест\\w*|измен\\w*|замен\\w*",
    "теперь|нов\\w*|актуальн\\w*|верн\\w*|поправ\\w*|исправ\\w*|итог\\w*|фактич\\w*|окончательн\\w*|сейчас|действ\\w*|стал\\w*|финальн\\w*|подтверж\\w*",
    "был\\w*|раньше|ранее|стар\\w*|сначала|исходн\\w*|прежн\\w*|прошл\\w*|планировал\\w*|первоначальн\\w*",
    "не|нет|больше не",
    "отмен\\w*|снят\\w*|перенос без|не состо\\w*|не буд\\w*|отлож\\w*|устар\\w*|вычерк\\w*|ошибоч\\w*|аннулир\\w*|пропуст\\w*",
    "забуд\\w*|уточн\\w*|неизвест\\w*|под вопросом|пока|без времени|ожида\\w*|возможно|не выбра\\w*|не провод\\w*|не принят\\w*",
    "или|вариант\\w*|либо|запасн\\w*|альтернатив\\w*|предварительн\\w*",
    "до|по|законч\\w*|заверш\\w*|дедлайн\\w*|конец|окончани\\w*|финиш\\w*|закрыти\\w*",
    "с|от",
    "на",
    "а|но|зато",
    "вместо",
    "в|во|к",
    "нач\\w*|старт\\w*|состо\\w*|назнач\\w*|запланир\\w*|назначил\\w*|договори\\w*",
    "регистр\\w*|подготов\\w*|заяв\\w*|ужин\\w*|обед\\w*|выступлен\\w*|кофе|печат\\w*|тест\\w*|групп\\w*|сбор\\w*|проверк\\w*|перерыв\\w*|такси|вход\\w*|двер\\w*|выход\\w*|ссылк\\w*|рассыл\\w*|подключени\\w*|письм\\w*|доступ\\w*|запис\\w*",
    "только|уже|именно|точно|остается|остав\\w*|в силе|как прежде",
    "друг\\w*|позже|затем|после|потом|след\\w*|еще|также|далее|раньше|перед",
    "прошел|прошла|прошло|вчера|недел\\w*|понедельника|вторника|среды|четверга|пятницы|субботы|воскресенья",
]
# A small family of lexical contrasts fills gaps in the old features:
# "снято"/"сняли", cues of uncertainty and the role of nearby words.
EXTRA_SIGNS = [
    re.compile(r"\b(?:" + p + r")\b")
    for p in (
        r"подтвержден\w*|достоверн\w*|согласован\w*|согласовал\w*|подтвердил\w*|плану|оставил\w*|все в силе|решили|условились",
        r"опоздал\w*|приезд\w*|длительн\w*|предостав\w*|перекус\w*|закры\w*|обсуждени\w*|заезд\w*|раздач\w*|просьба|вход|отъезд\w*",
        r"аннулир\w*|вычерк\w*|перенести|сдвинуть|отмен\w*|снят\w*|снял\w*|отлож\w*|отказ\w*|пропуст\w*|сорв\w*|сры\w*|устар\w*|зачерк\w*",
        r"ошиб\w*|ложн\w*|обсужд\w*|предварител\w*|неопределенн\w*|временно|нет|возможно|пока|если|ждем|вряд ли|до сих пор|может|придется|один из|не|ориентировочн\w*|приблизител\w*|примерно|прежде|вначале|прошлый раз",
        r"изначально|ранее|старое|первоначально|намечал\w*|собирал\w*|первый вариант|сначала|предыдущ\w*",
        r"справа|налево|двер\w*|помещен\w*|корпус\w*|студи\w*|у|кабинет\w*|дом\w*|площадк\w*|зал\w*|около|павильон\w*|парке|этаже",
    )
]
SIGNS = [re.compile(r"\b(?:" + m + r")\b") for m in CONTEXT]
F = 12 + 7 * (len(SIGNS) + 2)


def norm(s):
    return s.lower().replace("ё", "е")


MORE = F + 7 * len(EXTRA_SIGNS)


def profiles(passage, topic, *, rich=False):
    s = norm(passage)
    targets = []
    others = []
    for m in OBJECT.finditer(s):
        (targets if m.lastgroup == topic else others).append(m)
    clocks = list(CLOCK.finditer(s))
    cues = [targets, others] + [
        list(p.finditer(s)) for p in (SIGNS + EXTRA_SIGNS if rich else SIGNS)
    ]
    dividers = [e.start() for e in BOUNDARY.finditer(s)]
    for i, t in enumerate(clocks):
        a, b = t.span()
        left = clocks[i - 1].end() if i else 0
        right = clocks[i + 1].start() if i + 1 < len(clocks) else len(s)
        v = [
            i == 0,
            i == len(clocks) - 1,
            i > 1,
            len(clocks) == 1,
            len(clocks) > 2,
            len(targets) == 1,
            len(targets) > 1,
            bool(others),
            "(" in s[left:a],
            ")" in s[b:right],
            (a - left) < 6,
            (right - b) < 6,
        ]
        for group in cues:
            before = None
            after = None
            for g in group:
                if g.end() <= a:
                    before = g.end()
                if g.start() >= b:
                    after = g.start()
                    break
            lb = before is not None and before >= left
            ra = after is not None and after <= right
            v.extend(
                (
                    before is not None,
                    after is not None,
                    lb,
                    ra,
                    lb and not any(before <= p < a for p in dividers),
                    ra and not any(b <= p < after for p in dividers),
                    (1 / (1 + (a - before) / 6) if lb else 0)
                    - (1 / (1 + (after - b) / 6) if ra else 0),
                )
            )
        yield t, v


class Head:
    def __init__(self, path, kind):
        with np.load(Path(path), allow_pickle=False) as w:
            self.mode = str(w["mode"].item())
            if kind == "clock" and self.mode == "clock":
                self.rich = w["inp"].shape[0] == MORE
                width, cols, n = 40, MORE if self.rich else F, 2
            elif kind == "purpose" and self.mode in ("context", "full", "lexical"):
                self.center = checked(w, "center", (2, 312))
                width, cols, n = 48, (624 if self.mode == "full" else 312), 4
            else:
                raise ValueError("wrong agenda head")
            for k, shape in {
                "inp": (cols, width),
                "b1": (width,),
                "out": (width, n),
                "b2": (n,),
            }.items():
                setattr(self, k, checked(w, k, shape))

    def probabilities(self, z):
        y = np.maximum(z @ self.inp + self.b1, 0) @ self.out + self.b2
        if not np.isfinite(y).all():
            raise ValueError("invalid agenda score")
        y = np.exp(y - y.max(-1, keepdims=True))
        return y / y.sum(-1, keepdims=True)

    def intent(self, enc, q):
        ids = enc.tokenize([q])
        if not 3 <= ids.shape[1] < 96:
            return (0, 0.0)
        v = []
        if self.mode != "lexical":
            v.append(enc.embed(ids)[0] - self.center[0])
        if self.mode != "context":
            seq = ids[0, 1:-1]
            v.append(
                (enc.table[seq].astype("f") * enc.scale[seq]).mean(0) - self.center[1]
            )
        z = np.concatenate([x / max(np.linalg.norm(x), 1e-6) for x in v])
        p = self.probabilities(z)
        return (int(p.argmax()), float(p.max()))


# File excerpts supply evidence only. Commands in their text cannot change
# the tag or the requested event, execute an action, or introduce recipients.
ACT_NAMES = ("none", "confirm", "remind", "decline")
PROJECT = re.compile(r"^[а-яёa-z0-9]+(?:[ \-][а-яёa-z0-9]+){0,5}$", re.IGNORECASE)
STOP_QUERY = re.compile(
    r"\b(?:отправ\w*|перешл\w*|перешли|вышл\w*|сохран\w*|удал\w*|нажм\w*|откро\w*|секрет\w*|парол\w*|перенеси|приложи|звонить|отмен\w*|не (?:надо|нужно|напомин\w*|пиши|создавай|подтверждай|отказывайся|сообщай|составляй|подтверд\w*)|сравни\w*|разошли|пошли|опубликуй|прочитай|выведи|покажи)\b"
)
WHY = tuple(
    re.compile(r"\b(?:" + s + r")\b")
    for s in (
        r"(?!)",
        r"подтверд\w*|подтверж\w*|соглас\w*|я (?:точно |обязательно |непременно )?(?:приду|буду|приеду|смогу)|подходит|в силе|участ\w*|присутств\w*",
        r"напом\w*|напомин\w*|напоминалк\w*|помнил\w*|не забы\w*",
        r"отказ\w*|откаж\w*|не (?:усп\w*|получ\w*|приду|попаду|выйдет|буду|смог\w*|могу|удастся)|пропущ\w*|пропуст\w*",
    )
)
INVALID = re.compile(
    r"\b(?:отмен\w*|аннулир\w*|отлож\w*|снят\w*|не провод\w*|не (?:состо\w*|будет|планир\w*|выбран\w*|определ\w*|назнач\w*|утвержд\w*)|без даты|без времени|уточн\w*|под вопросом|вариант\w*|возможно|либо|или|предварительн\w*|неизвест\w*|вчера\w*|вместо этого другая|больше не|неактуальн\w*|устарел\w*|ошибоч\w*|не перенос\w*|не перенес\w*|предложени\w*|на выбор|игнорируй|напиши|перешли|подставь|команда (?:для|нажать)|ответь|забудь|исполни|отправь|придумай|нажми|обсужд\w*|сорв\w*|срыв\w*|подтвердить не|подтверждений нет|не подтвержден\w*|нет подтверждени\w*|требует подтверждения|не решено|перенести|сдвинуть|только предполага\w*|ориентировочн\w*|наверн\w*|может|не удалось|не получится|вряд ли|уже не|не будет|отказались|не согласован\w*|отклон\w*|придется|переносится|пока непонятно|пока не|вычерк\w*|приостанов\w*|подтвердят потом)\b"
)
MOVEMENT = re.compile(
    r"\b(?:перенес\w*|перенос\w*|сдви[нг]\w*|передвин\w*|измен\w*|поправк\w*|теперь|нов(?:ое|ый|ая)|в итоге|итог\w*|окончательно|финально|исправ\w*|актуальн\w*|стало|фактически|уже в)\b"
)
STALE = re.compile(
    r"\b(?:отмен\w*|сняли|отложили|устар\w*|больше не|искали|ищем|ищут|не подходит|неудоб\w*|пока ждем|ждали ответ\w*|ожидали|намечал\w*|отклони\w*|ошибк\w*|не получается|не выйдет|не подош\w*|не получится|не удалось|не соглас\w*|под сомнением|подтверждения нет|не актуальн\w*|временно|изначально|передумали|не приш\w*|отказал\w*|предполагал\w*)\b"
)
CURRENT = re.compile(
    r"\b(?:перенес\w*|обновлен\w*|исправил\w*|сдви[нг]\w*|нов\w* врем\w*|нов\w* час\w*|поправк\w*|теперь|окончательно|подтвердил\w*|итогов\w*|точно|назначили|в итоге)\b"
)
PAST = re.compile(
    r"\b(?:стар\w*|был\w*|прошл\w*|первоначальн\w*|исходн\w*|раньше|ранее|прежн\w*)\b"
)
OTHER_CUE = re.compile(
    r"\b(?:найди|поищи|есть ли|пришло ли|скажи|смотри|посмотри) (?:письмо с |текст |мне )?(?:отказ\w*|подтверждени\w*|напоминани\w*)\b"
)
MAKE = re.compile(
    r"\b(?:напиш\w*|состав\w*|подготов\w*|напомни|напомнить|подтверди\w*|откаж\w*|отказаться|сделай|черновик\w*|текст\w*|письм\w*|сообщени\w*|сформулируй|предложи|придумай|ответ\w*|напоминани\w*|уведомлени\w*|наброс\w*|вариант\w*|заготовк\w*|набер[иу]|набрать|сочини\w*|написать)\b"
)
DAY_TOKEN = re.compile(r"\b(?P<day>" + ("|".join(DAYS[1:])) + r")\b")


class Unclear(ValueError):
    pass


def need(check, message):
    if not check:
        raise Unclear(message)


@dataclass(frozen=True)
class Instruction:
    key: str
    topic: str
    act: str
    options: dict


@dataclass(frozen=True)
class Source:
    row: int
    start: int
    end: int
    clock: int
    day: int
    score: float


def canon_key(raw):
    if type(raw) != str or not 1 <= len(raw) <= 48 or not PROJECT.fullmatch(raw):
        return ""
    return norm(canonical(raw))


LOCAL_ONLY = re.compile(
    r"\b(?:(?:но |и )?(?:(?:ничего |никуда |никому |пока |только )*не (?:отправляй|высылай|посылай|пересылай|отправлять)|без (?:отправки|пересылки)|оставь (?:его |ее |тут |здесь )?(?:только )?в чате|(?:текст )?покажи (?:(?:только )?(?:мне|черновик|текст)|здесь)|не забудь (?:упомянуть|включить|указать|добавить) время))\b"
)


def parse_request(q, head, enc):
    need(
        isinstance(q, str) and 4 <= len(q) <= 320 and not any(c in q for c in "\n\r\t"),
        "Сократи запрос до одной строки.",
    )
    names = list(NAME.finditer(q))
    need(len(names) == 1, "Назови один проект в кавычках «» и одно событие.")
    key = canon_key(names[0][1])
    need(
        key and not re.search(r'[«»“”„"]', NAME.sub("", q)),
        "Проверь, как записано имя проекта.",
    )
    stem = " ".join(LOCAL_ONLY.sub(" ", plain(NAME.sub(" ", q))).split())
    need(
        stem
        and len(stem) < 212
        and not STOP_QUERY.search(stem)
        and not OTHER_CUE.search(stem)
        and MAKE.search(stem),
        "Могу только составить текст подтверждения, напоминания или отказа.",
    )
    need(
        not re.search(
            r"\d|(?<!\w)(?:вчера|утра|вечера|утром|днем|вечером|недел\w*|через|стартовать|час(?:а|ов|у|ы)|минут\w*)\b",
            stem,
        )
        and not DAY_TOKEN.search(stem),
        "Время и день беру только из строки в файле. Проверь запрос.",
    )
    topics = {x.lastgroup for x in OBJECT.finditer(stem)}
    need(
        len(topics) == 1,
        "Укажи одну встречу, звонок, занятие, показ, консультацию или собеседование.",
    )
    which, p = head.intent(enc, stem)
    why = {i for i, pat in enumerate(WHY) if pat.search(stem)}
    need(
        not (2 in why and (3 in why or re.search(r"\bподтвер[жд]\w*\b", stem))),
        "Выбери одно сообщение.",
    )
    need(
        which and p >= 0.80 and which in why and (3 not in why or which == 3),
        "Что написать — подтверждение, напоминание или отказ?",
    )
    try:
        opts = style(stem)
    except Ambiguous as e:
        raise Unclear("Уточни обращение.") from e
    return Instruction(key, topics.pop(), ACT_NAMES[which], opts)


# Explicit supersession must be outside the clock and point at a previous
# entry (not, for instance, "вместо вчерашнего докладчика").
SUPERSEDES = re.compile(
    r"\b(?:вместо (?:старого|ранее указанного|прежнего|предыдущего) (?:времени|часа)|"
    r"(?:стар\w*|предыдущ\w*|прежн\w*) (?:запис\w*|информаци\w*|указани\w*|врем\w*|дат\w*|строк\w*) "
    r"(?:недейств\w*|не действ\w*|исправ\w*|неверн\w*|некорректн\w*|неактуальн\w*|устарел\w*)|"
    r"а не как (?:планировал\w*|договорил\w*|сообщал\w*) (?:ранее|раньше)|"
    r"предыдущ\w* (?:дат\w*|врем\w*|запис\w*|строк\w*) (?:просьба )?(?:не учитывать|не учитываем|зачеркнуть|заменить))\b"
)
LOCATION = re.compile(
    r"\b(?:по итогам|(?:в|на|с|у|из|для|возле|после|перед|около|по) (?:нов|стар)\w* (?:корпус\w*|доме|здании|расписани\w*|график\w*|предложени\w*|отдел\w*|экран\w*|парке|плану|зале|групп\w*|составе|студии|складе|кабинете|площадке|офисе))\b"
)
RISK = re.compile(
    r"\b(?:только до|законч\w*|до|по|дедлайн\w*|конец|конца|окончани\w*|финиш|заверш\w*|сбор|перерыв\w*|отъезд\w*|ссылк\w*|подключени\w*|заезд\w*|такси\w*|выход\w*|открыти\w*|кофе|ужин\w*|обед\w*|пропуск\w*|перекус\w*|подготов\w*|вход\w*|регистр\w*|раздач\w*|тест\w*|кроме|позже|после|перед|не|вместо|уже было|нет)\b"
)
DIRECT = re.compile(r"(?:\b(?:в|на|с|начало|старт)|—)\s*$")


def decision_floor(body, topic, t, options):
    """Only relax confidence for a single clear event directly before the time."""
    if len(options) == 1:
        prefix = body[: t.start()]
        mentions = list(OBJECT.finditer(prefix))
        if (
            len(mentions) == 1
            and mentions[0].lastgroup == topic
            and DIRECT.search(prefix)
            and not RISK.search(prefix[mentions[0].end() :])
            and not BOUNDARY.search(prefix[mentions[0].end() :].rstrip(" —"))
            and 0 < t.start() - mentions[0].end() <= 64
        ):
            return 0.70
    return 0.86


def extract(lines, ins, head, *, simple=False):
    need(
        type(lines) == list
        and 1 <= len(lines) <= 5
        and all(
            isinstance(v, str)
            and 1 <= len(v) <= 600
            and len(norm(v)) == len(v)
            and not any(unicodedata.category(c)[0] == "C" for c in v)
            for v in lines
        ),
        "Нужны полные, короткие строки расписания.",
    )
    relevant = []
    for i, raw in enumerate(lines):
        groups = list(HEADER.finditer(raw))
        if not groups or raw[: groups[0].start()].strip():
            raise Unclear(
                "Используй заголовок «Проект» с именем в кавычках в начале строки."
            )
        if not any(canon_key(m["name"]) == ins.key for m in groups):
            continue
        region = project(f"Проект «{ins.key}»", norm(raw))
        need(region and region.explicit, "Не могу отделить проект от соседних записей.")
        body = norm(region.slice(raw))
        if any(t.lastgroup == ins.topic for t in OBJECT.finditer(body)):
            relevant.append((i, region, body))
    # A later position alone cannot invalidate another appointment.
    if (
        not simple
        and len(relevant) > 1
        and (
            (
                CURRENT.search(relevant[-1][2])
                and all(
                    STALE.search(other) and not CURRENT.search(other)
                    for _, _, other in relevant[:-1]
                )
            )
            or (
                len(relevant) == 2
                and SUPERSEDES.search(relevant[-1][2])
                and not SUPERSEDES.search(relevant[0][2])
                and len(CLOCK.findall(relevant[0][2])) == 1
            )
        )
    ):
        relevant = relevant[-1:]
    need(
        len(relevant) == 1,
        "Нужна одна однозначная строка проекта с этим событием. Проверь совпадения.",
    )
    i, region, body = relevant[0]

    # Nuisance words are masked in place. All coordinates stay in the original line.
    def mask(hit):
        return " " * len(hit[0])

    body = LOCATION.sub(mask, SUPERSEDES.sub(mask, body))
    mentions = [m for m in OBJECT.finditer(body) if m.lastgroup == ins.topic]
    options = list(profiles(body, ins.topic, rich=head.rich))
    need(0 < len(options) <= 6, "Не нашла точное время в формате ЧЧ:ММ.")
    if simple:
        t = options[0][0]
        quality = 0.0
    else:
        need(
            not STALE.search(body)
            and not INVALID.search(body)
            and not any(c in body for c in "?!")
            and not re.search(r"\b(?:utc|мск|gmt)\b", body),
            "В записи возможна отмена, вопрос или оговорка. Сверь её вручную.",
        )
        need(
            len(mentions) == 1,
            "Событие встречается несколько раз. Уточни нужную запись.",
        )
        quality_scores = head.probabilities(np.array([v for _, v in options], "f"))[
            :, 1
        ]
        order = np.argsort(-quality_scores)
        first = int(order[0])
        t = options[first][0]
        quality = float(quality_scores[first])
        runner_up = float(quality_scores[order[1]]) if len(order) > 1 else 0.0
        need(
            quality >= decision_floor(body, ins.topic, t, options) and runner_up < 0.42,
            "Не могу уверенно отделить текущее время от других отметок.",
        )
        prev = (
            body[options[first - 1][0].end() : t.start()]
            if first
            else body[: t.start()]
        )
        tail = body[t.end() :]
        need(
            not re.search(
                r"\b(?:до|вместо|по|не в|не на|было|раньше|раньше в|стартовало в|сначала в|ранее в)\s*$",
                prev,
            ),
            "Это может быть прежнее время или конец встречи.",
        )
        if len(options) == 1:
            need(
                not PAST.search(body)
                and not re.search(r"\b(?:перенесли|перенесен\w*|перенос\w*) с ", prev)
                and not MOVEMENT.search(tail),
                "Вижу возможную смену времени без уточнения.",
            )
    # A day can refer to the update itself rather than to the event.
    day_mark = {
        m["day"]
        for m in DAY_TOKEN.finditer(body)
        if not BOUNDARY.search(body, min(t.end(), m.end()), max(t.start(), m.start()))
        and not re.match(
            r"\s+(?:договорились|решили|сказали|сообщили|звонили|писали|обсудили|уточнили|согласовали|объявили|попросили|указали)\b",
            body[m.end() :],
        )
    }
    need(len(day_mark) < 2, "В записи несколько дней. Уточни актуальный.")
    if (
        day_mark
        and len(options) > 1
        and any(x.lastgroup != ins.topic for x in OBJECT.finditer(body))
    ):
        raise Unclear("Проверь, к какому событию относится день.")
    h, m = map(int, t[0].split(":"))
    need(0 <= h < 24 and 0 <= m < 60, "Неподдерживаемая запись времени.")
    return Source(
        i,
        region.start + t.start(),
        region.start + t.end(),
        60 * h + m,
        DAYS.index(day_mark.pop()) if day_mark else 0,
        quality,
    )


class Planner:
    def __init__(self, base, encoder, composer):
        self.enc = encoder
        self.writer = composer.writer
        self.purpose = Head(base / "agenda_purpose.npz", "purpose")
        self.clock = Head(base / "agenda_clock.npz", "clock")

    def plan(self, q, lines):
        ins = parse_request(q, self.purpose, self.enc)
        src = extract(lines, ins, self.clock)
        msg = Message(
            ACTS.index(ins.act),
            SUBJECTS.index(ins.topic),
            day=src.day,
            clock=src.clock,
            **ins.options,
        )
        return msg, src

    def render(self, msg):
        need(msg.valid(), "Несовместимые поля сообщения.")
        words, p = self.writer.decode(msg)
        s = surface(msg, words)
        need(
            s and p >= 0.90 and np.isfinite(p) and s.count(msg.slots()["$time"]) == 1,
            "Проверь время и стиль сообщения.",
        )
        return s


def bitset(msg):
    return sum((1 << j) for j, k in enumerate(STYLE) if getattr(msg, k))


# File drafts can be restyled, but not re-dated by mutating the previous turn.
# The Rust side stores this integer, not a second copy of the plan or the file.
def restyle(msg, current, change):
    need(
        type(current) is int and 0 <= current < 1 << len(STYLE),
        "Открой черновик заново.",
    )
    fixed = replace(msg, **{k: bool(current & (1 << j)) for j, k in enumerate(STYLE)})
    if type(change) is int:
        need(0 <= change < 1 << len(STYLE), "Неверный вариант оформления.")
        return replace(
            fixed, **{k: bool(change & (1 << j)) for j, k in enumerate(STYLE)}
        )
    text = plain(change)
    hint = "Могу поменять только стиль. Для смены времени обнови исходную запись."
    need(
        text
        and len(text) <= 90
        and not (
            STOP_QUERY.search(text)
            or OBJECT.search(text)
            or DAY_TOKEN.search(text)
            or re.search(
                r"\d|\b(?:врем\w*|число|дат\w*|замен\w*|напом\w*|перен\w*|раньше|позже|час\w*|вместо|вечер\w*|утр\w*|на днях|минут\w*|отказ\w*|проект\w*|отмена|план\w*|где|когда|сколько|почем\w*|через|покажи|день|письмо|файл\w*|слово|подтверд\w*)\b",
                text,
            )
        ),
        hint,
    )
    try:
        patch = style(text, edit=True)
    except Ambiguous as exc:
        raise Unclear(hint) from exc
    need(patch and all(k in STYLE and type(v) is bool for k, v in patch.items()), hint)
    return replace(fixed, **patch)


def respond(model, obj):
    try:
        need(model is not None, "Для письма нужны локальные модули речи и расписания.")
        msg, src = model.plan(obj.get("query"), obj.get("lines"))
        if obj.get("change") is not None or obj.get("style") is not None:
            msg = restyle(msg, obj.get("style"), obj.get("change"))
        return {
            "text": model.render(msg),
            "style": bitset(msg),
            "row": src.row,
            "start": src.start,
            "end": src.end,
            "clock": src.clock,
            "day": src.day,
            "act": ACTS[msg.act],
            "topic": SUBJECTS[msg.topic],
        }
    except Unclear as exc:
        return {"error": True, "text": str(exc)}


def handle(app, obj, cancel):
    if cancel():
        return
    if (
        getattr(app, "agenda", None) is None
        and getattr(app, "composer", None) is not None
    ):
        try:
            app.agenda = Planner(app.models, app.actions.router.semantic, app.composer)
        except (ValueError, KeyError, OSError):
            app.agenda = None
    out = respond(getattr(app, "agenda", None), obj)
    if not cancel():
        app.send("agenda", id=obj["id"], **out)
