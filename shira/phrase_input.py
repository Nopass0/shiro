"""Token routing and typed, time-limited correction of Russian message plans."""

from __future__ import annotations
from dataclasses import dataclass, replace
from pathlib import Path
import re
import unicodedata
import numpy as np
from .grounding_time import normalize
from .phrase_clock import spoken, absolute
from .phrase_gate import Gate, MAY_WRITE, FOR_WRITING
from .phrasing import ACTS, SUBJECTS, Message, Writer, WEIGHTS, checked, surface

# Deliberately separate this from the computer-use action space.
EXTERNAL = re.compile(
    r"\b(?:отправь|перешли|пошли|опубликуй|пришли|отошли|разошли|сохрани|создай|удал\w+|покажи|"
    r"перенеси|переносить|напомни|скажи|перезвони|открой|поставь|проверь|напечатай|введи|нажми|"
    r"скопируй|вставь|закрой|блокнот\w*|календар\w*|аккаунт\w*|парол\w*|пин|секрет\w*|логин\w*|"
    r"банк\w*|доступ\w*|смс|почт\w*|адрес\w*|карточк\w*|реквизит\w*|номер\w*|деньг\w*)\b"
)
ENVELOPE = re.compile(
    r"^(?:(?:широ|ты|а|пожалуйста|ну|можешь|можно|помоги|помогите|подскажи|мне|давай|бы|попробуй|можно ли) ){0,6}"
    r"(?:(?:напиши|придумай|придумать|составь|набросай|подготовь|сформулируй|сочини|сочинить|накидай|накинь|предложи|напишем|составить|написать|"
    r"сформулировать|помоги с|нужен|нужно|нужна|хочу|дай|покажи|набросок|сделай) "
    r"(?:(?:мне|бы|как|одно|для меня|для чата|здесь|прямо|в чате|тут|сейчас|за меня|сюда|небольшую|набросок|заготовку|коротк\w*|лаконичн\w*|вежлив\w*|небольш\w*|прост\w*|кратк\w*|"
    r"неформальн\w*|официальн\w*|дружеск\w*|делов\w*|текст|пример|вариант|черновик|"
    r"примерный|коллеге|начальнику|другу|заказчику|клиенту) ){0,5}"
    r"(?:ответ\w*|объявлени\w*|черновик|фраз\w*|сообщени\w*|письм\w*|пару слов|пару строк|переписк\w*|уведомлени\w*|просьб\w*|приглашени\w*|"
    r"напоминани\w*|отказ\w*|текст|как (?:написать|ответить|известить|сообщить|попросить|поблагодарить)|вежливо отказать|об опоздании|что я|что встреча|что отчет)"
    r"|как (?:(?:мне|бы|лучше|мягко|помягче|деликатно|вежливо|кратко|красиво|неформально|коротко|ему|ей|в письме|правильно) ){0,5}"
    r"(?:написать|ответить|сказать|сформулировать|попросить|предложить|сообщить|отказаться|предупредить|объяснить)"
    r"|с текстом (?:ответа|сообщения|письма|напоминания)|ответить|ответим|черновик (?:сообщения|ответа|письма)|текст (?:письма|ответа|сообщения))\b"
)
CHANNEL = re.compile(
    r"^(?:(?:широ|ты|а|пожалуйста|ну|можешь|можно|помоги|мне|давай) ){0,5}"
    r"(?:написать|напиши|составь|придумай|предложи|накидай|сформулируй|набросай|подготовить) (?:как )?"
    r"(?:в (?:рабочий )?чат[е]?|в переписке|для (?:чата|переписки)) "
    r"(?:подтверждени\w*|приглашени\w*|предложить|отказаться|поблагодарить|договориться|сообщени\w*|"
    r"сообщить|попросить|напомнить|сказать|ответить|вежливо ответить|подтвердить|что я|что встреча)\b"
)
EVIDENCE = re.compile(
    r"\b(?:встреч\w*|встрет\w*|созв\w*|позвон\w*|звон\w*|набер\w*|перезвон\w*|"
    r"заняти\w*|урок\w*|собеседовани\w*|показ\w*|консультаци\w*|отчет\w*|файл\w*|документ\w*|смет\w*|"
    r"презентаци\w*|договор\w*|счет\w*|фото\w*|сним\w*|опозд\w*|опазд\w*|задерж\w*|запаздыв\w*|"
    r"позже|спустя|связи|сеть|сети|соглас\w*|не против|не возражаю|договорились|устраива\w*|"
    r"недоступ\w*|смогу ответить|отсутств\w*|позднее|занят|занята|автоответ)\b"
)
TOPICS = {
    "meeting": r"встреч(?:а|и|е|у|ей|ою)?|встрети(?:мся|ться|тся|мся)",
    "call": r"созвон(?:а|у|е|ом|имся|иться|ится)?|звон(?:ок|ка|ку|ке|ком)",
    "lesson": r"заняти(?:е|и|я|ю|ем)|урок(?:а|у|е|ом)?",
    "interview": r"собеседовани(?:е|и|я|ю|ем)",
    "demo": r"показ(?:а|у|е|ом)?",
    "session": r"консультаци(?:я|ю|и|ей)",
    "report": r"отчет(?:а|у|е|ом)?",
    "file": r"файл(?:а|у|е|ом)?",
    "document": r"документ(?:а|у|е|ом)?",
    "budget": r"смет(?:а|у|ы|е|ой)",
    "slides": r"презентаци(?:я|ю|и|ей)",
    "contract": r"договор(?:а|у|е|ом)?",
    "invoice": r"счет(?:а|у|е|ом)?",
    "photo": r"фото|фотографи(?:я|ю|и|ей)",
}
TOPIC = re.compile(
    r"\b(?:" + "|".join(f"(?P<{k}>{v})" for k, v in TOPICS.items()) + r")\b"
)
DAY_PAT = (
    r"сегодня(?:шн\w*)?",
    r"завтра(?:шн\w*)?",
    r"послезавтра(?:шн\w*)?",
    r"понедельник(?:е|а|у)?",
    r"вторник(?:е|а|у)?",
    r"сред(?:а|у|е|ы)",
    r"четверг(?:а|у|е)?",
    r"пятниц(?:у|е|ы|а)",
    r"суббот(?:у|е|ы|а)",
    r"воскресень(?:е|я|ю)",
)
DAY = re.compile(
    r"\b(?:" + "|".join(f"(?P<d{i}>{p})" for i, p in enumerate(DAY_PAT, 1)) + r")\b"
)
DURATION = re.compile(
    r"\b(?:(?P<count>\d{1,3}) (?P<unit>мин(?:ут[ауы]?)?|ч(?:ас(?:а|ов)?)?)|минут(?:ы)? (?:через |на )?(?P<reverse>\d{1,3}))\b"
)
HOUR = re.compile(
    r"\b(\d{1,2})(?:[:.](\d\d))?(?: час(?:а|ов)?)?(?: (утра|дня|вечера|ночи))?\b"
)
NUMBER = re.compile(r"\b\d+\b")
LATE = ACTS.index("late")
CALLBACK = ACTS.index("callback")
AWAY = ACTS.index("away")
ROUTER = "phrase_context.npz"
MAX_TOKENS = 48
HIDDEN = 48


def plain(q):
    if (
        not isinstance(q, str)
        or not 1 < len(q) <= 236
        or not re.fullmatch(r"[а-яёА-ЯЁ0-9 \t\u0301.,!?:«»„“”\"—–-]+", q)
    ):
        return ""
    s = (
        unicodedata.normalize("NFKC", q)
        .casefold()
        .replace("ё", "е")
        .replace("\u0301", "")
    )
    s = re.sub(r"(?<!\d)[:.]|[!?,—–]|[.](?!\d)", " ", s)
    if any(c in s for c in '«»„“”"'):
        # Quoted text should stay literal unless it's a greeting, a noun or
        # a fixed acknowledgment being discussed rather than dictation.
        def quoted(m):
            v = " ".join(m[1].split())
            return (
                " " + v + " "
                if (
                    TOPIC.fullmatch(v)
                    or v
                    in {
                        "здравствуйте",
                        "привет",
                        "ты",
                        "вы",
                        "спасибо",
                        "хорошо",
                        "договорились",
                        "хорошо договорились",
                    }
                )
                else m[0]
            )

        s = re.sub(r'[«„“"]([^«»„“”"]{1,36})[»”"]', quoted, s)
        if any(c in s for c in '«»„“”"'):
            return ""
    return " ".join(s.split())


def in_domain(q):
    if not TOPIC.search(q) and not re.search(
        r"\b(?:опозд\w*|задерж\w*|опазд\w*|запазд\w*|связи|недоступ\w*|доступен|свяж\w*|ответить позже|договорились|соглас\w*|устраива\w*|не возражаю|не против|позже|перезвон\w*|наберу|позвон\w*|автоответ|не смогу ответить)\b",
        q,
    ):
        return False
    return bool(
        q
        and not EXTERNAL.search(q)
        and EVIDENCE.search(q)
        and not re.search(
            r"\b(?:где|файлов\w*|программ\w*|сочинени\w*|происход\w*|объясн\w*|глав\w*|инструкц\w*|написан\w*|андроид\w*|мобильн\w*|компьютер\w*|вайбер\w*|польз\w*|истори\w*|социальн\w*|профил\w*|описани\w*|изображени\w*|приложен\w*|о том как|сайта|рассказывая|английск\w*|на обед|поездк\w*|длин\w*|переведи)\b",
            q,
        )
        and not re.search(
            r"\b(?:как (?:мне )?ответить на звонок|написать текст о том)\b", q
        )
    )


def can_start(q):
    return bool(ENVELOPE.match(q) and in_domain(q))


def route_input(q):
    q = DAY.sub("завтра", q)
    q = re.sub(r"\b\d+(?::\d+)?\b", "пять", q)
    return q


class Classifier:
    def __init__(self, weights, encoder):
        self.encoder = encoder
        if tuple(weights["acts"].tolist()) != ACTS:
            raise ValueError("invalid phrasing schema")
        for key, shape in dict(
            emb=(312, HIDDEN),
            emb_b=(HIDDEN,),
            ctx=(HIDDEN * 3, HIDDEN),
            bias=(HIDDEN,),
            out=(HIDDEN * 2, len(ACTS)),
            out_b=(len(ACTS),),
        ).items():
            setattr(self, key, checked(weights, key, shape))

    def predict(self, q):
        h = self.encoder
        ids = h.tokenize([route_input(q)])[0]
        if len(ids) > MAX_TOKENS:
            return 0, 0.0
        x = h.table[ids].astype(np.float32) * h.scale[ids]
        a = x @ self.emb + self.emb_b
        u = np.pad(a, ((1, 1), (0, 0)))
        c = np.concatenate((u[:-2], a, u[2:]), axis=1)
        z = np.maximum(c @ self.ctx + self.bias, 0)
        e = np.concatenate([z.mean(axis=0), z.max(axis=0)])
        y = e @ self.out + self.out_b
        n = int(y.argmax())
        return n, float(1 / np.exp(y - y[n]).sum())


class Ambiguous(ValueError):
    """A correction didn't identify one slot, or a critical qualifier was lost."""


def pick(candidates, text, old, *, edit, kind):
    if len(candidates) == 0:
        return None
    if len(candidates) == 1:
        start, end, v = candidates[0]
        if re.search(r"\b(?:не|кроме|вместо|без)\s+(?:(?:в|во|на)\s+)?$", text[:start]):
            raise Ambiguous(kind)
        return v
    if len(candidates) != 2 or not edit:
        raise Ambiguous(kind)
    (s1, e1, before), (s2, e2, after) = candidates
    if after == old and before != after:
        # "Tomorrow, not today" and "Use X, I don't need Y".
        gap = text[e1:s2].strip()
        if re.fullmatch(r"(?:а )?не(?: в| во| на| к)?", gap) or re.match(
            r"\s+не (?:нуж\w*|надо|подходит)\b", text[e2:]
        ):
            return before
    if before != old or before == after:
        raise Ambiguous(kind)
    left, gap = text[:s1], text[e1:s2]
    transition = re.search(
        r"\b(?:не|вместо)\s+(?:(?:в|во|на)\s+)?$", left
    ) and re.fullmatch(
        r"\s*(?:а |пусть будет |лучше |попроси |напиши |поставь |за )?(?:в |во |на )?\s*",
        gap,
    )
    replace_from = re.search(
        r"\b(?:поменяй|замени|исправь|сдвинь|перенеси|перенесем|переделай)\b", left
    ) and re.fullmatch(r"\s*на\s*", gap)
    if re.search(
        r"\b(?:обобщим|вместо|теперь|напиши|переделай|выбери|лучше|замени|попроси|укажи|не могу давай|не подходит давай|не выходит давай|не получится лучше)\b",
        gap,
    ) and not re.search(r"\b(?:или|и|либо)\b", gap):
        return after
    if not (transition or replace_from):
        raise Ambiguous(kind)
    return after


def time_body(text):
    # Length and style expressions include numerals but are never clocks.
    return re.sub(
        r"\b(?:в (?:одн[уо]|две|два|1|2) (?:строк[уи]|строчк[уи]|слов[ао]|предложени[ея]|фраз[уы])|в (?:двух|трех) (?:словах|строках|предложениях)|до одной (?:фразы|строки)|одн(?:ой|им) (?:(?:коротк|лаконичн|кратк)(?:ой|им) )?(?:строкой|фразой|предложением)|(?:в )?пару (?:слов|строк|фраз)|одним словом)\b",
        "коротко",
        text,
    )


def times(text, prior, act):
    text = time_body(text)
    try:
        value = spoken(text, act == LATE)
    except ValueError as e:
        raise Ambiguous("time") from e
    edit = prior is not None
    if re.search(
        r"\b(?:завтрак\w*|обед\w*|ужин\w*|или|либо|между|по очереди|разных|через день|следующ\w*|следом|пару (?!слов)|недел\w*|вчера\w*|месяц\w*|числ\w*|ближайш\w*|примерно|около|раньше|позже на|минус|плюс|полвторого|половин\w*|утром|вечером|ночью|днем|недостает)\b",
        value,
    ):
        raise Ambiguous("options")
    if re.search(
        r"\d+[-–.]\d+|(?:^| )-\d+|\d+:\d+(?::\d+)|\d+(?:\.\d+)+|\d+[а-я]|[а-я]\d", value
    ):
        raise Ambiguous("numeric")
    # Merge spoken hours and minutes signalled by local time prepositions.
    value = re.sub(
        r"\b(в|к|с|на|там|лучше|ровно|теперь|будет|время|начало) (\d\d?) (\d\d)\b",
        r"\1 \2:\3",
        value,
    )
    # In an edit, “мы с ним на …” usually describes the form of
    # address. A decoded numeral in this position may be a misheard pronoun.
    if edit and re.search(
        r"\b(?:мы (?:с \w+ )?|общаемся |обращени\w* )на \d+\b", value
    ):
        raise Ambiguous("tone")
    value = re.sub(r"\bполдень\b", "12:00", value)
    value = re.sub(r"\bполночь\b", "00:00", value)
    vals = {}
    old = prior if edit else Message(act, 0)
    day = [(*m.span(), int(m.lastgroup[1:])) for m in DAY.finditer(value)]
    if day:
        vals["day"] = pick(day, value, old.day, edit=edit, kind="day")
    if re.search(
        r"\b(?:без (?:даты|дня)|убери (?:день|дату)|не упоминай (?:день|дату)|(?:дату|день) (?:убери|не надо|не указывай))\b",
        value,
    ):
        if day or not edit:
            raise Ambiguous("day")
        vals["day"] = 0
    delays = []
    hours = []
    occupied = set()
    for m in DURATION.finditer(value):
        n = int(m["count"] or m["reverse"])
        unit = m["unit"] or "мин"
        hourspec = unit.startswith("ч")
        if hourspec and act != LATE and not re.search(r"\bчерез $", value[: m.start()]):
            continue
        if act not in (LATE, AWAY, CALLBACK):
            raise Ambiguous("unit")
        n *= 60 if hourspec else 1
        if not 0 < n <= 180:
            raise Ambiguous("minutes")
        delays.append((*m.span(), n))
        occupied.update(range(m.start(), m.end()))
    for h in HOUR.finditer(value):
        if h.start() in occupied:
            continue
        hh, mm, period = int(h[1]), int(h[2] or 0), h[3]
        if (
            not h[2]
            and not period
            and (
                act == LATE
                or edit
                and old.delay
                and re.search(r"\b(?:через|на|а) $", value[: h.start()])
            )
        ):
            if not 0 < hh <= 180:
                raise Ambiguous("minutes")
            if act == LATE and not edit and not delays:
                raise Ambiguous("unit")
            delays.append((*h.span(), hh))
        else:
            if (
                not h[2]
                and not period
                and not re.search(
                    r"\b(?:в|во|к|на|а|теперь|лучше|время|с|вместо|не|будет|там|начало|ровно) $",
                    value[: h.start()],
                )
            ):
                raise Ambiguous("number")
            if period:
                try:
                    hh = absolute(hh, period)
                except ValueError as e:
                    raise Ambiguous("time of day") from e
            if hh >= 24 or mm >= 60:
                raise Ambiguous("time")
            hours.append((*h.span(), hh * 60 + mm))
        occupied.update(range(h.start(), h.end()))
    if any(ch.isdigit() and i not in occupied for i, ch in enumerate(value)):
        raise Ambiguous("extra digits")
    if delays:
        vals["delay"] = pick(sorted(delays), value, old.delay, edit=edit, kind="delay")
    if hours:
        vals["clock"] = pick(hours, value, old.clock, edit=edit, kind="clock")
    if re.search(
        r"\b(?:без времени|убери (?:время|часы)|не упоминай время|время (?:убери|не надо|не указывай))\b",
        value,
    ):
        if hours or not edit:
            raise Ambiguous("clock")
        vals["clock"] = -1
    if re.search(r"\b(?:без минут|убери (?:минуты|задержку)|минуты убери)\b", value):
        if delays or not edit:
            raise Ambiguous("minutes")
        vals["delay"] = 0
    if delays and (day or hours):
        raise Ambiguous("incompatible time")
    if edit and act in (AWAY, CALLBACK):
        if delays:
            vals.update(day=0, clock=-1)
        elif day or hours:
            vals["delay"] = 0
    return vals


def style(q, *, edit=False):
    marks = {}

    def setif(name, no, yes):
        absent = re.search(r"\b(?:" + no + r")\b", q)
        present = re.search(r"\b(?:" + yes + r")\b", q)
        if absent:
            marks[name] = False
        elif present:
            marks[name] = True

    setif(
        "formal",
        r"на ты|без выканья|без официоза|не надо выкать|неформальн\w*|по[- ]дружески|попроще|дружеск\w*|приятелю|другу|для друга|привет",
        r"на вы|официальн\w*|делов\w*|формально|повежливее|начальник\w*|руководител\w*|клиенту",
    )
    setif(
        "brief",
        r"не сокращай|подробнее|развернут\w*|подлиннее|полный (?:текст|ответ|вариант)",
        r"сократи\w*|коротк\w*|короче|покороче|лаконич\w*|кратк\w*|пократче|в одну строк\w*|в одну строчку|в пару слов|ужми|ужать|сократим|в двух словах|сжато|вкратце|сокращенно|одной фразой|одной строкой|одним предложением|пару слов",
    )
    setif(
        "hello",
        r"без (?:приветстви\w*|здравствуйте|привета)|не здоровайся|убери (?:приветствие|привет|здравствуйте)|приветствие (?:не надо|убери|не вставляй|лишнее|не нужно)|не нужно здороваться|не надо здороваться",
        r"(?:с )?приветствием|добав\w* (?:в начале |в начало )?приветстви\w*|поздоровайся|поздороваться|здороваться|в начало (?:здравствуйте|привет)|начни с(?:о)? (?:привета|здравствуйте|привет)|верни приветствие",
    )
    setif(
        "sorry",
        r"(?:убери|без|вычеркни|не надо|вместо) (?:все-таки |все таки |эти )?(?:извин\w*|просьб\w* о прощении)|не извиняйся|извин\w* (?:убери|не надо)",
        r"извин\w*|попроси прощения|прости|с извинениями",
    )
    setif(
        "thanks",
        r"(?:убери|без|не нужно) (?:спасибо|благодарност\w*)|не благодар\w*|(?:спасибо|благодарность) (?:не надо|убери)",
        r"поблагодар\w*|(?:добав\w*|еще|плюс|и|скажи|заранее|допиши|напиши|вставь|со|скажем|словом|конце) спасибо|(?:с|закончи|заверши) благодарностью|добав\w* благодарность|спасибо за понимание",
    )
    setif(
        "check",
        r"убери вопрос\w*|без вопрос\w*|не спрашивай|вопрос (?:убери|не надо)",
        r"(?:уточни|спроси|проверь).{0,15}(?:удобно|подойдет|подходит|ответить)|добав\w* вопрос|попроси (?:ответить|дать знать)",
    )
    if marks.get("brief") and "hello" not in marks:
        marks["hello"] = False
    if re.search(r"\bна ты\b.*\bна вы\b|\bна вы\b.*\bна ты\b", q) and not re.search(
        r"\b(?:не |вместо )на (?:вы|ты) а на (?:ты|вы)\b", q
    ):
        raise Ambiguous("tone")
    if "не на ты а на вы" in q or "вместо на ты а на вы" in q:
        marks["formal"] = True
    if re.search(r"\b(?:на ты|тыкай|не надо выкать)\b", q) and "на вы" not in q:
        marks["formal"] = False
    if re.search(r"\b(?:на вы|выка[ейт]\w*)\b", q) and "на ты" not in q:
        marks["formal"] = True
    if not edit and "формально" in q and "неформально" in q:
        marks["formal"] = False
    return marks


def topics(q, prior):
    candidates = [(*v.span(), SUBJECTS.index(v.lastgroup)) for v in TOPIC.finditer(q)]
    return pick(
        candidates, q, prior.topic if prior else 0, edit=bool(prior), kind="noun"
    )


class Context:
    def __init__(self, w, encoder):
        self.encoder = encoder
        if tuple(w["acts"].tolist()) != ACTS:
            raise ValueError("bad sentence labels")
        for key, shape in dict(
            center=(312,),
            inp=(312, 96),
            add=(96,),
            out=(96, len(ACTS)),
            bias=(len(ACTS),),
        ).items():
            setattr(self, key, checked(w, key, shape))

    def predict(self, q):
        x = self.encoder.encode([route_input(q)])[0] - self.center
        e = np.maximum((x / max(np.linalg.norm(x), 1e-7)) @ self.inp + self.add, 0)
        y = e @ self.out + self.bias
        k = int(y.argmax())
        return k, float(1 / np.exp(y - y[k]).sum())


# Require positive evidence for the action to keep unsupported free-form text
# in chat. A negative qualifier must be accounted for before generation.
CUES = (
    r"(?!)",
    r"задерж\w*|оп[ао]зд\w*|опозда\w*|запазд\w*|опазд\w*|буду позже|приеду позже",
    r"предл\w*|приглас\w*|приглаш\w*|позвать|устро\w*|назнач\w*|давай\w*|встретимся|созвонимся",
    r"перенест\w*|перенесем|сдвинуть|перенос(?:е|а)?|отложить",
    r"переносит\w*|переносим|перенес(?:ли|ен\w*)|передвину\w*|откладыва\w*|сдвига\w*|теперь",
    r"подтверж\w*|подтвер\w*|приду|буду на|подходит|в силе|соглас\w*",
    r"не (?:смогу|приду|получ\w*|будет|могу|подход\w*)|отказ\w*|откаж\w*|нет возможности|пропуст\w*",
    r"отмен\w*|не состоится",
    r"чтобы? (?:\w+ ){0,3}прислали|пришл\w*|предостав\w*|присла\w*|отправить|скин\w*|получить|запрос\w*|выслать|попроси\w*|нужен|жду",
    r"готов\w*|подготови\w*|сделали|закончи\w*|заверш\w*",
    r"получ(?:ил\w*|ен\w*)|дош\w*|приш\w*|прислали",
    r"напом\w*|забы\w*|забуд\w*|помнить",
    r"доступ\w*|недоступ\w*|связи|отсутств\w*|не смогу ответить|в сеть|свяжусь",
    r"перезвон\w*|наберу|позвон\w*|обратный звонок",
    r"спасибо за|благодар\w*|поблагодар\w*|признательн\w*",
    r"договорились|так и сделаем|соглас\w*|не против|устраивает|не возражаю",
)
CUES = tuple(re.compile(r"\b(?:" + s + r")\b") for s in CUES)
DENY = re.compile(
    r"\b(?:не (?:буд\w* (?:перенос\w*|отмен\w*|отвеч\w*|опаз\w*|опозд\w*)|перен\w*|отмен\w*|"
    r"опоз\w*|опазд\w*|задерж\w*|готов\w*|получ(?:ил\w*|ен\w*)|подтвер\w*|надо|заказыва\w*|прис\w*|перезвон\w*|"
    r"смогу перезвон\w*|могу перезвон\w*|надо переносить|предлаг\w*|соглас\w*|откаж\w*|отказ\w*|хочу)|"
    r"может быть|пока не|возможно|неизвестно|либо|или|вероятно|то ли|обратно|если вдруг|запомн\w*|"
    r"вопрос (?:почему|зачем|когда)|почему|зачем|когда|где|на английском|переведи|дословно|на тему|"
    r"не факт|вряд ли|под вопросом|на всякий случай|про запас|от его имени)\b"
)
EDIT_HEAD = re.compile(
    r"^(?:не |нет |на |в |во |а |и |вместо |по времени |укажи |добав\w* |лучше |давай |"
    r"вернее |точнее |измени |исправ\w* |поправ\w* |поменяй |смести |переделай |пусть |замени |теперь |"
    r"все[- ]таки |хотя |ладно |только |(?:сегодня|завтра|послезавтра|(?:[0-9]{1,2}[:.]?[0-9]{0,2}))(?: |$))"
)
EDIT_IGNORE = re.compile(
    r"\b(?:что|почему|где|когда|пока|расскажи|объясни|помоги|подскажи|сделай мне|как|"
    r"сам|сама|знаешь|хочешь|задач\w+|сравн\w*|найди|произнес\w*|посоветуй|научи|запомн\w*|слыш\w*|"
    r"написать|научи\w*|сгенерируй|изобрази|аккаунт|скажи|реши|поговорим|вычисли|прочитай|запусти|"
    r"отправить|напишу|уведом\w*|сортир\w*|ответил\w*|чита\w*|запланируй|сколько|буду|кто|список)\b"
)


@dataclass(frozen=True)
class Draft:
    plan: Message | None
    text: str
    changed: bool = False
    problem: bool = False


def clarify(kind, prior):
    errors = {
        "day": "Какой день оставить в тексте?",
        "clock": "Какое одно время указать в сообщении?",
        "time": "Укажи время от 00:00 до 23:59.",
        "duration": "На сколько минут ты задержишься?",
        "minutes": "Назови длительность в минутах от 1 до 180.",
        "noun": "О каком одном событии или документе написать?",
        "options": "Уточни один вариант, чтобы я не перепутала детали.",
        "tone": "Обратиться на «ты» или на «вы»?",
        "negative": "Не хочу поменять смысл фразы. Сформулируй, пожалуйста, что именно написать.",
    }
    return Draft(
        prior,
        errors.get(
            kind, "Уточни, пожалуйста, что именно написать и какие детали оставить."
        ),
        problem=True,
    )


def edit(q, prior, *, learned=False):
    # Restrict "say" in a follow-up to one noun or thanks, never an
    # instruction aimed at somebody, an application, or a quoted value.
    if re.fullmatch(
        r"(?:и |просто |заранее |только |ну ){0,3}скажи (?:спасибо|[а-я]+)(?: без уточнения)?",
        q,
    ):
        q = q.replace("скажи", "добавь")
    q = re.sub(r"\bскажи (заранее )?спасибо\b", r"добавь \1спасибо", q)
    q = re.sub(r"^стоп (?=в |на |во |не |нет )", "", q)
    q = re.sub(
        r"\b(?:я )?(?:ошибся|ошиблась|ошибка) на (?:час|два часа) (?=там |начало |будет |нужно |в |на |к )",
        "точнее ",
        q,
    )
    q = re.sub(r"\b(?:напиши|укажи) что (?=на |в |во |к |через )", "исправь ", q)
    q = re.sub(r"\b(?:уложи|умести) (?:все )?в пару слов\b", "сократи", q)
    q = re.sub(r"\bдо одной фразы\b", "", q).strip()
    if re.search(
        r"\b(?:готова?|получен\w*)\b.*\b(?:замени|поменяй|исправь)\b", q
    ) and ACTS[prior.act] in ("ready", "received"):
        prefix, op, tail = re.split(r"\b(замени|поменяй|исправь)\b", q, maxsplit=1)
        claims = [m.lastgroup for m in TOPIC.finditer(prefix)]
        possible = [m.lastgroup for m in TOPIC.finditer(tail)]
        if claims and len(possible) == 2 and claims == possible[-1:]:
            q = op + " " + tail.strip()
    if (
        not q
        or len(q) > 106
        or re.fullmatch(
            r"(?:широ )?(?:привет|здравствуйте|добрый день|прощай|пока|до свидания|извини|простите|прости|спасибо|не надо|стоп|погоди|согласен)",
            q,
        )
        or re.search(
            r"\b(?:погода|солнце|гулять|домой|дождь|снег|на улице|состояние|слушай|переведи|рассказать|песн\w*|праздник\w*|фильм\w*|напоминание|сообщения|план\w*|сложно|тяжело|настроение|нравится|игра\w*|письмо|хочу|пойдем|фотографир\w*|устал\w*|отдыха\w*|напоминани\w*|таймер|напоминай|вспомин\w*|случилось)\b",
            q,
        )
        or EXTERNAL.search(q)
        or EDIT_IGNORE.search(q)
        or re.search(
            r"\b(?:получ\w*|готов\w*|посмотри|создай|таблиц\w*|слово|задержусь|опоздаю|повтори|пожалуй только)\b",
            q,
        )
    ):
        return None
    try:
        patch = style(q, edit=True)
        n = normalize(time_body(q))
        related = bool(
            learned
            or EDIT_HEAD.match(q)
            or (
                len(q.split()) <= 16
                and re.search(
                    r"\b(?:передумал\w*|погоди|попробуем|все|лучше|сейчас будет|кстати|назначено|оно|она|ошиб\w*|перепутал\w*|неточно|уже|начало|попроси|поменяем|давай|поставить|обобщим|точнее|на самом деле|поменять|уточн\w*|поблагодари|назов\w*|ой|позже)\b",
                    q,
                )
            )
            or re.search(
                r"\b(?:время|день|дату|замени|исправь|вместо|поменяй|переделай|поправь|давай на|давай в|давай во|лучше на|лучше в|перепутал\w*|тогда|не могу давай)\b",
                q,
            )
            or re.fullmatch(r"\d{1,2}(?::\d\d)?(?: минут\w*)?", n)
        )
        if prior.act == AWAY and re.search(
            r"\b(?:освобожусь|вернусь|выйду на связь|буду доступ(?:ен|на)) (?:только |лишь )?(?:в |к )?\d\d?:\d\d\b",
            n,
        ):
            related = True
        if patch and (NUMBER.search(n) or DAY.search(n) or TOPIC.search(n)):
            related = True
        if related:
            ident = topics(q, prior)
            if ident is not None and ident != prior.topic:
                patch["topic"] = ident
            if not (
                re.search(
                    r"\b(?:напиши|напомни|составь|покажи|скажи|установи|поставь|сообщи)\b",
                    q,
                )
                and not re.search(r"\b(?:исправь|напиши (?:в|на|во|к))\b", q)
            ):
                patch.update(times(q, prior, prior.act))
        if patch and NUMBER.search(n) and "clock" not in patch and "delay" not in patch:
            raise Ambiguous("number")
        if not patch:
            return None
        plan = replace(prior, **patch)
        if not plan.valid():
            raise Ambiguous("intent")
        return plan
    except Ambiguous as e:
        return clarify(str(e), prior)


class Composer:
    """Safe to call only in plain chat. No side effects, no transcript retained."""

    def __init__(self, writer, classifier, threshold=0.7, gate=None):
        self.gate = gate
        self.writer = writer
        self.classifier = classifier
        self.threshold = threshold

    @classmethod
    def open(cls, models, encoder):
        if encoder is None:
            return None
        try:
            with np.load(Path(models) / WEIGHTS, allow_pickle=False) as d:
                writer = Writer(d)
            with np.load(Path(models) / ROUTER, allow_pickle=False) as d:
                model = Context(d, encoder) if "center" in d else Classifier(d, encoder)
            route = Path(models) / "phrase_gate.npz"
            gate = None
            if route.is_file():
                with np.load(route, allow_pickle=False) as w:
                    gate = Gate(w, encoder)
            return cls(writer, model, gate=gate)
        except (OSError, ValueError, KeyError, IndexError, TypeError, EOFError):
            return None

    def start(self, q):
        if not any(p.search(q) for p in CUES[1:]):
            return None
        if DENY.search(q):
            return clarify("negative", None)
        try:
            subject = topics(q, None) or 0
            act, conf = self.classifier.predict(q)
            reliable = bool(act and CUES[act].search(q))
            # "Чтобы прислали" is an unrealised request. Never render the
            # bare-past interpretation "получено" in this construction.
            purpose = bool(
                re.search(
                    r"\b(?:чтоб|чтобы|пусть|пускай) (?:\w+ ){0,4}(?:прислали|выслали|скинули|отправили)\b",
                    q,
                )
            )
            if purpose and ACTS[act] == "request":
                reliable = True
            if purpose and ACTS[act] == "received":
                return clarify("meaning", None)
            if not reliable or conf < self.threshold:
                # Some inputs are long forms of short requests. If the model
                # already identified a plausible intent, re-encode its core.
                if not act or conf < 0.36 or not reliable:
                    if not any(p.search(q) for p in CUES[1:]):
                        return None
                    return clarify("meaning", None)
                # Preserve the actionable portion, including role nouns and negative forms.
                shorter = re.sub(
                    r"^(?:широ |помоги |пожалуйста |мне |ты |можешь |подскажи |ну |а ){1,4}",
                    "",
                    q,
                )
                shorter = re.sub(
                    r"^(?:с текстом|как написать|сделай заготовку сообщения|как мне написать|дай вариант ответа)\b",
                    "составь сообщение",
                    shorter,
                )
                shorter = re.sub(
                    r"\b(?:на ты|дружески|по-дружески|на вы|с ним|с ней|обращение|пожалуйста|вежливо|для чата)\b",
                    " ",
                    shorter,
                )
                reduced = " ".join(shorter.split())
                vote, prob = self.classifier.predict(reduced)
                single = sum(bool(alt.search(q)) for alt in CUES[1:]) == 1 or (
                    ACTS[act] == "request" and purpose
                )
                if (act != vote or max(prob, conf) < 0.55) and not (
                    conf >= 0.55 and single
                ):
                    return clarify("meaning", None)
            name = ACTS[act]
            if name in ("late", "away", "callback", "acknowledge") and subject:
                if (
                    subject == SUBJECTS.index("call")
                    and act == CALLBACK
                    and "обратный звонок" in q
                ):
                    subject = 0
                else:
                    return clarify("subject", None)
            options = style(q)
            if name == "thank":
                options["thanks"] = False
            facts = times(q, None, act)
            plan = Message(act, subject, **facts, **options)
            if not plan.valid():
                return clarify("noun" if not subject else "meaning", None)
            return plan
        except Ambiguous as e:
            return clarify(str(e), None)

    def compose(self, q, prior=None):
        s = plain(q)
        if not s:
            return None
        start = can_start(s) or bool(CHANNEL.match(s) and in_domain(s))
        if not start and re.match(
            r"^(?:подготовить|сформулировать|формулируй) (?:(?:мне|тут|сюда|короткий|вежливый) ){0,3}(?:ответ|текст|объявление|сообщение|фразу|черновик)\b",
            s,
        ):
            start = in_domain(s)
        revision = False
        if not start and self.gate is not None:
            novel = (
                MAY_WRITE.search(s)
                and FOR_WRITING.search(s)
                and in_domain(s)
                and any(p.search(s) for p in CUES[1:])
            )
            if novel or (
                prior is not None
                and not EXTERNAL.search(s)
                and not EDIT_IGNORE.search(s)
            ):
                tag, confidence = self.gate.predict(s)
                if novel and tag == 1 and confidence >= 0.80:
                    start = True
                elif prior is not None and tag == 2 and confidence >= 0.80:
                    revision = True
        if not start and not prior:
            return None
        if not start and ENVELOPE.match(s) and not revision:
            return None
        state = self.start(s) if start else edit(s, prior, learned=revision)
        if not isinstance(state, Message):
            return state
        words, score = self.writer.decode(state)
        body = surface(state, words)
        if not body or not np.isfinite(score) or score < 0.90:
            return clarify("meaning", None if start else prior)
        return Draft(state, body, changed=not start)
