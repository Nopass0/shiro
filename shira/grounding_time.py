"""Small Russian time arithmetic for conversational text.

All state is reconstructed from visible user messages. No clock, calendar,
filesystem, reminder, application or action executor is consulted.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass


def numeral_table():
    values = {
        1: "один одна одну одного одной",
        2: "два две двух",
        3: "три трех",
        4: "четыре четырех",
        5: "пять пяти",
        6: "шесть шести",
        7: "семь семи",
        8: "восемь восьми",
        9: "девять девяти",
        10: "десять десяти",
        11: "одиннадцать одиннадцати",
        12: "двенадцать двенадцати",
        13: "тринадцать тринадцати",
        14: "четырнадцать четырнадцати",
        15: "пятнадцать пятнадцати",
        16: "шестнадцать шестнадцати",
        17: "семнадцать семнадцати",
        18: "восемнадцать восемнадцати",
        19: "девятнадцать девятнадцати",
        20: "двадцать двадцати",
        30: "тридцать тридцати",
        40: "сорок сорока",
        50: "пятьдесят пятидесяти",
        60: "шестьдесят шестидесяти",
        70: "семьдесят семидесяти",
        80: "восемьдесят восьмидесяти",
        90: "девяносто девяноста",
        100: "сто ста",
    }
    return {s: n for n, forms in values.items() for s in forms.split()}


NUMBERS = numeral_table()
NUM = re.compile(r"\b[а-я]+\b")
HOUR = r"(?:час(?:а|ов)?|ч)"
MINUTE = r"(?:минут(?:а|ы|у)?|мин)"
CLOCK = re.compile(
    r"(?<![\w.:])(?P<h>\d{1,2}):(?P<m>\d\d)(?!\w|[.:]\d)|"
    r"\b(?:в|к|сейчас|от)\s+(?P<wh>\d{1,2})\s+час(?:а|ам|ов)?\b(?:\s+(?P<wm>\d{1,2})\s*"
    + MINUTE
    + r"\b)?"
)
SPAN = re.compile(
    r"(?<!\w)(?P<count>\d{1,3})\s*(?:(?P<hour>"
    + HOUR
    + r")\b(?:\s+(?:и\s+)?(?P<plus>\d{1,2})\s*"
    + MINUTE
    + r"\b)?|"
    + MINUTE
    + r"\b)"
)
BEFORE = (
    r"выйти|выход\w*|выехать|выезжа\w*|начина\w*|начать|начал[оа]|"
    r"выйд(?:у|ешь|ет|ем|ете|ут)|выед(?:у|ешь|ет|ем|ете|ут)|выезд\w*|"
    r"уед(?:у|ешь|ет|ем|ете|ут)|пойд(?:у|ешь|ет|ем|ете|ут)|"
    r"отправитьс\w*|отправлят\w*|уйти|уходить|уехать|уезжать|"
    r"выдвинутьс\w*|выдвигат\w*|проснутьс\w*|встать|просыпаться|"
    r"стартовать|пойти|поехать|поставить|включить|выложить|приступить|запустить|"
    r"время выезда|из (?:дома|офиса|школы|гостиницы|отеля)"
)
AFTER = (
    r"закончи\w*|заканчива\w*|окончани\w*|конец|заверши\w*|истеч\w*|"
    r"приед\w*|прибы\w*|прибуд\w*|добер\w*|доед\w*|дойду\w*|"
    r"приду\w*|верну\w*|освобож\w*|готов\w*|достать|доставать|вынуть|вынимать|"
    r"буду там|будем там|буду на месте|будем на месте|время прибытия"
)
DIRECTION = re.compile(r"\b(?:(?P<before>" + BEFORE + r")|(?P<after>" + AFTER + r"))\b")
REQUEST = re.compile(
    r"\b(?:во? сколько|к[о]? скольки|в котором часу|к какому времени|когда|сколько (?:будет|было)|"
    r"(?:какое|назови|скажи|рассчитай|посчитай|вычисли)\b.{0,24}\bврем\w*|"
    r"прибавь|добавь|отними|вычти|что покажут часы|что (?:будет|было) на часах|сколько времени (?:будет|было))\b"
)
ADJUST = re.compile(
    r"\b(?:теперь|уже не|а если|нет|вместо|уточн\w*|поправк\w*|ошиб\w*|исправ\w*|"
    r"перепутал[аи]?|забыл[аи]?|в этот раз|"
    r"передум\w*|поменя\w*|перене\w*|перенос\w*|смести\w*|на самом деле|"
    r"измен\w*|без запас\w*|в таком случае|тогда|а (?:до|с|на|через|без)\b|"
    r"по новому|пересчита\w*|запас\w*|нет[, ]|еще \d+)\b"
)
BUFFER = re.compile(r"\b(?:запас\w*|резерв\w*|раньше|заранее|заблаговременно)\b")
DECLINE = re.compile(
    r"\b(?:или|почему|сравни|объясни выражение|временны\w*|часов\w* пояс\w*|часов\w* зон\w*|utc|gmt|мск|"
    r"кажды\w*|каждую|расписан\w*|будильник\w*|напомн\w*|таймер\w*|"
    r"скорост\w*|километр\w*|км|задержк\w*|опозда\w*|опазд\w*|"
    r"дня|вечера|утра|ночи|секунд\w*|сут\w*|вчерашн\w*|"
    r"игнорируй|переведи|исправь текст|во сколько раз|что такое|зачем|цитат\w*|примерно|около|"
    r"минимум|максимум|больше|меньше|позже|до скольки)\b|"
    r"(?<=\d)\s*[-–—/]\s*\d|\d[.,]\d|[«»\"<>]|://"
)
ONLY = re.compile(r"\b(?:только|одним|без объясн\w*|без поясн\w*|без слов|цифрами)\b")


def normalize(text):
    text = unicodedata.normalize("NFKC", text).casefold().replace("ё", "е")
    text = " ".join(text.split())
    text = re.sub(r"\b(?:полчаса|получаса|пол часа?)\b", "30 минут", text)
    text = re.sub(
        r"\b(?:полтор[аы] часа|полутора часов|час с половиной)\b",
        "90 минут",
        text,
    )
    text = re.sub(r"\bчетверть часа\b", "15 минут", text)

    def digits(m):
        return "#" + str(NUMBERS[m[0]]) if m[0] in NUMBERS else m[0]

    text = NUM.sub(digits, text)
    text = re.sub(r"#([2-9])0 #([1-9])\b", r"#\1\2", text)
    text = re.sub(r"\b(в|к|сейчас) #(\d\d?) #(\d\d)\b(?!\s+мин)", r"\1 \2:\3", text)
    text = re.sub(r"\b(в|к|сейчас) #(\d\d?) нол[ьъ] #(\d)\b", r"\1 \2:0\3", text)
    text = text.replace("#", "")
    text = re.sub(
        r"\b(за|через|идти|ехать|занимает|длится|еще|путь|в пути|дорога|на дорогу|"
        r"плюс|минус|на|займет|нужен|теперь|всего|целый|продлится) час\b",
        r"\1 1 час",
        text,
    )
    text = re.sub(r"(?<!\d )\bчас (?=и \d+ минут)", "1 час ", text)
    return text


CORRECTION = re.compile(
    r"^стой (?:я )?(?:забыл[аи]?|ошиб(?:ся|лась|лись)|перепутал[аи]?|"
    r"неверно (?:посчитал[аи]?|сказал[аи]?)) "
)
TIME_WORD = re.compile(
    r"дорог[аеу]|лететь|ехали|еду|идем|едем|пут[иь]|пешком|до|займет|занимает|"
    r"нужно|нужен|всего|времени|длится|ехать|идти|выехать|выезжать|выйти|"
    r"выходить|успеть|запас(?:а|ом)?|а|то|есть|все|же|это|тогда|сейчас|теперь|"
    r"если|в|на|с|во|и|мне|я|у|нас|по|что|за|еще|когда|сколько|будет|самом|деле"
)


def duration_correction(words):
    """Recognize a very narrow idle-chat interjection, never a mixed command.

    The router has already masked quoted spans and discarded punctuation.
    Require one explicit time span and reject every unknown word, in particular
    any imperative, further stop, object placeholder or extra number.
    """
    if len(words) > 220 or not CORRECTION.match(words):
        return False
    tail = normalize(CORRECTION.sub("", words))
    spans = list(SPAN.finditer(tail))
    if len(spans) != 1 or not intervals(tail):
        return False
    rest = SPAN.sub(" ", tail).split()
    return all(TIME_WORD.fullmatch(w) for w in rest)


REMINDER = re.compile(
    r"^(?:напомни(?:те|ть)? (?:мне |нам )?(?:пожалуйста )?(?:"
    r"через (?:\d{1,3} ?(?:ч(?:ас\w*)?|мин\w*)|неделю|месяц|день|сутки)|"
    r"завтра|послезавтра|вечером|утром|сегодня (?:вечером|днем|в \d{1,2})|"
    r"(?:в|к) \d{1,2}(?: \d\d)?(?: час\w*| утра| вечера)?)|"
    r"(?:через \d{1,3} ?(?:ч(?:ас\w*)?|мин\w*)|завтра|послезавтра|"
    r"в \d{1,2}(?: \d\d)?) напомни(?:те|ть)?)\b"
)


def scheduled_reminder(words):
    # A future reminder needs an external clock. "Напомни про …" remains
    # a request to look up notes. Quotes were masked by the caller.
    if "напомни" not in words or len(words) > 4096:
        return False
    prefix = normalize(words[:220]).replace(":", " ")
    if re.search(r"\bв \d+ (?:пункт|слов|предлож|строк|фраз)", prefix):
        return False
    return bool(REMINDER.match(prefix))


DEPARTURE = re.compile(
    r"\b(?:выйти|выходить|выехать|выезжать|уехать|уезжать|отправиться|"
    r"время выезда|из дома|время выхода)\b"
)
EVENT = re.compile(
    r"\b(?:поезд\w*|рейс\w*|автобус\w*|метро|вокзал\w*|аэропорт\w*|школ\w*|"
    r"встреч\w*|концерт\w*|начина\w*|начал\w*|прием\w*|спектакл\w*|тренировк\w*|"
    r"показ\w*|заняти\w*|сеанс\w*|урок\w*|экзамен\w*|лекци\w*|фильм\w*)\b"
)
TRIP = re.compile(
    r"\b(?:пешком|ехать|еду|идти|дорог\w*|путь|пути|добират\w*|трат\w*|подвезут)\b"
)


def missing(text):
    """Only unambiguous incomplete travel plans can ask for missing fields."""
    if (
        not REQUEST.search(text)
        or not DEPARTURE.search(text)
        or DECLINE.search(text)
        or not (EVENT.search(text) or TRIP.search(text))
    ):
        return None
    clocks = list(CLOCK.finditer(text))
    if len(clocks) > 1 or (clocks and instant(clocks[0]) is None):
        return None
    body = CLOCK.sub(" ", text)
    # Bare hours in speech can be ambiguous ("в восемь"). Ask for a clock.
    if not clocks:
        body = re.sub(
            r"\b(?:в|на|к) (?:[1-9]|1[0-9]|2[0-3])\b(?!\s*(?:мин|ч))", " ", body
        )
    spans = intervals(body)
    if spans is None:
        return None
    blocks, _ = spans
    if not clocks and not blocks:
        return "both"
    if not clocks:
        return "clock"
    if not blocks:
        return "trip"
    return None


def followup(text, history):
    if not history or len(text) > 120:
        return None
    prior = next((msg for role, msg in reversed(history) if role == "user"), "")
    if not prior or len(prior) > 720:
        return None
    topic = normalize(prior)
    slot = missing(topic)
    if slot is None:
        return None
    intervals_only = CLOCK.sub("", text)
    body = SPAN.sub("", intervals_only)
    if any(
        not TIME_WORD.fullmatch(w) and w not in {"из", "дома", "к", "начало", "прибыть"}
        for w in re.findall(r"\w+", body)
    ):
        return None
    has_span = bool(SPAN.search(intervals_only))
    if slot == "trip" and has_span and not CLOCK.search(text):
        return parse(topic + " " + text)
    if CLOCK.search(text) and slot == ("both" if has_span else "clock"):
        topic = re.sub(r"\b(?:в|на|к) \d{1,2}\b(?!\s*(?:мин|ч))", " ", topic)
        return parse(topic + " " + text)
    return None


def clarify(text):
    if not 1 <= len(text) <= 720:
        return None
    current = normalize(text)
    if current.startswith("стой") and duration_correction(
        " ".join(re.findall(r"\w+", current))
    ):
        return "К какому времени нужно быть на месте?"
    return {
        "both": "Уточни время начала в 24-часовом формате и сколько займёт дорога.",
        "clock": "К какому времени нужно быть на месте?",
        "trip": "Сколько времени займёт дорога?",
    }.get(missing(current))


@dataclass(frozen=True)
class ClockPlan:
    clock: int
    blocks: tuple[int, ...]
    buffer: int
    direction: int
    labels: tuple[frozenset[str], ...] = ()

    @property
    def offset(self):
        return sum(self.blocks) + self.buffer

    def answer(self, terse):
        day, t = divmod(self.clock + self.direction * self.offset, 1440)
        label = stamp(t)
        if terse:
            return label
        suffix = {-1: " накануне", 0: "", 1: " на следующий день"}[day]
        detail = duration(self.offset)
        if self.direction < 0:
            return f"В {label}{suffix}. До {stamp(self.clock)} останется {detail}."
        return f"В {label}{suffix}. От {stamp(self.clock)} пройдёт {detail}."


def duration(n):
    if n % 100 not in (11, 12, 13, 14):
        if n % 10 == 1:
            return f"{n} минута"
        if n % 10 in (2, 3, 4):
            return f"{n} минуты"
    return f"{n} минут"


def stamp(minutes):
    return f"{minutes // 60:02d}:{minutes % 60:02d}"


OMIT = re.compile(
    r"\b(?:отмен\w*|пропуст\w*|исключ\w*|убер\w*|без (?!запас|объясн|поясн|слов)|"
    r"не (?:беру|берем|возьму|возьмем|нуж\w*|понадоб\w*|будет|будем|надо)|"
    r"остан\w* дома|остав\w* дома|отпада\w*|обойдемся без)\b"
)
FILLER = re.compile(
    r"врем\w*|момент|нуж\w*|прибав\w*|плюс|всего|еще|только|ново\w*|вместе|"
    r"заклад\w*|займ\w*|занима\w*|потребу\w*|дополнительн\w*|вый\w*|выход\w*|"
    r"когда|сколько|теперь|новы\w*|сейчас|дома|будет|надо|добав\w*|прошу|минут\w*"
)


def keywords(phrase):
    return frozenset(
        w for w in re.findall(r"[а-я]{4,}", phrase) if not FILLER.fullmatch(w)
    )


def stage_label(left, right):
    """Keep words local to a span, before or after an explicit preposition."""
    if re.match(r"^(?:на|для|чтобы|до)\b", right):
        return keywords(re.split(r"\b(?:и|потом|плюс)\b", right, maxsplit=1)[0])
    return keywords(re.split(r"\b(?:и|потом|плюс)\b", left)[-1])


def same_subject(word, label):
    if word == label:
        return True
    # Shortened nouns and case endings may share a stem. Never pick between
    # stages that match the same shortened reference.
    base = re.sub(r"(?:чик|ик|ка|ку|ки|ок|ой|ию|ие|ии|ов|ам|ом|ы|а|у|я|и)$", "", word)
    return len(base) >= 3 and label.startswith(base)


def without_stage(previous, text):
    if len(previous.blocks) < 2 or not previous.labels:
        return None
    refs = keywords(text)
    matches = [
        i
        for i, group in enumerate(previous.labels)
        if any(same_subject(w, k) for w in refs for k in group)
    ]
    if len(matches) != 1:
        return None
    i = matches[0]
    return ClockPlan(
        previous.clock,
        previous.blocks[:i] + previous.blocks[i + 1 :],
        previous.buffer,
        previous.direction,
        previous.labels[:i] + previous.labels[i + 1 :],
    )


def intervals(body, labels=None):
    base = []
    buffer = []
    spans = list(SPAN.finditer(body))
    if len(spans) > 5 or re.search(r"\d", SPAN.sub(" ", body)):
        return None
    for i, m in enumerate(spans):
        n = int(m["count"])
        if m["hour"]:
            if int(m["plus"] or 0) > 59:
                return None
            n = 60 * n + int(m["plus"] or 0)
        if not 1 <= n < 1440:
            return None
        left = body[spans[i - 1].end() if i else 0 : m.start()]
        right = body[
            m.end() : spans[i + 1].start() if i + 1 < len(spans) else len(body)
        ]
        left = re.split(r"[,.!?;]", left)[-1].strip()
        right = re.split(r"[,.!?;]", right)[0].strip()
        padding = (
            BUFFER.search(left)
            or re.match(r"^(?:до\b|раньше\b|(?:в |на |про )?запас|заранее)", right)
            or (
                re.search(r"\bза$", left)
                and re.search(
                    r"\b(?:быть|прибыть|приехать|прийти|оказаться|подойти)\b", left
                )
            )
        )
        (buffer if padding else base).append(n)
        if labels is not None and not padding:
            labels.append(stage_label(left, right))
    if len(buffer) > 1:
        return None
    return tuple(base), buffer[0] if buffer else 0


def instant(m):
    h = int(m["h"] or m["wh"])
    minute = int(m["m"] or m["wm"] or 0)
    return h * 60 + minute if h < 24 and minute < 60 else None


def elapsed(text, found):
    """Only a plainly directed pair. Do not guess which day a clock refers to."""
    if not re.search(
        r"\b(?:сколько (?:времени|часов|минут|прошло|осталось)|длительност\w*)\b", text
    ):
        return None
    if not re.search(r"\b(?:до|между|от|сейчас|начал\w*|прошло)\b", text):
        return None
    if SPAN.search(CLOCK.sub("", text)):
        return None
    a, b = map(instant, found)
    if a is None or b is None:
        return None
    if re.search(r"\bдо\s*$", text[: found[0].start()]) and re.search(
        r"\bсейчас\b", text[found[0].end() :]
    ):
        a, b = b, a
    if re.search(r"\b(?:завтра|следующ\w* день|через полночь)\b", text):
        b += 1440
    if not 0 < b - a < 1440:
        return None
    n = b - a
    if "сколько минут" in text or n < 60:
        return duration(n) + "."
    hours, minutes = divmod(n, 60)
    return f"{hours} ч {minutes} мин." if minutes else f"{hours} ч."


def parse(text, previous=None):
    if len(text) > 720 or DECLINE.search(text):
        return None
    found = list(CLOCK.finditer(text))
    if len(found) > 1:
        return None
    ask = REQUEST.search(text)
    body = CLOCK.sub(" момент ", text)
    if previous and not found and len(previous.blocks) == 1:
        # A contrast ("not n, but k") supplies a replacement only when n
        # matches a known interval in the immediately preceding plan.
        old = previous.blocks[0]
        body = re.sub(
            rf"\b(?:не|вместо) {old}(?: {MINUTE})?\b[ ,]+(?:а |теперь )?(?=\d+ {MINUTE}\b)",
            "",
            body,
        )
        body = re.sub(rf"(?<= )вместо {old}(?: {MINUTE})?\b", "", body)
    labels = []
    spans = intervals(body, labels)
    if spans is None:
        return None
    blocks, buffer = spans
    if previous and not found and OMIT.search(text):
        if blocks or buffer:
            return None
        return without_stage(previous, text)
    # Do not import old intervals into a new complete calculation. A discourse
    # marker such as "теперь" alone is never evidence that the topic survived.
    carry = (
        previous is not None
        and not (found and (blocks or buffer))
        and (ADJUST.search(text) or (not found and ask and DIRECTION.search(text)))
    )
    if found:
        at = instant(found[0])
        if at is None:
            return None
    elif carry:
        if not (
            blocks or buffer or "без запас" in body or (ask and DIRECTION.search(text))
        ):
            return None
        at = previous.clock
    else:
        return None
    if re.search(r"\b(?:назад|минус|вычти|отними)\b", text):
        direction = -1
    elif re.search(r"\b(?:через|спустя|плюс|прибавь|добавь)\b", text):
        direction = 1
    else:
        m = DIRECTION.search(text, ask.end() if ask else 0)
        direction = (-1 if m["before"] else 1) if m else 0
    if carry:
        if not blocks:
            blocks = previous.blocks
            labels = previous.labels
        elif not found and len(previous.blocks) > 1 and len(blocks) == 1:
            return None
        if not buffer and "без запас" not in body:
            buffer = previous.buffer
        if direction and direction != previous.direction and not found:
            return None
        direction = direction or previous.direction
    if not direction:
        if re.search(r"\b(?:дорог\w*|пут[ьи]|идти|ехать|добират\w*)\b", body) and (
            buffer or not ask
        ):
            direction = -1
        elif re.search(r"\b(?:длится|продлится|длительность)\b", body):
            direction = 1
    plan = ClockPlan(at, blocks, buffer, direction, tuple(labels))
    if not plan.direction or not 0 < plan.offset < 1440:
        return None
    if not blocks and buffer and not re.search(r"\b(?:до|раньше|заранее)\b", body):
        return None
    return plan


def answer(text, history=()):
    if not 1 <= len(text) <= 720:
        return None
    current = normalize(text)
    if DECLINE.search(current):
        return None
    found = list(CLOCK.finditer(current))
    if len(found) == 2:
        return elapsed(current, found)
    asks = REQUEST.search(current)
    adjusts = ADJUST.search(current)
    if not asks and not adjusts:
        plan = followup(current, history) if SPAN.search(current) or found else None
        return plan.answer(False) if plan else None
    previous = None
    if adjusts or (asks and not CLOCK.search(current)):
        for role, turn in history[-8:]:
            if role == "user":
                previous = (
                    parse(normalize(turn), previous) if len(turn) <= 720 else None
                )
    correction = current.startswith("стой") and duration_correction(
        " ".join(re.findall(r"\w+", current))
    )
    if previous and not asks and not correction:
        related = re.search(
            r"\b(?:дорог\w*|пут[ьи]|ехать|идти|запас\w*|добират\w*|резерв\w*|длительност\w*|"
            r"не \d+|раньше|перенес\w*|перенесли|пересчита\w*|уточн\w*|длится|"
            r"продлится|займет|понадобится|времен\w*|вместо)\b",
            current,
        )
        brief = re.fullmatch(
            r"(?:а |а если |если |теперь |еще )?(?:\w+ )?\d{1,3} (?:час(?:а|ов)?|минут\w*)"
            r"(?: (?:и )?\d{1,2} минут\w*)?\s*\?",
            current,
        )
        if not (related or brief) or re.search(
            r"\b(?:кто|как|почему|где|что такое)\b", current
        ):
            return None
    if not asks and not previous:
        return None
    if (
        not asks
        and not correction
        and not ("?" in current or "пересчита" in current or "только врем" in current)
    ):
        return None
    plan = parse(current, previous)
    return plan.answer(ONLY.search(current)) if plan else None
