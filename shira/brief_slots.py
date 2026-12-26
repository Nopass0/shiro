"""Copy project and author from a stated source, keeping offsets for review.

Neither a list of practice identities nor a current screen is an input. Names
are kept verbatim (including inflection), only the whitespace is normalized.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

NAMES = ("project", "sender")
ANCHOR = re.compile(
    r"\b(?:"
    r"(?P<project>проект(?:а|у|е|ом)?|название для поиска)"
    r"|(?P<sender>отправител(?:ь|я|ю|ем)|адресант(?:а|ом)?|"
    r"автор(?:а|ом)?(?:\s+(?:письма|сообщения|выпуска|реестра))?|"
    r"от кого|кто прислал|пишет|прислал[аи]?|отправил[аи]?)"
    r"|(?P<by>от))\b",
    re.IGNORECASE,
)
LEAD = re.compile(
    r"[ \t]*(?:(?:этот|это|сам|будет|нужен|указан|с именем|называется|"
    r"под названием|с названием|с кодом|по имени|выпуска|письма|по названию|в почте|в письме|в сообщении)\b[ \t]*)?"
    r"(?:(?:[—–:\-]|№)[ \t]*)?",
    re.IGNORECASE,
)
BREAK = re.compile(
    r"[,.;!\n?\r:…«»“”„\"()[\]]|\s[—–-]\s|"
    r"\s+(?=(?:от|для|за|или|либо|(?-i:и|а)|но|где|затем|потом|далее|есть|"
    r"у (?:отправителя|автора)|имеется|находится|лежит|был[аои]?|пришел|поступил[аои]?|"
    r"по\s+(?:имени|названи\w*|проект\w*|заказ\w*|смен\w*|код\w*|дат\w*|район\w*|бригад\w*)|"
    r"на\s+(?:дату|смену|экране)|с\s+(?:файл\w*|прикреп\w*|вложен\w*|приложен\w*|двумя|реестр\w*)|"
    r"из\s+(?:почты|присланных|входящих|всех)|в\s+(?:почте|ящике|письмах|письме|начале)|"
    r"реестр\w*|ведомост\w*|отправител\w*|автор\w*|подош\w*|присла\w*|последн\w*|"
    r"новейш\w*|сам(?:ый|ое|ого|ую|ые)|согласован\w*|принят\w*|письм\w*|"
    r"проверь|ищи|получи|сделай|сохрани|скачай|найди|возьми|покажи|открой|"
    r"только|мне|для|удали|не|нужн\w*|нужен|пожалуйста|он|она|вчера|сегодня)\b)",
    re.IGNORECASE,
)
BAD_NAME = re.compile(
    r"\b(?:не|нет|мой|тот|эт\w*|некотор\w*|любо\w*|ког\w*|кто|вс[еёх]|"
    r"неизвест\w*|неясн\w*|перв\w* из|конкретно|точно|забыл\w*|позже|знаю|тут|уже|лучше|обычн\w*|друг\w*|потом|"
    r"пока|как|сам(?:ый|а|и|о)?|ниже|выше|забыл\w*|помню|скажу|назову|"
    r"укажу|уточн\w*|я|ты|пришл\w*|нуж\w*|назов\w*|пожалуйста|сначала|или|об[ае]|обоих|обеих|"
    r"вместо|письм\w*|отправител\w*|реестр\w*|проект\w*|названи\w*|только|"
    r"последн\w*|согласован\w*|котор\w*|правильн\w*|найд\w*|ищи|поищи|"
    r"пришл\w*|выбер\w*|откро\w*|остав\w*|сохран\w*|покаж\w*|удал\w*|"
    r"отправь|загрузи|скача\w*|сгрупп\w*|укаж\w*|провер\w*|продолж\w*)\b"
)
VALID_NAME = re.compile(r"[^\W\d_][^\W_]*(?:[-‑ ][^\W_]+){0,7}\Z")
RESET = re.compile(
    r"\b(?:уточняю|исправляю|исправление|поправка|правильн\w*|ошиб(?:ся|лась)|"
    r"лучше|точнее|вернее|передум\w*|вместо|нет)\b"
    r"(?:[,:— ]+\w+){0,3}[,:— ]*$"
)
NEG = re.compile(
    r"\b(?:не(?:\s+(?:бери|выбирай|надо|нужен|нужна|нужно|учитывай|используй|делай|требуется|по|из|от|для)){0,2}|"
    r"кроме|вместо|исключи|без|никаких)\s*$"
)
NEG_TAIL = re.compile(
    r"^\s+не\s+(?:нуж\w*|бери|надо|использу\w*|выбирай|хочу|будем|ставь)\b"
)


def clean(text):
    return " ".join(text.lower().replace("ё", "е").split())


def quotes(text):
    """Map outermost spans including their delimiters. Do not infer a closing quote."""
    pairs = {"«": "»", '"': '"', "„": "“", "“": "”"}
    spans, expect = {}, []
    start = 0
    for i, ch in enumerate(text):
        if expect and ch == expect[-1]:
            expect.pop()
            if not expect:
                spans[start] = i + 1
        elif ch in pairs:
            if not expect:
                start = i
            if len(expect) > 2:
                raise ValueError("quotes")
            expect.append(pairs[ch])
        elif ch in "»”":
            raise ValueError("quotes")
    if expect:
        raise ValueError("quotes")
    return spans


def name(s, limit):
    v = " ".join(s.split())
    if not 2 <= len(v) <= limit or not VALID_NAME.fullmatch(v):
        return None
    if BAD_NAME.search(clean(v)) or clean(v) in {
        "по",
        "от",
        "на",
        "все",
        "без",
        "первый",
        "первая",
        "второй",
        "вторая",
    }:
        return None
    return v


@dataclass
class Fields:
    values: dict = field(default_factory=dict)
    evidence: dict = field(default_factory=dict)
    conflicts: set = field(default_factory=set)
    omitted: set = field(default_factory=set)
    denied: dict = field(default_factory=dict)
    touched: set = field(default_factory=set)

    def add(self, key, value, start, end, prefix="", *, negative=False):
        self.touched.add(key)
        if not value:
            self.omitted.add(key)
            return
        current = clean(self.values.get(key, ""))
        if negative:
            self.denied.setdefault(key, set()).add(clean(value))
            if current == clean(value):
                self.values.pop(key, None)
                self.evidence.pop(key, None)
                self.omitted.add(key)
            return
        if RESET.search(clean(_prior(prefix, len(prefix)))):
            self.conflicts.discard(key)
            self.denied.pop(key, None)
            current = ""
        if (current and current != clean(value)) or clean(value) in self.denied.get(
            key, set()
        ):
            self.conflicts.add(key)
        self.values[key] = value
        self.evidence[key] = {"source": "request", "start": start, "end": end}
        self.omitted.discard(key)

    def merge(self, update):
        """A clarification replaces only expressly named fields."""
        for key in update.touched:
            self.touched.add(key)
            if key in update.values:
                self.values[key] = update.values[key]
                self.evidence[key] = {**update.evidence[key], "source": "clarification"}
                self.conflicts.discard(key)
                self.omitted.discard(key)
            else:
                self.values.pop(key, None)
                self.evidence.pop(key, None)
                self.omitted.add(key)
        self.conflicts.update(update.conflicts)

    def reliable(self):
        return {
            k: v
            for k, v in self.values.items()
            if k not in self.conflicts and k not in self.omitted
        }


def _prior(text, pos):
    return re.split(r"[.!?\n;]", text[max(0, pos - 105) : pos])[-1]


def _piece(text, pos, spans, key):
    if pos in spans:
        lo, hi = pos + 1, spans[pos] - 1
    else:
        match = BREAK.search(text, pos, min(len(text), pos + 90))
        lo, hi = pos, match.start() if match else min(len(text), pos + 90)
    while hi > lo and text[hi - 1].isspace():
        hi -= 1
    value = name(text[lo:hi], 45 if key == "project" else 60)
    return value, lo, hi


def _group(fields, masked):
    lower = masked.lower().replace("ё", "е")
    pos = 0
    for m in re.finditer(r"\b(район|бригад)[а-я]*\b", lower):
        lead = _prior(lower, m.start())
        tail = lower[m.end() : m.end() + 40]
        negative = NEG.search(lead.rstrip('«„“"')) or NEG_TAIL.match(tail.lstrip('»”"'))
        # A plain mention of a leader or column in a report is not a grouping request.
        if (
            not negative
            and re.search(r"\b(?:лидер|перв\w*|названи\w*|отчет\w*)\b", lead)
            and not re.search(r"\b(?:групп\w*|сгрупп\w*|разби\w*|по|для)\b", lead)
        ):
            continue
        value = "Район" if m[1] == "район" else "Бригада"
        prefix = lower[pos : m.start()]
        fields.add("group", value, m.start(), m.end(), prefix, negative=bool(negative))
        pos = m.end()


def extract(source):
    fields = Fields()
    spans = quotes(source)
    # Replace quoted interiors one for one to keep offsets in the user's text.
    masked = list(source)
    for start, end in spans.items():
        masked[start:end] = ["\ufffc"] * (end - start)
    flat = "".join(masked)
    previous = {}
    consumed = set()
    for m in ANCHOR.finditer(flat):
        if masked[m.start()] == "\ufffc":
            continue
        role = m.lastgroup
        key = "sender" if role == "by" else role
        pos = LEAD.match(source, m.end()).end()
        if pos >= len(source):
            continue
        before = _prior(flat, m.start()).lower()
        if re.search(r"\b(?:исправ\w*|поменя\w*|измени\w*|замени\w*)\s*$", before):
            target = re.match(r"на\s+", source[pos:], re.IGNORECASE)
            if target:
                pos += target.end()
        if role == "by":
            if pos not in spans and not re.search(
                r"реестр|письм|ведомост|сообщени|выпуск|рассыл|пришл|получ|согласова|проект|данны|материал",
                before,
            ):
                continue
            if re.match(
                r"(?:отправител|автор|бол[ье]|мал|макс|высок|нов|стар|круп|мень|ран|даты|дня|имени|дорог)",
                source[pos:],
                re.IGNORECASE,
            ):
                continue
        pre = re.match(r"не\s+", source[pos:], re.IGNORECASE)
        if pre:
            pos += pre.end()
        value, a, z = _piece(source, pos, spans, key)
        if not value:
            if role != "by" and re.match(
                r"не |я |забы|неизвест|любо|потом|позже|скажу|уточн|конкретно|точно",
                source[pos:],
                re.IGNORECASE,
            ):
                fields.add(key, None, a, z)
            continue
        rest = spans.get(pos, z)
        negative = bool(pre or NEG.search(before) or NEG_TAIL.match(flat[rest:]))
        fields.add(
            key, value, a, z, flat[previous.get(key, 0) : m.start()], negative=negative
        )
        masked[a:z] = ["\ufffc"] * (z - a)
        consumed.add(pos)
        previous[key] = z
        after = source[rest:]
        if re.match(r"^\s*(?:или|либо)\b", after, re.IGNORECASE) or re.match(
            r"^\s+и\s+(?:[А-ЯЁA-Z«“\"]|втор\w*\b|еще\b)", after
        ):
            fields.conflicts.add(key)
        if negative:
            alt = re.match(r",?\s+(?:а|лучше)\s+", source[rest:], re.IGNORECASE)
            if alt:
                value2, lo, hi = _piece(source, rest + alt.end(), spans, key)
                if value2:
                    consumed.add(rest + alt.end())
                    fields.add(key, value2, lo, hi, "исправление")
                    masked[lo:hi] = ["\ufffc"] * (hi - lo)
    working = list(source)
    for i, ch in enumerate(masked):
        if ch == "\ufffc" and not any(lo <= i < hi for lo, hi in spans.items()):
            working[i] = " "
    for lo, hi in spans.items():
        # Quoted names and headings are opaque. Keep quoted technical labels.
        content = clean(source[lo + 1 : hi - 1])
        if lo not in consumed and content in {
            "бригада",
            "район",
            "принято",
            "согласовано",
            "заголовок",
            "на проверке",
        }:
            continue
        working[lo:hi] = [" "] * (hi - lo)
    scrubbed = "".join(working)
    _group(fields, scrubbed)
    return fields, scrubbed
