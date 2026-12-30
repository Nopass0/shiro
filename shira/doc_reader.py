"""Small, disposable extractive readers for the local file-search panel."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from .field_reader import (
    OTHER,
    Fields,
    ambiguous,
    collect,
    question,
    read,
)
from .record_scope import HEADER, NAME, project
from .span_reader import Reader

RECORDS = "reader_records.onnx"
PROSE = "reader_prose.onnx"
LABEL = re.compile(
    r"(?:^|[;\n.!?]\s*)\s*(?:[\w№-]+(?:\s+|(?=[:—]))){1,6}\s*[:—]\s*\S", re.MULTILINE
)
BUSINESS = re.compile(
    r"\b(?:проект[аеуы]?|смет\w+|бюджет\w*|отгруз\w*|накладн\w*|заявк\w*|получател\w*|контракт\w*|расход\w+|заказ[ауе]?|поставк\w+|привез\w*|срок\w*|потрат\w*|короб\w*|совещани\w*|планер\w*|планёр\w*|курьер\w*|мероприяти\w*|достав\w*|догово[р]\w*|опла[тч]\w+|дедлайн\w*|прораб\w*|координатор\w*|филиал\w*|руководител\w*)\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class Finding:
    begin: int
    end: int
    path: str

    def quote(self, source):
        return source[self.begin : self.end]


def looks_like_record(query, context):
    # Several dates are common in historical prose. Prefer a record only
    # with a named scope, business terms or several short labelled fields.
    if HEADER.search(context) or BUSINESS.search(query):
        return True
    if len(context) > 850:
        return False
    if BUSINESS.search(context):
        return True
    lines = [s for s in re.split(r"(?<=[.!?;])\s+|\n+", context) if s.strip()]
    lens = [len(s.split()) for s in lines]
    if not lens or max(lens) > 19 or sum(lens) > 9 * len(lens):
        return False
    if LABEL.search(context) or len(lines) >= 3 and max(lens) <= 12:
        return True
    pieces = collect(context)
    return any(p.kind in ("money", "time") for p in pieces) or (
        len(context) <= 200 and bool(pieces) and max(lens) <= 10
    )


def result(source, hit, path):
    if hit is None or not 0 <= hit.begin < hit.end <= len(source):
        return None
    span = hit.quote(source)
    if not span.strip() or len(span) > 230 or span != source[hit.begin : hit.end]:
        return None
    return Finding(hit.begin, hit.end, path)


# A second reader must not re-enable an answer that a later edit revokes.
# Look only inside this record. Never turn an apparent correction into a
# replacement answer, since a second date could be another event altogether.
SCHEDULE = re.compile(
    r"\b(?:когда|сколько|срок\w*|дат[ауые]|час\w*|начн\w*|врем\w*|числ[аоу])\b"
)
REVISED = re.compile(
    r"\b(?:отмен\w*|аннулир\w*|отлож\w*|перен(?:ес|ос)\w*|сдвин\w*|"
    r"после пересмотра|отзыва\w*|не будет|не состои\w*|уже не|не состо\w*|"
    r"отозва\w*|недействител\w*|не актуаль\w*|неактуаль\w*|неверн\w*|"
    r"измен(?:ен|ил)\w*|скорректир\w*|исправ(?:лен|ил)\w*|ошиб\w*|устар\w*|"
    r"не назнач\w*|не определ\w*|не согласован\w*|неизвестн\w*|"
    r"(?:нов\w*|друг\w*)\s+(?:время|дата|срок|число)|вместо|уточня\w*|замен\w*)\b"
)
EVENTS = re.compile(
    r"\b(?:встреч|доклад|концерт|заняти|лекци|ужин|обед|собрани|трениров|звон|созвон|доставк|курьер|"
    r"семинар|показ|матч|рейс|совещани|урок|инструктаж|планерк|экскурси|конференци|презентаци)"
)
STAMP = re.compile(r"\b(?:[01]?\d|2[0-3])[:.][0-5]\d\b")


def current(query, context, region, finding):
    """Abstain on a later reschedule. Offsets refer to the original text."""
    if not finding or not region.start <= finding.begin < finding.end <= region.stop:
        return None

    def low(t):
        return t.casefold().replace("ё", "е")

    q = low(query)
    if not (SCHEDULE.search(q) or STAMP.search(finding.quote(context))):
        return finding
    later = low(context[finding.end : region.stop])
    if not REVISED.search(later):
        return finding
    # For an explicitly different event only, leave the first clock intact.
    topic = set(EVENTS.findall(q))
    for phrase in re.split(r"[.?!;\n]+", later):
        if REVISED.search(phrase):
            mentioned = set(EVENTS.findall(phrase))
            if not (topic and mentioned and topic.isdisjoint(mentioned)):
                return None
    return finding


class DocumentReader:
    """Use one shared semantic session. Load each optional model on first use."""

    def __init__(self, base, models, encoder):
        self.base = Path(base)
        self.models = Path(models)
        self.encoder = encoder
        self.fields = None
        self.records = None
        self.prose = None
        self.gate = None
        self.notes = None

    def predict(self, query, context, cancel=lambda: False):
        if (
            not query.strip()
            or not context.strip()
            or len(query) > 320
            or len(context) > 1536
            or cancel()
        ):
            return None
        region = project(query, context)
        if region is None:
            return None
        record = looks_like_record(query, context)
        # Two checks may request the same logits. Reuse them for this call
        # only. A subsequent question, even in the same file, starts clean.
        present = False
        raw = None

        def general():
            nonlocal present, raw
            if not present and not cancel():
                if self.prose is None:
                    self.prose = Reader(self.base, self.models, filename=PROSE)
                raw = self.prose.predict(query, context, cancel)
                present = True
            return raw

        prior = self._primary(query, context, cancel, region, record, general)
        if prior is not None or cancel() or region.explicit:
            return None if cancel() else current(query, context, region, prior)

        # Never send named records to the less constrained notes model. A
        # second look is limited to short narratives in this same selection.
        from .memo_reader import CHECK, MEMO, REVIEW, Notes, acceptable
        from .memo_scope import initial, narrative

        if not (
            narrative(query, context)
            and initial(query, context)
            and acceptable(query, context)
            and all((self.models / f).is_file() for f in (MEMO, REVIEW, CHECK, PROSE))
        ):
            return None
        if self.notes is None:
            self.notes = Notes(self.base, self.models, self.encoder)
        if cancel():
            return None

        hit = self.notes.predict(query, context, general, cancel)
        return (
            None
            if cancel()
            else current(query, context, region, result(context, hit, "memo"))
        )

    def _primary(self, query, context, cancel, region, record, general):
        if record:
            if ambiguous(region.slice(context)) or (
                NAME.search(query) and not region.explicit
            ):
                return None
            if self.fields is None:
                self.fields = Fields(self.models, self.encoder)
            if cancel():
                return None
            if self.records is None:
                self.records = Reader(self.base, self.models, filename=RECORDS)
            if cancel():
                return None
            hit = read(self.fields, self.records, query, context, cancel)
            return None if cancel() else result(context, hit, "record")
        if not (self.models / PROSE).is_file() or OTHER.search(question(query)):
            return None
        from .span_confidence import Quality

        if self.gate is None:
            self.gate = Quality(self.models)
        if cancel():
            return None
        hit = general()
        if hit is None or cancel():
            return None
        score = self.gate.score(query, context, hit)
        if not score >= self.gate.cut or cancel():
            return None
        from .memo_scope import complete

        return result(context, complete(query, context, hit), "prose")
