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
        if looks_like_record(query, context):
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
        if self.prose is None:
            self.prose = Reader(self.base, self.models, filename=PROSE)
        hit = self.prose.predict(query, context, cancel)
        if hit is None or cancel():
            return None
        score = self.gate.score(query, context, hit)
        return (
            result(context, hit, "prose")
            if score >= self.gate.cut and not cancel()
            else None
        )
