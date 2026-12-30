"""Select the entity named by a user and preserve offsets in the unchanged excerpt.

The parser is limited to short labelled project records. It never treats an
unrelated label in an adjacent record as evidence for the requested entity.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

NAME = re.compile(r"""[«„“"]([^»“”"\r\n]{1,72})[»“”"]""")
HEADER = re.compile(
    r"""(?:^|(?<=[\n.!?]))[ \t]*(?:(?:(?:отч[её]т|сводка|карточка|заметки|итоги|данные|сведения)\s+)?(?:(?:по|для|о|об)\s+)?(?:проект[аеу]?|групп[аыеу]?|заказ[аеу]?|отдел[аеу]?|команд[аыеу]?|заявк[аеиу]|направлени[еяюи]|папк[аеуи]|контракт[аеу]?|объект[аеу]?|клиент[аеу]?)\s*[:№-]?\s*)?[«„“"](?P<name>[^»“”"\r\n]{1,72})[»“”"](?P<tail>(?:\s+(?:за|на)\s+(?:день|сегодня|месяц|неделю|год|квартал))?\s*[.:,\n—–\-]|$)""",
    re.IGNORECASE,
)
BREAK = re.compile(r"(?<=[.!?;])\s+|\n+")
TOKEN = re.compile(r"[^\W_]+", re.UNICODE)


def canonical(name):
    return " ".join(unicodedata.normalize("NFC", name).casefold().split())


@dataclass(frozen=True)
class Region:
    start: int
    stop: int
    key: str | None = None
    explicit: bool = False

    def slice(self, context):
        return context[self.start : self.stop]


def project(query, context):
    """None means 'entity ambiguous or absent'. A Region never joins intervals."""
    names = list(NAME.finditer(query))
    headers = list(HEADER.finditer(context))
    if not headers:
        # In a list of records a quoted entity is a requirement. In free
        # prose the complete quoted string must at least be present.
        if (
            len(names) > 1
            or names
            and not any(
                canonical(names[0][1]) == canonical(m[1])
                for m in NAME.finditer(context)
            )
        ):
            return None
        return Region(0, len(context)) if context else None
    if len(names) > 1:
        return None
    key = canonical(names[0][1]) if names else None
    if not key:
        # Unquoted names must include complete words and be uniquely named.
        mentioned = set()
        q = " " + canonical(query) + " "
        for h in headers:
            n = canonical(h["name"])
            if len(n) >= 3 and re.search(r"(?<!\w)" + re.escape(n) + r"(?!\w)", q):
                mentioned.add(n)
        if len(mentioned) == 1:
            key = mentioned.pop()
        elif len(headers) > 1 or re.search(
            r"\b(?:проект[аеу]?|групп[аеыу]?|заявк[аеиу])\s+[А-ЯЁA-Z]", query
        ):
            return None
        else:
            return Region(0, len(context))
    hits = [i for i, h in enumerate(headers) if canonical(h["name"]) == key]
    if len(hits) != 1:
        return None
    i = hits[0]
    hi = headers[i + 1].start() if i + 1 < len(headers) else len(context)
    lo = headers[i].end()
    while lo < hi and context[lo].isspace():
        lo += 1
    while lo < hi and context[hi - 1].isspace():
        hi -= 1
    # Unknown quoted headings can introduce another record. Fail closed
    # instead of consuming a suffix that did not pass the boundary parser.
    if hi == lo or NAME.search(context, lo, hi):
        return None
    return Region(lo, hi, key, True)


def without_entity(query):
    return " ".join(NAME.sub(" ", query).split()).strip(" ?.,!:-")


def scoped(reader, query, context, cancel=lambda: False):
    """Run one reader on a single region and invert the coordinate transform."""
    from dataclasses import replace

    if cancel() or len(context) > 1536 or len(query) > 320:
        return None
    area = project(query, context)
    if area is None:
        return None
    short_query = without_entity(query) if area.explicit else query
    if not short_query:
        return None
    prediction = reader.predict(short_query, area.slice(context), cancel)
    if (
        prediction is None
        or cancel()
        or not (0 <= prediction.begin < prediction.end <= area.stop - area.start)
    ):
        return None
    return replace(
        prediction, begin=prediction.begin + area.start, end=prediction.end + area.start
    )
