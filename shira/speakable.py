"""Select a confirmed prefix without racing the next unverified token."""

import re

# A following lexical token is required even after a sentence mark. This
# keeps the last chunk nonempty, including after trailing whitespace.
_BREAK = re.compile(r"([.!?…]+[»”\"’)]?|[,;:])\s+(?=\w|[«“\"]\w)")
_JOIN = re.compile(
    r"(?:а|но|чтобы|хотя|потому|поэтому|пока|зато|если|когда|"
    r"котор\w+|иначе|затем|тогда|ведь|причём|причем)\b",
    re.IGNORECASE,
)
_SHORT = re.compile(
    r"\b(?:[а-яА-ЯЁёA-Za-z]|гг|руб|коп|см|рис|стр|им|проф|тов|др|напр|мин|ул|тел|пр|ср|англ)\.$",
    re.IGNORECASE,
)


def boundary(text, initial=True):
    """Commit one prosodic unit. Return the offset into the original string."""
    for m in _BREAK.finditer(text):
        point = m.end()
        left = text[:point].strip()
        if _SHORT.search(left) or len(left) < 16:
            continue
        if not any(ch.isalpha() for ch in left):
            continue
        if m[1] in {",", ";", ":"}:
            # Split at most once inside a long sentence, after several
            # words and before a complete connective. Leave enumerations,
            # times, decimal amounts, literal quotes and code alone.
            if not initial or len(left) < 26 or len(left.split()) < 4:
                continue
            if any(ch in left for ch in "«»\"“”`/:@") or re.search(r"\d[.,;:]$", left):
                continue
            if not _JOIN.match(text[point:]) or not re.search(r"\s+\w", text[point:]):
                continue
        return point
    return 0
