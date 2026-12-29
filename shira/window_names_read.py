"""A standalone verifier for a single token in a document list."""

import re
from collections import Counter

import numpy as np

from .quick_ocr import check
from .window_list import Unclear, spans

ALPHABETS = ("abcdefghijklmnopqrstuvwxyz", "абвгдеёжзийклмнопрстуфхцчшщъыьэюя")
SYMBOLS = "".join(ALPHABETS) + "0123456789#"
WIDTH = 160


def decode(logits):
    """Use the least confident visible glyph, never average over a typo."""
    ids = np.argmax(logits, axis=2)
    first = ids != 0
    first[:, 1:] &= ids[:, 1:] != ids[:, :-1]
    rows, steps = np.nonzero(first)
    codes = ids[rows, steps]
    scores = logits[rows, steps]
    scores -= scores[np.arange(len(codes)), codes, None]
    confidences = 1.0 / np.exp(scores).sum(axis=1)
    confidence = np.ones(len(logits), np.float32)
    np.minimum.at(confidence, rows, confidences)
    counts = np.bincount(rows, minlength=len(logits))
    chars = "".join(SYMBOLS[c - 1] for c in codes)
    result = []
    i = 0
    for count, p in zip(counts, confidence, strict=True):
        result.append((chars[i : i + count], float(p) if count else 0.0))
        i += count
    return result


class Names:
    def __init__(self, model):
        from shira.window_units import session

        self.net = session(model)
        if (
            self.net.get_inputs()[0].shape[1:] != [1, 32, WIDTH]
            or self.net.get_outputs()[0].shape[-1] != len(SYMBOLS) + 1
        ):
            raise ValueError("Incompatible token reader")

    def read(self, gray, boxes, heights=(19, 22, 25), *, lang=None):
        from shira.quick_ocr import prepare

        if not 1 <= len(boxes) <= 32 or not 1 <= len(heights) <= 4:
            raise ValueError("Token crop budget")
        x = np.zeros((len(boxes), len(heights), 1, 32, WIDTH), np.float32)
        for i, box in enumerate(boxes):
            for j, height in enumerate(heights):
                im = prepare(gray, box, height, WIDTH - 12)
                if im is None:
                    continue
                h, w = im.shape
                a = (32 - h) // 2
                x[i, j, 0, a : a + h, 5 : 5 + w] = im / 255
        logits = self.net.run(None, {"ink": x.reshape(-1, 1, 32, WIDTH)})[0]
        readings = decode(logits) if lang is None else script_consensus(logits, lang)
        return [
            readings[i : i + len(heights)]
            for i in range(0, len(readings), len(heights))
        ]


def script_consensus(logits, lang):
    """Constrain only the writing system, never the expected word.

    Roman and Cyrillic alphabets share several shapes. Permit only the
    requested script in the candidate reading. Non-letters and the
    rejection glyph retain their probabilities.
    """
    restricted = logits.copy()
    start = 1 if lang else 1 + len(ALPHABETS[0])
    restricted[:, :, start : start + len(ALPHABETS[1 - lang])] = -1000.0
    return decode(restricted)


ASK = re.compile(r"([a-z]{3,16}|[а-яё]{3,16}) ([0-9]{3,8})(?: \| ([0-9]{2,8}))?")
HEADERS = (("document", "number", "folder"), ("документ", "номер", "папка"))


def parse(value):
    match = (
        ASK.fullmatch(value.strip().lower())
        if isinstance(value, str) and len(value) < 48
        else None
    )
    if not match:
        raise Unclear("query")
    return match.groups()


def mode(readings, minimum=0.7):
    if not readings:
        return ""
    counts = Counter(word for word, score in readings if word and score >= minimum)
    if not counts:
        return ""
    token, n = counts.most_common(1)[0]
    return token if n * 2 > len(readings) else ""


def confirm_number(gray, box, target, caption, numbers, cancel):
    # A blurred glyph near the decision boundary can be consistent at a
    # nearby size. Collect two strong readings from the number verifier.
    # Never hide a conflicting result by repeatedly resizing.
    raw = caption._read(gray, [box], cancel, height=22)[0]
    if raw[0] != target or not target.isdigit():
        raise Unclear("numeric conflict")
    if raw[1] < 0.90:
        for height in (18, 26):
            [(word, p)] = caption._read(gray, [box], cancel, height=height)
            if word != target or p < 0.90:
                raise Unclear("numeric review")
    votes = 0
    for heights in ((19, 22, 25), (18, 26)):
        for word, p in numbers.read(gray, [box], cancel, heights)[0]:
            if word and word != target:
                raise Unclear("numeric conflict")
            votes += int(word == target and p >= 0.70)
        if votes >= 2:
            return
    raise Unclear("numeric review")


def separators(gray):
    """A title divider must reach both ends of its heading, not just a serif."""
    w = gray.shape[1]
    dark = gray[:65] < 221
    lines = np.flatnonzero(dark.sum(1) > w * 0.82)
    if len(lines) != 1 or not 16 <= lines[0] < 60:
        raise Unclear("header rule")
    y = int(lines[0])
    edges = np.flatnonzero(dark[:y].all(0))
    edges = edges[(edges > 20) & (edges < w - 5)]
    if not len(edges):
        raise Unclear("columns")
    cuts = np.split(edges, np.flatnonzero(np.diff(edges) > 1) + 1)
    if len(cuts) not in (2, 3) or any(len(c) > 3 for c in cuts):
        raise Unclear("columns")
    left = [0] + [int(c[-1]) + 2 for c in cuts]
    right = [int(c[0]) - 1 for c in cuts] + [w]
    columns = [(a, 0, b, y) for a, b in zip(left, right, strict=True)]
    if len(columns) == 4:
        if (
            w - columns[3][0] >= 45
            or (gray[:y, columns[3][0] :] < 186).any()
            or (gray[y + 1 :, columns[3][0] :] < 186).any()
        ):
            raise Unclear("extra column")
        columns.pop()
    if any(b - a < 45 for a, _, b, _ in columns):
        raise Unclear("narrow column")
    return columns


def header_language(gray, columns, reader, extra, cancel):
    """Require all roles in order. A different recognized role always vetoes."""
    votes = [reader._read(gray, columns, cancel, height=h) for h in (22, 19, 25)]
    labels = tuple(mode(group, 0.90) for group in zip(*votes, strict=True))
    for index in range(3):
        recognized = {
            row[index][0] for row in votes if row[index][0] in HEADERS[0] + HEADERS[1]
        }
        if len(recognized) > 1:
            raise Unclear("conflicting title")
    if labels in HEADERS:
        return HEADERS.index(labels)
    if extra is None:
        raise Unclear("header")
    # A missing letter can be read as a numeral in monospace fonts. Only
    # one uncertain title is permitted. Never repair a swapped column.
    found = []
    for lang, wanted in enumerate(HEADERS):
        k = [j for j in range(3) if labels[j] != wanted[j]]
        if len(k) != 1:
            continue
        j = k[0]
        if any(
            v[j][0] in HEADERS[0] + HEADERS[1] for v in votes if v[j][0] != wanted[j]
        ):
            continue
        check(cancel)
        [confirm] = extra.read(gray, [columns[j]], lang=lang)
        if mode(confirm) == wanted[j]:
            found.append(lang)
    if len(found) != 1:
        raise Unclear("header")
    return found[0]


def multiscale(gray, boxes, caption, small, lang, cancel):
    """Read independently in both networks, retaining full spellings."""
    # No one-pixel heuristic here. The interline whitespace is established
    # already. Every model sees the full, unchanged isolated row.
    check(cancel)
    first = (19, 22, 25)
    more = (17, 20, 23, 27)
    cap = [caption._read(gray, boxes, cancel, height=h) for h in first + more]
    words = [mode(group, 0.90) for group in zip(*cap, strict=True)]
    if small is None:
        yield from words
        return
    a = small.read(gray, boxes, first, lang=lang)
    check(cancel)
    b = small.read(gray, boxes, more, lang=lang)
    for old, left, right in zip(words, a, b, strict=True):
        token = mode(left + right)
        yield token if old and token.replace("ё", "е") == old else ""


def row_grid(gray, cols):
    start = cols[0][3] + 1
    ink = gray[start:] < 186
    left, _, right, _ = cols[1]
    column = ink[:, left:right]
    marks = spans(column.sum(1) >= 2)
    marks = marks[np.diff(marks).ravel() >= 6]
    if len(marks) < 6:
        raise Unclear("bands")
    pitch = round(float(np.median(np.diff(marks[:, 0]))))
    if not 15 <= pitch <= 54:
        raise Unclear("pitch")
    count = len(ink) // pitch
    if not 6 <= count <= 48 or not count <= len(marks) <= count + 1:
        raise Unclear("count")
    offsets = marks[:count, 0] - np.arange(count) * pitch
    if (
        offsets.min() < 0
        or offsets.max() > pitch * 0.48
        or np.ptp(offsets) > pitch * 0.20
    ):
        raise Unclear("uneven")
    # A lower stroke (р, у, g) can fall just after the nominal
    # bottom of a row. Measure the unconditional gap over all rows
    # before the first digit baseline, including name and folder ink.
    active = ink[: pitch * count].reshape(count, pitch, -1).any((0, 2))
    gap = spans(~active[: int(offsets.min())])
    gap = [(int(a), int(b)) for a, b in gap if b - a >= 2]
    if len(gap) != 1:
        raise Unclear("row boundaries")
    low, high = gap[0]
    # Preserve any descenders and the same row count at the bottom.
    # When the next row is clipped, avoid indexing its text.
    phase = min((low + high) // 2, len(ink) % pitch)
    if phase < low:
        raise Unclear("clipped descent")
    profile = column[phase : phase + pitch * count].sum(0)
    return start + phase, pitch, count, profile
