"""Verify three user-provided fields on one visible baseline, never across rows."""

from __future__ import annotations

import re
from datetime import date

import cv2
import numpy as np

from .quick_ocr import check
from .window_paper import amount
from .window_row import ROW, fields

DATE = re.compile(
    r"([0-9]{2})\.([0-9]{2})\.([0-9]{4})|([0-9]{4})-([0-9]{2})-([0-9]{2})"
)


def calendar(s):
    m = DATE.fullmatch(s)
    if not m:
        return None
    try:
        return date(*map(int, (m[3], m[2], m[1]) if m[1] else (m[4], m[5], m[6])))
    except ValueError:
        return None


def request(label):
    if not isinstance(label, str) or not 1 <= len(label) <= 96:
        return None
    values = label.split(" | ")
    if len(values) != 3:
        return None
    key, when, total = values
    day = calendar(when)
    cost = amount(total)
    if day is None or not cost or len(cost[1]) > 9 or not ROW.fullmatch(key.lower()):
        return None
    return key, day, cost


def cells(gray, position):
    """Find complete, disjoint column contents sharing the identifier's baseline."""
    h, w = gray.shape
    x, y, r, b = position
    if not 0 <= x < r <= w or y <= 2 or b >= h - 2:
        return []
    # Discard grid lines only when they extend beyond the entire text.
    y0 = min(y, 10)
    ink = cv2.threshold(gray[y - y0 : min(h, b + 10)], 176, 1, cv2.THRESH_BINARY_INV)[1]
    ink[:, ink.all(0)] = 0
    ink[ink.sum(1) > w * 0.90] = 0
    body = ink[y0 : y0 + b - y]
    letter = np.flatnonzero(body[:, x:r].any(1))
    if not len(letter):
        return []
    top, bottom = int(letter[0]), int(letter[-1] + 1)
    size = bottom - top
    if size < 7:
        return []
    active = np.flatnonzero(body.any(0))
    if not len(active):
        return []
    # A normal word space is smaller than a column break. Reject fragments
    # at the viewport edges, including a missing minus or currency.
    gap = max(10, min(12, round(size * 0.71)))
    distances = np.diff(active) - 1
    breaks = distances >= gap
    # Grouped thousands on a large display can have wide internal spaces.
    # Keep them together only inside a complete column. Never use a visible
    # divider as permission to split contiguous or almost contiguous text.
    for l, _, end, _ in headings(gray, y):
        inside = (active[:-1] >= l) & (active[1:] < end)
        breaks[inside & (distances <= min(18, 0.92 * size))] = False
    cuts = np.flatnonzero(breaks) + 1
    boxes = []
    for part in np.split(active, cuts):
        left, right = int(part[0]), int(part[-1] + 1)
        if left < r and right > x:
            if left < x - 1 or right > r + 1:
                return []
            continue
        if left < 3 or right > w - 3:
            return []
        rows = ink[:, left:right].any(1)
        empty = np.flatnonzero(~rows)
        center = y0 + (top + bottom) // 2
        before, after = empty[empty < center], empty[empty > center]
        if not len(before) or not len(after):
            return []
        first, last = int(before[-1] + 1) - y0, int(after[0]) - y0
        if last - first < 0.55 * size or last - first > size * 1.52:
            return []
        if abs((first + last) - (top + bottom)) > size * 0.48:
            return []
        boxes.append((left - 2, y + first - 2, right + 2, y + last + 2))
    return boxes


def parse(s):
    if (value := calendar(s)) is not None:
        return "date", value
    if (value := amount(s)) is not None:
        return "amount", value
    return None


def consensus(primary, second):
    """Require agreement across independent OCR networks. Never guess a digit."""
    a = [parse(s) for s, p in primary if p >= 0.90]
    b = [parse(s) for s, p in second if p >= 0.48]
    readings = {x for x in a + b if x}
    if len(readings) != 1:
        return None
    value = readings.pop()
    if value not in a or value not in b or a.count(value) + b.count(value) < 3:
        return None
    return value


def headings(gray, above):
    """Locate a real column header. Require dark dividers over a light band."""
    w = gray.shape[1]
    dark = gray[:above] < 221
    rules = np.flatnonzero(dark.sum(1) > 0.82 * w)
    for line in rules[::-1][:8]:
        y = int(line)
        if y < 16:
            break
        band = dark[y - 16 : y]
        if band.mean() >= 0.45:
            continue
        edges = np.flatnonzero(band.all(0))
        edges = edges[(edges > 20) & (edges < w - 5)]
        if not len(edges):
            continue
        borders = np.split(edges, np.flatnonzero(np.diff(edges) > 1) + 1)
        if not 2 <= len(borders) <= 7 or any(len(cut) > 3 for cut in borders):
            continue
        origin = max(0, y - 48)
        strip = dark[origin:y]
        start = np.flatnonzero((~strip[:, edges]).any(1) | (strip.sum(1) > 0.6 * w))
        top = origin + (int(start[-1]) + 1 if len(start) else 0)
        if y - top < 16:
            continue
        left = [0] + [int(b[-1]) + 2 for b in borders]
        right = [int(b[0]) - 1 for b in borders] + [w]
        return [(l, top, r, y) for l, r in zip(left, right, strict=True) if r - l >= 45]
    return []


def columns(gray, rows, position, readings, cancel):
    """Verify visible titles twice per cell and reject competing roles."""
    headers = headings(gray, position[1])
    if not 3 <= len(headers) <= 6:
        return False
    sites = []
    for box in [
        position,
        readings["date"][1],
        readings["amount"][1],
    ]:
        left, _, right, _ = box
        choices = [(l, t, r, b) for l, t, r, b in headers if l <= left and r >= right]
        if len(choices) != 1:
            return False
        sites.append(choices[0])
    if len(set(sites)) != 3:
        return False
    # On native list headers a single resize can collapse two neighbouring
    # strokes. Demand two *literal* votes on distinct scales for each title.
    # Refuse any competing supported title or distinct role in these views.
    votes = [[], [], []]
    for height in (19, 24, 20, 22, 17):
        seen = rows.reader._read(gray, sites, cancel, height=height)
        for role, (text, p), evidence in zip(
            ("id", "date", "amount"), seen, votes, strict=True
        ):
            if p < 0.90 or text not in _ROLES:
                continue
            if _ROLES[text] != role or (evidence and text != evidence[0]):
                return False
            evidence.append(text)
        if all(len(evidence) >= 2 for evidence in votes):
            return True
    return False


def locate(rows, numbers, frame, parts, goal, cancel=lambda: False):
    expected = request(goal)
    if expected is None:
        return "invalid", None
    key, day, cost = expected
    item = rows.locate(frame, parts, key, cancel)
    if item is None:
        return "id", None
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    hit = fields(gray, item)
    if not hit:
        return "id", None
    position, digits = hit
    boxes = cells(gray, position)
    if not 2 <= len(boxes) <= 5:
        return "cells", None
    check(cancel)
    a = [rows.reader._read(gray, boxes, cancel, height=h) for h in (19, 24)]
    b = numbers.read(gray, [digits, *boxes], cancel)
    number = key.split(" ")[1]
    if not any(s == number and p >= 0.65 for s, p in b[0]) or any(
        s != number and p >= 0.76 for s, p in b[0]
    ):
        return "digits", None
    readings = {}
    for i, box in enumerate(boxes):
        votes = [v[i] for v in a]
        value = consensus(votes, b[i + 1])
        if value is None:
            if not all(s.isalpha() and p >= 0.86 for s, p in votes):
                return "incomplete", None
            continue
        role, content = value
        if role in readings:
            return "ambiguous", None
        readings[role] = (content, box)
    if set(readings) != {"date", "amount"}:
        return "missing", None
    if not columns(gray, rows, position, readings, cancel):
        return "headers", None
    date_ok = readings["date"][0] == day
    amount_ok = readings["amount"][0] == cost
    if not (date_ok and amount_ok):
        return ("amount" if date_ok else "date" if amount_ok else "both"), None
    check(cancel)
    h, w = gray.shape
    context = []
    for role in ("date", "amount"):
        l, t, r, b = readings[role][1]
        context.append([l / w, t / h, r / w, b / h])
    return "match", (item, context)


_ROLES = {
    **dict.fromkeys(
        (
            "документ",
            "номер",
            "заявка",
            "счёт",
            "счет",
            "reference",
            "document",
            "number",
            "id",
            "invoice",
        ),
        "id",
    ),
    **dict.fromkeys(("amount", "total", "сумма", "итог"), "amount"),
    **dict.fromkeys(("date", "дата"), "date"),
}


def _separator(gray, row):
    """An actual header rule above this row must span the visible grid."""
    h, w = gray.shape
    left, top, right, bottom = row
    if not (0 < left < right < w and 16 <= top < bottom < h):
        return None
    rules = np.flatnonzero((gray[:top] < 221).sum(1) > 0.82 * w)
    if not len(rules) or rules[-1] < 16:
        return None
    y = int(rules[-1])
    edges = np.flatnonzero((gray[y - 16 : y] < 220).all(0))
    crossings = np.flatnonzero((edges > left + 4) & (edges < right - 4))
    if len(crossings) != 1 or not 0 < crossings[0] < len(edges) - 1:
        return None
    k = int(crossings[0])
    l, c, r = map(int, edges[k - 1 : k + 2])
    if not (l + 3 < left and right < r - 3 and min(c - l, r - c) >= 45):
        return None
    origin = max(0, y - 48)
    breaks = np.flatnonzero((gray[origin:y, [l, c, r]] >= 220).any(1))
    start = origin + (int(breaks[-1]) + 1 if len(breaks) else 0)
    if y - start < 16:
        return None
    # A line through a string of digits is never a separator.
    if np.any(gray[top:bottom, c - 2 : c + 3] < 194):
        return None
    return (l + 2, start, c - 1, y), (c + 2, start, r - 1, y)


def _pair(gray, headers, row, parts):
    """Find two disjoint complete cells and the matching visible headings."""
    h, w = gray.shape
    captions = []
    values = []
    for x, y, r, b in headers:
        labels = {
            part[4]
            for part in parts
            if part[5] >= 0.90
            and x - 3 <= part[0] * w < part[2] * w <= r + 3
            and y <= ((part[1] + part[3]) * h / 2) < b
        }
        if len(labels) != 1 or next(iter(labels)) not in _ROLES:
            return None
        captions.append(next(iter(labels)))
        _, top, _, bottom = row
        ink = gray[top:bottom, x:r] < 178
        cols = np.flatnonzero(ink.any(0))
        if not len(cols):
            return None
        left, right = x + int(cols[0]), x + int(cols[-1]) + 1
        if left < row[0] or right > row[2] or ink[0].any() or ink[-1].any():
            return None
        values.append((left - 2, top, right + 2, bottom))
    roles = [_ROLES[c] for c in captions]
    if set(roles) != {"date", "amount"} or values[0][2] + 5 > values[1][0]:
        return None
    return captions, values


def joined(text):
    return bool(
        re.fullmatch(r"[0-9 -]{13,}", text) and sum(c.isdigit() for c in text) >= 13
    )


def ordered(raw, pair):
    """Digits of the merged first pass must preserve both values in print order."""
    parts = [re.sub("[^0-9]", "", text) for text in pair]
    accepted = ["".join(parts)]
    # The alphanumeric reader lacks currency signs. It can see one extra
    # character only at a currency position verified by both other readers.
    for i, text in enumerate(pair):
        if text.endswith(("€", "$", "₽")):
            with_currency = list(parts)
            with_currency[i] += "?"
            accepted.append("".join(with_currency))
    return any(
        len(raw) == len(key)
        and all(
            a.isalpha() or b == "?" or a == b for a, b in zip(raw, key, strict=True)
        )
        for key in accepted
    )


def separate_columns(frame, parts, rows, numbers, cancel):
    """Reinspect an apparent long number only under two separate named columns.

    Require independent agreement on both headers, both types, and each
    printed digit. No lone numeral or sensitive label can qualify.
    """
    from .watch import private

    hits = [part for part in parts if private([part]) or joined(part[4])]
    if not 1 <= len(hits) <= 24:
        return False
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    header, boxes, names = None, [], []
    seen = set()
    for l, t, r, b, s, _ in hits:
        check(cancel)
        raw = s.replace(" ", "")
        if not (
            14 <= len(raw) <= 18
            and raw.isalnum()
            and sum(c.isalpha() for c in raw) <= 1
        ):
            return False
        row = round(l * w), round(t * h), round(r * w), round(b * h)
        if row in seen:
            return False
        seen.add(row)
        headers = _separator(gray, row)
        if not headers or (header and header != headers):
            return False
        header = headers
        pair = _pair(gray, headers, row, parts)
        if pair is None:
            return False
        captions, values = pair
        names.extend(captions)
        boxes.extend(values)
    reads = rows.reader._read(gray, [*header, *boxes], cancel)
    if any(
        label != s or p < 0.94
        for label, (s, p) in zip(names[:2], reads[:2], strict=True)
    ):
        return False
    nums = []
    for start in range(0, len(boxes), 10):
        nums.extend(numbers.read(gray, boxes[start : start + 10], cancel))
    for j, hit in enumerate(hits):
        raw = hit[4].replace(" ", "")
        if not ordered(raw, [s for s, _ in reads[2 + j * 2 : 4 + j * 2]]):
            return False
    for name, (s, p), views in zip(names, reads[2:], nums, strict=True):
        vote = parse(s)
        if not vote or p < 0.92 or vote[0] != _ROLES[name]:
            return False
        if (
            not all(parse(t) == vote for t, _ in views)
            or max(q for _, q in views) < 0.68
        ):
            return False
    return True
