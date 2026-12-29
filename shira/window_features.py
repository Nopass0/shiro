"""Stateless evidence for referring to a point in a screenshot.

Neither filenames nor the UI automation tree enter these features. The ranker
sees numbers only, including word agreement, never IDs or text embeddings.
"""

from __future__ import annotations

import cv2
import numpy as np

from .read_target import Word
from .window_text import Cue, _unit, marks, ocr_match, shapes


def _small(gray):
    """Recover tiny captions when file icons touch across successive rows.

    Horizontal top- and black-hats isolate bright and dark short strokes.
    Remove tall vertical rules before grouping lines to avoid joining rows.
    """
    h, w = gray.shape
    kernel = np.ones((1, 4), np.uint8)
    ink = cv2.max(
        cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, kernel),
        cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, kernel),
    )
    ink = cv2.compare(ink, 73, cv2.CMP_GE)
    ink = cv2.subtract(
        ink, cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((13, 1), np.uint8))
    )
    merged = cv2.dilate(ink, np.ones((1, 7), np.uint8))
    boxes = []
    for c in cv2.findContours(merged, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
        x, y, a, b = cv2.boundingRect(c)
        length = a - 6
        if not 5 <= b <= 15 or not 0.8 * b <= length <= max(180, 16 * b):
            continue
        left = x + 3
        right = x + a - 3
        full = ink[y : y + b, left:right]
        density = cv2.countNonZero(full) / (length * b)
        if not 0.075 < density < 0.87:
            continue
        box = (max(0, left - 1), max(0, y - 1), min(w, right + 1), min(h, y + b + 1))
        boxes.append(box)
    return boxes


def _novel_boxes(gray, labels, limit=72):
    h, w = gray.shape
    # Pairwise comparison is bounded even on high-contrast noise.
    boxes = _small(gray)[:2048]
    if not boxes:
        return []
    if not labels:
        return boxes[:limit]
    a = np.array([x[:4] for x in labels]) * np.array([w, h, w, h])
    v = np.array(boxes)
    nl, nt, nr, nb = v.T
    l, t, r, b = a.T
    left = np.maximum(nl[:, None], l)
    right = np.minimum(nr[:, None], r)
    top = np.maximum(nt[:, None], t)
    bottom = np.minimum(nb[:, None], b)
    common = np.maximum(0.0, right - left) * np.maximum(0.0, bottom - top)
    duplicate = (
        (common > ((nr - nl) * (nb - nt))[:, None] * 0.62)
        & ((r - l) < 1.5 * (nr - nl)[:, None])
        & ((b - t) < 2 * (nb - nt)[:, None])
    )
    ids = np.where(~duplicate.any(axis=1))[0]
    if len(ids) > limit:
        worth = np.minimum((nr - nl) / (nb - nt), 4.0)
        ids = ids[np.argsort(-worth[ids], kind="stable")[:limit]]
    return [boxes[j] for j in ids]


def small_captions(reader, bgr, labels, cancel=lambda: False):
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    boxes = _novel_boxes(gray, labels)
    values = reader.read_all(gray, boxes, cancel)
    return [
        (x / w, y / h, r / w, b / h, text, p)
        for (x, y, r, b), (text, p) in zip(boxes, values, strict=True)
        if text and p > 0.56
    ]


def field_boxes(bgr):
    """Long parallel edges with two sides, including completely empty inputs.

    The proposals can also be buttons. Their function is learned from context.
    Limit comparisons by vertical ordering and a cap on horizontal rules.
    """
    h, w = bgr.shape[:2]
    if w < 48 or h < 14:
        return []
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    gradient = cv2.morphologyEx(gray, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8))
    edge = cv2.compare(gradient, 20, cv2.CMP_GT)
    horizontal = cv2.morphologyEx(edge, cv2.MORPH_OPEN, np.ones((1, 49), np.uint8))
    blobs, _ = cv2.findContours(horizontal, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    segments = sorted(
        (t + (b - 1) // 2, x, x + a)
        for x, t, a, b in map(cv2.boundingRect, blobs)
        if a >= 49 and b <= 6
    )
    segments = segments[:1400]
    boxes = []
    for i, (t, l, r) in enumerate(segments):
        for j in range(i + 1, len(segments)):
            b, a, c = segments[j]
            height = b - t
            width = r - l
            if height > 64:
                break
            if abs(a - l) > 7 or abs(c - r) > 7 or height < 13 or width < height * 2:
                continue
            if (
                min(
                    np.count_nonzero(edge[t:b, max(0, x - 2) : x + 6].any(axis=1))
                    for x in (l, r - 4)
                )
                < 0.76 * height
            ):
                continue
            boxes.append((l / w, t / h, r / w, b / h))
            break
        if len(boxes) >= 96:
            break
    return boxes


def _lexical(v):
    """Mixed-script fuzzy text and cross-language concept agreement."""
    return 0.58 * v[9] + 0.20 * v[10] + 0.04 * v[2] + 0.09 * (v[15] + v[16])


def _match(units, words):
    rows = np.zeros((len(words), 31), np.float32)
    if not units:
        return rows
    for i, (word, concepts) in enumerate(words):
        if not word.look:
            continue
        variants = [ocr_match(u, word, concepts) for u in units if u[0].look]
        if variants:
            rows[i] = max(variants, key=_lexical)
    return rows


def _glyphs(cue, items):
    # Truncated distributions, not just argmax, can still locate an icon
    # classified as 'other' (text fragments and varied icon art are common).
    def match(wanted, g):
        return sum(wanted.get(k, 0.0) * p for k, p in g.labels)

    return np.array(
        [
            (
                match(cue.icons, g),
                match(cue.weak_icons, g),
                cue.icons.get(g.label, 0.0),
                cue.weak_icons.get(g.label, 0.0),
                g.conf,
                g.salience,
                g.labels[0][1] if g.labels else 0.0,
                sum(
                    p
                    for k, p in g.labels
                    if k in ("checked", "maximize", "circle", "unchecked")
                ),
                sum(p for k, p in g.labels if k in ("down", "expand")),
            )
            for g in items
        ],
        dtype=np.float32,
    ).reshape(-1, 9)


class Frame:
    """Coordinates are normalized boxes and discrete image-pixel centers.

    labels are QuickIndex outputs (l,t,r,b,text,confidence) and items are
    Glyph instances. A frame can serve multiple queries on the *same* pixels.
    """

    def __init__(self, size, labels, items, fields=()):
        self.width, self.height = size
        self.items = items
        self.n = len(labels)
        self.end = self.n + len(items)
        self.count = self.end + len(fields)
        self.boxes = np.asarray(
            [row[:4] for row in labels] + [g.box for g in items] + list(fields),
            dtype=np.float64,
        ).reshape(-1, 4)
        scale = np.asarray((self.width, self.height))
        # Reconstruct integer OCR edges before rounding half-pixel centers.
        # This makes rounded offline boxes agree with live extraction.
        edges = np.rint(self.boxes * np.tile(scale, 2)).astype(np.float32)
        points = np.rint((edges[:, :2] + edges[:, 2:]) * 0.5)
        if items:
            points[self.n : self.end] = [g.point for g in items]
        self.points = np.clip(points, 0, scale - 1).astype(np.int32)
        self.edges = edges
        self.x, self.y = (self.points / scale).astype(np.float32).T
        self.words = []
        self.recognition = np.zeros(self.count, np.float32)
        for i, row in enumerate(labels):
            word = Word.parse(row[4])
            self.words.append((word, marks(word.raw)))
            self.recognition[i] = row[5]

    def source(self, i):
        if i < self.n:
            return "ocr"
        return "glyph" if i < self.end else "field"

    def _neighbors(self, strength):
        """Link visible labels to plausible controls, allowing distant switches.

        Use only a small group of top matching labels, regardless of the number
        of buttons. All distances below are in rendered pixels.
        """
        n = min(len(strength), 8)
        if n == 0:
            return np.zeros((self.count, 6), dtype=np.float32)
        ids = np.argsort(-strength, kind="stable")[:n]
        scores = strength[ids]
        left, top, right, bottom = self.edges[ids].T
        x, y = self.points.astype(np.float32).T
        east = x[:, None] - right
        west = left - x[:, None]
        offset = y[:, None] - (top + bottom) * 0.5
        unit = np.clip(bottom - top, 13, 32)
        row = scores / (1.0 + (offset / (unit * 0.72)) ** 2)
        aligned = (east > 1) | (west > 1)
        after = row * (east > 1)
        before = row * (west > 1)
        close = (
            row
            / (1.0 + ((np.maximum(east, west) - unit * 0.8) / (unit * 1.25)) ** 2)
            * aligned
        )
        short = before / (1.0 + ((west - unit * 0.85) / unit) ** 2)
        far = after * np.clip(east / (unit * 5), 0, 1)
        neighbor = scores / (
            1.0
            + ((np.maximum(east, west) - unit * 0.6) / (unit * 3)) ** 2
            + (offset / (unit * 2)) ** 2
        )
        out = (after, before, close, short, far, neighbor)
        return np.stack([v.max(axis=1) for v in out], axis=1)

    def features(self, cue: Cue):
        count, n, x, y = self.count, self.n, self.x, self.y
        l, t, r, b = self.edges.T
        width, height = np.maximum(1.0, r - l), np.maximum(1.0, b - t)
        ratio = width / height
        rec = self.recognition
        ocr = np.arange(count) < n
        word = np.zeros((count, 31), dtype=np.float32)
        word[:n] = _match(cue.variants, self.words)
        text = _lexical(word.T) * (0.75 + 0.25 * rec)
        support = self._neighbors(text[:n])
        anchor = np.zeros(count, dtype=np.float32)
        if cue.anchor:
            matches = _match((_unit(cue.anchor),), self.words)
            anchor[:n] = _lexical(matches.T) * (0.75 + 0.25 * rec[:n])
        context = self._neighbors(anchor[:n]) if cue.anchor else np.zeros_like(support)
        icons = np.zeros((count, 9), dtype=np.float32)
        icons[n : self.end] = _glyphs(cue, self.items)
        direct, weak = icons[:, :2].T
        a, c, u, d = cue.sides
        top, bottom = (1 - y), y
        location = (a * (1 - x) + c * x + u * top + d * bottom) / max(1, sum(cue.sides))
        check, toggle, dropdown = cue.roles[:3]
        # A small capsule ending a row is different evidence from a text
        # candidate describing what the switch does.
        capsule = (~ocr) / (
            1 + ((ratio - 1.83) / 0.52) ** 2 + ((height - 24) / 12) ** 2
        )
        square = (~ocr) / (1 + ((ratio - 1) / 0.34) ** 2 + ((height - 22) / 11) ** 2)
        neighbors = 0.78 * support[:, 0] + 0.22 * support[:, 4]
        toggle_link = toggle * capsule * neighbors
        check_link = check * square * support[:, 3]
        menu_link = dropdown * icons[:, 8] * support[:, 0]
        mx_text, mx_icon = float(text.max(initial=0)), float(direct.max(initial=0))
        constant = np.broadcast_to(
            np.asarray(
                (
                    cue.quoted,
                    *cue.roles,
                    *cue.sides,
                    bool(cue.anchor),
                    bool(cue.icons),
                    bool(cue.weak_icons),
                    cue.phrase in cue.icons,
                    mx_text,
                    mx_icon,
                    min(1.0, len(cue.phrase) / 12),
                    min(1.0, len(cue.phrase.split()) / 4),
                ),
                dtype=np.float32,
            ),
            (count, 25),
        )
        geometry = np.column_stack(
            (
                ocr,
                rec,
                x,
                y,
                x < 0.15,
                top > 0.82,
                y > 0.9,
                x > 0.9,
                np.minimum(width / 90.0, 1),
                np.minimum(height / 36.0, 1),
                np.minimum(ratio, 1 / ratio),
                capsule,
                square,
                location,
                np.minimum(np.minimum(x, 1 - x), np.minimum(y, 1 - y)) * 2,
            )
        )
        links = np.column_stack(
            (
                text,
                text * 0.5 + direct * 0.5,
                text - mx_text,
                direct - mx_icon,
                text * location,
                direct * location,
                anchor,
                toggle_link,
                check_link,
                menu_link,
                support[:, 2] * direct,
                context[:, 2] * direct,
                context[:, 2] * text,
                support[:, 5] * weak,
            )
        )
        # Suppress nearby false switches. The best matching label should
        # explain the switch even if another line is a few pixels closer.
        match = np.clip((text[:n] - max(0.24, 0.86 * mx_text)) / 0.14, 0.0, 1.0)
        near = self._neighbors(match)
        aligned = (~ocr) * np.minimum(1.0, support[:, 0] + context[:, 0])
        check_east = square * aligned * check
        almost = np.maximum(direct, weak)
        aim = direct * icons[:, 4]
        local = context[:, 5]
        # A control can be referred to by its neighbouring icon rather than text.
        if cue.anchor:
            nearby = shapes(cue.anchor)
            known = (
                [
                    (i + n, sum(nearby.get(k, 0.0) * p for k, p in g.labels))
                    for i, g in enumerate(self.items)
                ]
                if nearby
                else []
            )
        else:
            known = []
        icon_context = np.zeros(count, np.float32)
        if known:
            ids = np.asarray([v[0] for v in known], dtype=int)
            score = np.asarray([v[1] for v in known], dtype=np.float32)
            choose = np.argsort(-score, kind="stable")[:5]
            dxy = self.points[:, None, :] - self.points[ids[choose]]
            dx, dy = dxy.astype(np.float32).transpose(2, 0, 1)
            icon_context = (
                (score[choose] * (np.abs(dx) > 5))
                / (1 + (dx / 100) ** 2 + (dy / 32) ** 2)
            ).max(axis=1)
        context_link = np.maximum(local, icon_context)
        extra = np.column_stack(
            (
                check_east,
                almost,
                aim,
                toggle * near[:, 0] * capsule,
                toggle * near[:, 4],
                check * near[:, 3],
                check * near[:, 0],
                near[:, 0] * direct,
                near[:, 1] * direct,
                context_link * direct,
                context_link * weak,
                context_link * text,
                context_link * cue.roles[11],
                icon_context,
                icon_context * direct,
                np.maximum(direct, text) * location,
            )
        )
        controls = np.zeros((count, 8), np.float32)
        if count > self.end:
            mask = np.arange(count) >= self.end
            controls[:, 0] = mask
            controls[:, 1] = mask * cue.roles[3]
            controls[:, 2] = mask * support[:, 0]
            controls[:, 3] = mask * context[:, 0]
            controls[:, 4] = mask * (width > 110)
            controls[:, 5] = mask * near[:, 0]
            controls[:, 6] = (
                mask * cue.roles[3] * np.maximum(support[:, 0], context[:, 0])
            )
            controls[:, 7] = mask * cue.roles[3] * text.max(initial=0)
        return np.column_stack(
            (word, icons, geometry, support, context, links, constant, extra, controls)
        ).astype(np.float32, copy=False)
