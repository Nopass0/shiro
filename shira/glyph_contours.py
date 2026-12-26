"""Stroke groups for icon candidates, including detached lines and dot trios."""

from __future__ import annotations

from collections import defaultdict

import cv2


def _triplets(parts):
    # Menus consist of parallel strokes or dots separated by empty space.
    # A large isotropic dilation would also join controls and adjacent text.
    groups = defaultdict(dict)
    for x, y, w, h in parts:
        dot = max(w, h) <= 10 and min(w, h) >= 2 and 0.6 < w / h < 1.67
        bar = 8 <= w <= 34 and 2 <= h <= 5 and w / h >= 2.8
        if not (dot or bar):
            continue
        for vertical in (True, False) if dot else (True,):
            a, b, u, v = (y, x, h, w) if vertical else (x, y, w, h)
            groups[(vertical, bar, b + v // 2)][a + u // 2] = (a, b, u, v)
    for (vertical, _bar, _), rows in groups.items():
        if not 3 <= len(rows) <= 35:
            continue
        centers = sorted(rows)
        for i in range(1, len(centers) - 1):
            a, b, c = centers[i - 1 : i + 2]
            if not 3 <= b - a <= 17 or abs((b - a) - (c - b)) > 1:
                continue
            first, middle, last = rows[a], rows[b], rows[c]
            if max(abs(s[j] - middle[j]) for s in (first, last) for j in (2, 3)) > 1:
                continue
            if i > 1 and abs((a - centers[i - 2]) - (b - a)) <= 1:
                continue
            if i + 2 < len(centers) and abs((centers[i + 2] - c) - (b - a)) <= 1:
                continue
            x, y = first[:2]
            r, d = last[0] + last[2], middle[1] + middle[3]
            if vertical:
                x, y, r, d = y, x, d, r
            yield x - 2, y - 2, r + 2, d + 2


def regions(gray, limit=420):
    """Generate compact single- and multi-stroke crops in priority order."""
    h, w = gray.shape
    edge = cv2.Canny(gray, 38, 96)
    boxes = {}
    pieces = []
    maximum = max(46, min(88, int(max(w, h) * 0.056)))
    for spread in (0, 2, 4):
        if spread:
            src = cv2.dilate(
                edge,
                cv2.getStructuringElement(cv2.MORPH_RECT, (spread + 1, spread + 1)),
            )
        else:
            src = edge
        contours, _ = cv2.findContours(src, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        for c in contours:
            x, y, a, b = cv2.boundingRect(c)
            x += spread // 2
            y += spread // 2
            a -= spread
            b -= spread
            if a < 2 or b < 2 or x < 2 or y < 2 or x + a > w - 2 or y + b > h - 2:
                continue
            if not spread and (a <= 10 and b <= 10 or b <= 5 and a <= 34):
                pieces.append((x, y, a, b))
            if not 6 <= max(a, b) <= maximum or a / b < 0.42 or (a / b > 2.3 and b > 4):
                continue
            key = ((2 * x + a) // 7, (2 * y + b) // 7, a // 6, b // 6)
            priority = min(a, b) + 7 * int(
                y < h * 0.17 or x < w * 0.095 or y > h * 0.88
            )
            if priority >= boxes.get(key, (0,))[0]:
                boxes[key] = (priority, (x - 2, y - 2, x + a + 2, y + b + 2))
    triples = list(_triplets(pieces))[:32]
    result = list(triples)
    for _, box in sorted(boxes.values(), reverse=True)[:limit]:
        x, y, r, b = box
        # A horizontal stroke separated from the other two can look just
        # like a minimize icon. Remove only fragments of detected triples.
        if b - y <= 10 and any(
            l - 1 <= x
            and t - 1 <= y
            and u + 1 >= r
            and v + 1 >= b
            and v - t > 1.5 * (b - y)
            for l, t, u, v in triples
        ):
            continue
        result.append(box)
    return result


def primitives():
    """Draw simple mathematical primitives at several raster scales.

    These are priors for the outline of a candidate, never location rules.
    """
    import numpy as np

    for radius, stroke in ((4, 1), (6, 1), (8, 1), (10, 1), (9, 2), (13, 1), (13, 2)):
        a = 5
        b = a + 2 * radius
        m = a + radius
        side = b + a + 1

        def strokes(*pairs, width=stroke, side=side):
            canvas = np.zeros((side, side), np.uint8)
            for start, end in pairs:
                cv2.line(canvas, start, end, 255, width, cv2.LINE_AA)
            return canvas

        yield "close", strokes(((a, a), (b, b)), ((a, b), (b, a)))
        yield "new", strokes(((m, a), (m, b)), ((a, m), (b, m)))
        yield "minimize", strokes(((a, m), (b, m)))
        yield (
            "maximize",
            cv2.rectangle(strokes(), (a, a), (b, b), 255, stroke, cv2.LINE_AA),
        )
        d = round(radius * 0.75)
        yield "menu", strokes(*[((a, y), (b, y)) for y in (m - d, m, m + d)])
        dots = strokes()
        for x in (a, m, b):
            cv2.circle(dots, (x, m), max(1, radius // 5), 255, -1, cv2.LINE_AA)
        yield "more", dots
        yield "more", dots.T
        arrow = strokes(
            ((a, m - radius // 2), (m, m + radius // 2)),
            ((m, m + radius // 2), (b, m - radius // 2)),
        )
        for turns, label in enumerate(("down", "forward", "up", "back")):
            yield label, np.rot90(arrow, turns)
        q = a + round(radius * 1.36)
        glass = strokes(((q, q), (b, b)), width=stroke + 1)
        center = m - round(radius * 0.33)
        cv2.circle(
            glass, (center, center), round(radius * 0.66), 255, stroke, cv2.LINE_AA
        )
        yield "search", glass
