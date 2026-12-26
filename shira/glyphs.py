"""CPU-only, passive icon candidates and shape matching from BGR pixels."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

from .glyph_contours import primitives, regions
from .glyph_vocab import INDEX, NAMES, SYNONYMS
from .language import SIDE, clean
from .ocr import session


def ink(gray, *, trim=False):
    """Fit the visible strokes, keeping proportions and normalizing polarity."""
    h, w = gray.shape
    if trim and min(w, h) >= 15:
        # A window rectangle can include a border, adjacent controls, or a
        # focus ring. This optional inner view is never the only observation.
        m = max(1, min(h, w) // 9)
        gray = gray[m:-m, m:-m]
    edge = np.concatenate((gray[0], gray[-1], gray[:, 0], gray[:, -1]))
    mid = len(edge) // 2
    edge.partition(mid)
    mag = cv2.absdiff(gray, int(edge[mid]))
    peak = int(cv2.minMaxLoc(mag)[1])
    tile = np.zeros((32, 32), np.uint8)
    if peak < 10:
        return tile
    _, mask = cv2.threshold(mag, max(7, 0.31 * peak), 255, cv2.THRESH_BINARY)
    x, y, w, h = cv2.boundingRect(mask)
    if w * h == 0:
        return tile
    a, b = [max(1, round(n * 26 / max(w, h))) for n in (w, h)]
    l, t = (32 - a) // 2, (32 - b) // 2
    tile[t : t + b, l : l + a] = cv2.convertScaleAbs(
        cv2.resize(mag[y : y + h, x : x + w], (a, b)), alpha=255 / peak
    )
    return tile


@dataclass(frozen=True, eq=False, slots=True)
class Glyph:
    """A point and a normalized box around the observed strokes, not a hitbox.

    conf is the combined, uncalibrated top-class score (0 for 'other').
    labels holds the strongest alternatives excluding 'other', with their
    class scores, without renormalizing the truncated list. The embedding is normalized and independent of text.
    """

    box: tuple[float, float, float, float]
    point: tuple[int, int]
    label: str
    conf: float
    labels: tuple[tuple[str, float], ...]
    descriptor: np.ndarray = field(repr=False)
    salience: float

    def similarity(self, other: Glyph) -> float:
        return max(0.0, min(1.0, float(self.descriptor @ other.descriptor)))


def _gray(bgr):
    if (
        not isinstance(bgr, np.ndarray)
        or bgr.ndim != 3
        or bgr.shape[-1] != 3
        or bgr.dtype != np.uint8
        or min(bgr.shape[:2]) < 1
    ):
        raise ValueError("Expected non-empty uint8 BGR pixels")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)


def _color_plane(bgr):
    # Chroma can remain visible when a glyph and its background have the
    # same luminance. Use the largest per-pixel channel difference.
    b, g, r = cv2.split(bgr)
    return cv2.subtract(cv2.max(cv2.max(b, g), r), cv2.min(cv2.min(b, g), r))


def _color_regions(plane):
    h, w = plane.shape
    _, mask = cv2.threshold(plane, 44, 255, cv2.THRESH_BINARY)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    blobs, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    boxes = []
    for c in blobs:
        x, y, a, b = cv2.boundingRect(c)
        if (
            min(a, b) < 2
            or max(a, b) > 88
            or not (0.42 < a / b < 2.4 or 7 <= a <= 31 and b <= 4)
        ):
            continue
        boxes.append(
            (
                min(a, b),
                (max(0, x - 2), max(0, y - 2), min(w, x + a + 2), min(h, y + b + 2)),
            )
        )
    return [box for _, box in sorted(boxes, reverse=True)[:128]]


def _boxes(gray, plane):
    # Suppress near-identical contour fragments before running the network.
    # Preserve nested scales, e.g. a close mark in a highlighted square.
    seen = set()
    boxes = []
    # Save room for low-luma chromatic controls before limiting busy pages.
    contour = regions(gray, limit=420)
    groups = _color_regions(plane)
    for box in contour[:196] + groups + contour[196:]:
        x, y, r, b = box
        key = ((x + r) // 10, (y + b) // 10, (r - x) // 12, (b - y) // 12)
        if key not in seen:
            boxes.append(box)
            seen.add(key)
            if len(boxes) >= 320:
                break
    return boxes


def _normalize(vectors):
    lengths = np.linalg.norm(vectors, axis=1, keepdims=True)
    return vectors / np.maximum(1e-6, lengths)


def _bitmap(x):
    bitmap = (
        x[:, 0, ::2, ::2]
        + x[:, 0, 1::2, ::2]
        + x[:, 0, ::2, 1::2]
        + x[:, 0, 1::2, 1::2]
    ).reshape(len(x), -1)
    empty = bitmap.max(axis=1) < 0.02
    bitmap -= bitmap.mean(axis=1, keepdims=True)
    return _normalize(bitmap), empty


@lru_cache(maxsize=1)
def _priors():
    labels, tiles = zip(*primitives(), strict=True)
    images = np.stack([ink(t) for t in tiles]).astype(np.float32)[:, None] / 255.0
    return np.asarray([INDEX[k] for k in labels]), _bitmap(images)[0]


def _evidence(p, bitmap):
    # Margins and antialiasing can turn small hollow squares or detached dots
    # into unfamiliar CNN inputs. Use pixel agreement only for close matches.
    ids, templates = _priors()
    similarities = np.einsum("nd,md->nm", bitmap, templates)
    best = similarities.argmax(axis=1)
    rows = np.arange(len(p))
    s = similarities[rows, best]
    blend = np.clip((s - 0.795) * 4.2, 0.0, 0.68)
    # Geometric similarity can decide a tie but should not independently put
    # a crop over the old high-confidence threshold. Preserve higher scores
    # already supported by the network itself.
    original = p[rows, ids[best]]
    ceiling = np.maximum(0.0, 0.78 - original) / np.maximum(1.0e-6, 1.0 - original)
    blend = np.minimum(blend, ceiling)
    p *= 1.0 - blend[:, None]
    p[rows, ids[best]] += blend


def _describe_pixels(net, tiles):
    # Repeated toolbars and repeated letters often produce identical tiles.
    # This table lives only for the current call and never retains user pixels.
    unique = {}
    ordered = []
    back = []
    for tile in tiles:
        idx = unique.setdefault(tile.tobytes(), len(unique))
        if idx == len(ordered):
            ordered.append(tile)
        back.append(idx)
    x = np.stack(ordered).astype(np.float32)[:, None] * (1 / 255)
    logits = []
    embeddings = []
    for i in range(0, len(x), 96):
        p, z = net.run(None, {"pixels": x[i : i + 96]})
        logits.append(p)
        embeddings.append(z)
    p = np.concatenate(logits)
    p = np.exp(p - p.max(axis=1, keepdims=True))
    p /= p.sum(axis=1, keepdims=True)
    # A centered, pooled bitmap helps distinguish related but visibly
    # different drawings. Keep the neural and shape terms separately bounded.
    bitmap, empty = _bitmap(x)
    _evidence(p, bitmap)
    desc = np.concatenate(
        (0.8 * _normalize(np.concatenate(embeddings)), 0.6 * bitmap), axis=1
    )
    desc[empty] = 0.0
    p[empty] = 0.0
    p[empty, 0] = 1.0
    desc = desc[back]
    desc.setflags(write=False)
    return p[back], desc


def _tile(gray, plane, box, trim=False):
    x, y, r, b = box
    patch = gray[y:b, x:r]
    # The crop-local fallback preserves slightly darker or lighter strokes on
    # flat colored buttons without disturbing ordinary grayscale text.
    if plane is not None:
        lo, hi, _, _ = cv2.minMaxLoc(patch)
        chroma = plane[y:b, x:r]
        low, high, _, _ = cv2.minMaxLoc(chroma)
        if high - low > max(20, 1.5 * (hi - lo)):
            patch = chroma
    return ink(patch, trim=trim)


def _glyphs(boxes, shape, predictions, vectors):
    h, w = shape
    order = np.argpartition(-predictions[:, 1:], 6, axis=1)[:, :7] + 1
    scores = np.take_along_axis(predictions, order, axis=1)
    best = np.take_along_axis(order, np.argsort(-scores, axis=1), axis=1)
    result = []
    for (x, y, r, b), p, desc, ids in zip(
        boxes, predictions, vectors, best, strict=True
    ):
        labels = tuple((NAMES[j], float(p[j])) for j in ids)
        label, score = labels[0]
        if p[0] >= score:
            label, score = "other", 0.0
        xc, yc = round((x + r) / 2), round((y + b) / 2)
        box = (x / w, y / h, r / w, b / h)
        # Larger, compact symbols in typical tool areas make better fallback
        # candidates than contours of individual letters or dividers.
        edge = int(yc < 0.19 * h or yc > 0.89 * h or xc < 0.10 * w)
        size = min(1.0, min(r - x, b - y) / 29)
        attention = 0.72 * score + 0.13 * labels[0][1] + 0.10 * size + 0.05 * edge
        result.append(
            Glyph(
                box,
                (min(w - 1, xc), min(h - 1, yc)),
                label,
                score,
                labels,
                desc,
                attention,
            )
        )
    return result


def _deduplicate(items, limit):
    chosen = []
    occupied = {}
    for item in sorted(items, key=lambda g: g.salience, reverse=True):
        x, y = item.point
        cx, cy = x // 7, y // 7
        if any(
            abs(x - u) < 6 and abs(y - v) < 6
            for a in (cx - 1, cx, cx + 1)
            for b in (cy - 1, cy, cy + 1)
            for u, v in occupied.get((a, b), ())
        ):
            continue
        chosen.append(item)
        occupied.setdefault((cx, cy), []).append((x, y))
        if len(chosen) >= limit:
            break
    return chosen


# Closely related drawings are evidence for a phrase, not an exact match.
_RELATED = {
    "new tab": ("new",),
    "new": ("new tab", "zoom in"),
    "new file": ("new", "document"),
    "new folder": ("folder", "new"),
    "menu": ("more", "apps"),
    "more": ("menu", "down"),
    "maximize": ("restore", "fullscreen"),
    "restore": ("maximize",),
    "minimize": ("zoom out",),
    "fullscreen": ("maximize", "expand"),
    "close": ("cancel",),
    "cancel": ("close",),
    "volume": ("mute",),
    "mute": ("volume",),
    "exit fullscreen": ("restore", "fullscreen"),
    "zoom in": ("new", "search"),
    "zoom out": ("minimize", "search"),
    "back": ("previous track", "undo"),
    "forward": ("next track", "redo"),
    "up": ("collapse",),
    "down": ("expand",),
    "notification": ("comment", "chat"),
    "chat": ("comment", "mail"),
    "help": ("info",),
    "start": ("apps", "menu"),
    "desktop": ("task view",),
    "settings": ("tools",),
    "like": ("heart",),
    "history": ("reload",),
    "favorites": ("heart",),
    "delete": ("recycle",),
    "profile": ("people",),
    "share": ("export", "open"),
    "open": ("folder",),
    "search": ("zoom in", "zoom out"),
    "network": ("globe",),
}


def _intent(query):
    words = clean(query).split()
    weights = {}
    i = 0
    while i < len(words):
        for n in range(min(5, len(words) - i), 0, -1):
            name = SYNONYMS.get(" ".join(words[i : i + n]))
            if not name or name == "other":
                continue
            weight = (
                0.2
                if name in {"open", "select", "enter"} and n == 1 and len(words) > 1
                else 1.0 + 0.16 * (n - 1)
            )
            if name == "new" and len(words) > 1:
                weight *= 0.72
            weights[name] = max(weight, weights.get(name, 0))
            i += n
            break
        else:
            i += 1
    if weights:
        unit = max(weights.values())
        weights = {k: v / unit for k, v in weights.items()}
        for k, v in list(weights.items()):
            for near in _RELATED.get(k, ()):
                weights[near] = max(
                    weights.get(near, 0), v * (0.93 if k == "new tab" else 0.45)
                )
    sides = {side for side, forms in SIDE.items() if set(words).intersection(forms)}
    if set(words).intersection({"arrow", "arrows", "стрелка", "стрелку"}):
        sides.clear()
    return weights, sides


class Glyphs:
    """Local, CPU-only candidates. Ranking is advisory, never an action."""

    def __init__(self, models):
        self.net = session(Path(models) / "glyphs.onnx", threads=1)
        meta = self.net.get_modelmeta().custom_metadata_map
        if tuple(json.loads(meta.get("labels", "[]"))) != NAMES:
            raise ValueError("Incompatible glyph vocabulary")

    def __call__(self, bgr, limit=180):
        gray = _gray(bgr)
        if limit <= 0 or min(gray.shape) < 6:
            return []
        plane = _color_plane(bgr)
        boxes = _boxes(gray, plane)
        if not boxes:
            return []
        tiles = [_tile(gray, plane, b) for b in boxes]
        p, desc = _describe_pixels(self.net, tiles)
        return _deduplicate(_glyphs(boxes, gray.shape, p, desc), limit)

    def describe(self, bgr, boxes_px):
        """Describe explicit (x0, y0, x1, y1) pixel rectangles in input order."""
        gray = _gray(bgr)
        h, w = gray.shape
        boxes = []
        for raw in boxes_px:
            x, y, r, b = (round(float(v)) for v in raw)
            if not 0 <= x < r <= w or not 0 <= y < b <= h:
                raise ValueError("Invalid pixel rectangle")
            boxes.append((x, y, r, b))
        if not boxes:
            return []
        plane = _color_plane(bgr)
        tiles = [_tile(gray, plane, box) for box in boxes]
        ids = [i for i, (x, y, r, b) in enumerate(boxes) if min(r - x, b - y) >= 15]
        tiles.extend(_tile(gray, plane, boxes[i], True) for i in ids)
        p, desc = _describe_pixels(self.net, tiles)
        keep = np.arange(len(boxes))
        for j, i in enumerate(ids, len(boxes)):
            if p[j, 1:].max() > p[i, 1:].max() + 0.08:
                keep[i] = j
        selected = desc[keep]
        selected.setflags(write=False)
        return _glyphs(boxes, gray.shape, p[keep], selected)

    @staticmethod
    def rank(query, items):
        """Return descending (score, glyph) pairs, without mutating candidates."""
        wanted, sides = _intent(query)
        scores = []
        for item in items:
            a, b, r, t = item.box
            x, y = (a + r) / 2, (b + t) / 2
            location = {"left": 1.0 - x, "right": x, "top": 1.0 - y, "bottom": y}
            match = sum(wanted.get(label, 0.0) * p for label, p in item.labels)
            prior = sum(location[side] for side in sides) / max(1, len(sides))
            value = 0.86 * match + 0.07 * item.salience + 0.07 * prior
            scores.append((value, item))
        return sorted(scores, key=lambda x: x[0], reverse=True)
