"""Auxiliary point suggestions for blank edits and directional toolbar icons.

The caller supplies pixels. This module cannot capture a window, read its
controls, issue an input event or invoke a system command.
"""

from __future__ import annotations

import hashlib
import time
from pathlib import Path

import cv2
import numpy as np

from .quick_ocr import check
from .window_features import Frame, _match, field_boxes, small_captions
from .window_point import Hint, WindowPoint
from .window_text import Cue

DIRECTIONS = ("back", "forward", "up")
SIDE = 12
WIDTH = 16
FORMAT = 1


def route(cue):
    """Explicit edit or direction requests only. Pass all else to WindowPoint."""
    if cue.tokens & {
        "field",
        "input",
        "textbox",
        "поле",
        "ввода",
    } or (
        cue.tokens & {"строку", "строка", "entry"}
        and cue.tokens & {"курсор", "текст", "text", "введите", "ввод", "ввода", "edit"}
    ):
        return "field"
    if cue.quoted or cue.anchor:
        return None
    for direction in DIRECTIONS:
        if cue.icons.get(direction, 0) == 1.0 and (
            cue.phrase
            in {direction, "go " + direction, "go up one level", "уровень up"}
            or cue.tokens & {"arrow", "стрелка", "стрелку", "стрелке"}
        ):
            return direction
    return None


def field_features(frame, gray, cue):
    """Map a read-only caption to a plausible input on its right or below.

    Features describe a local pair. They never use absolute panel position,
    control IDs, traversal order, field names or direct text embeddings.
    """
    labels = frame.n
    fields = frame.count - frame.end
    features = np.zeros((fields, WIDTH), np.float32)
    if fields == 0 or labels == 0:
        return features
    a, t, b, u = frame.edges[:labels].T
    l, y, r, z = frame.edges[frame.end :].T
    w, h = r - l, z - y
    lex = _match(cue.variants, frame.words)
    sim = 0.74 * lex[:, 9] + 0.26 * lex[:, 10]
    identity = np.maximum(lex[:, 2], lex[:, 3])
    concept = np.minimum(lex[:, 15], lex[:, 16])
    # Normalize by field height, not by screen resolution.
    norm = h[:, None]
    gap = (l[:, None] - b) / norm
    row_offset = np.abs(((y + z)[:, None] - (t + u)) * 0.5) / norm
    left_offset = np.abs(l[:, None] - a) / norm
    above_gap = (y[:, None] - u) / norm
    row = np.exp(
        -4 * row_offset**2 - np.maximum(gap, 0) / 12 - 12 * np.maximum(-gap - 0.25, 0)
    )
    above = np.exp(
        -0.7 * left_offset
        - np.maximum(above_gap, 0) / 1.8
        - 10 * np.maximum(-above_gap - 0.2, 0)
    )
    relation = np.maximum(row, above)
    score = (np.maximum(sim, concept * 0.9) + 0.12 * identity) * relation
    j = score.argmax(axis=1)
    idx = (np.arange(fields), j)
    features[:, :13] = np.column_stack(
        (
            score[idx],
            relation[idx],
            row[idx],
            above[idx],
            identity[j],
            sim[j],
            concept[j],
            lex[j, 11],
            lex[j, 12],
            frame.recognition[j],
            np.minimum(1, w / (h * 8)),
            np.minimum(1, h / 30),
            np.minimum(1, w / 240),
        )
    )
    for i, (x0, y0, x1, y1) in enumerate(frame.edges[frame.end :].astype(int)):
        patch = gray[y0 + 3 : y1 - 2, x0 + 4 : x1 - 5]
        if patch.size:
            features[i, 13:] = (
                patch.mean() / 255,
                min(1, patch.std() / 30),
                np.mean(patch >= 248),
            )
    return features


def edit_boxes(bgr):
    """Pair clipped three-dimensional Edit borders with a flat blank interior.

    In the classic Windows theme the bottom and right edges may have almost
    no contrast. Require both dark top and left rules before adding a second
    proposal. Deduplicate against the ordinary four-sided detector.
    """
    boxes = field_boxes(bgr)
    height, width = bgr.shape[:2]
    if len(boxes) >= 96 or min(height, width) < 13:
        return boxes
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    white = cv2.compare(gray, 248, cv2.CMP_GE)
    white = cv2.morphologyEx(white, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    contours = cv2.findContours(white, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)[0]
    for c in contours:
        x, y, w, h = cv2.boundingRect(c)
        if (
            x < 2
            or y < 2
            or not 11 <= h <= 60
            or w < max(48, 2 * h)
            or cv2.contourArea(c) < 0.91 * (w - 1) * (h - 1)
        ):
            continue
        if not (
            np.mean(gray[y - 2 : y, x : x + w].min(axis=0) < 190) > 0.8
            and np.mean(gray[y : y + h, x - 2 : x].min(axis=1) < 190) > 0.8
        ):
            continue
        cx, cy = (x + w / 2) / width, (y + h / 2) / height
        if any(l <= cx < r and t <= cy < b for l, t, r, b in boxes):
            continue
        boxes.append(
            ((x - 2) / width, (y - 2) / height, (x + w) / width, (y + h) / height)
        )
        if len(boxes) >= 96:
            break
    return boxes


def symbols(bgr):
    """Compact silhouettes of isolated toolbar-sized foreground components."""
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    blue, green, red = cv2.split(bgr)
    chroma = cv2.max(blue, cv2.max(green, red)) - cv2.min(blue, cv2.min(green, red))
    masks = (
        cv2.compare(chroma, 24, cv2.CMP_GT),
        cv2.compare(gray, 216, cv2.CMP_LT),
        cv2.compare(gray, 54, cv2.CMP_GT),
    )
    boxes = []
    rows = []
    for mask in masks:
        contours = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)[0]
        for c in contours:
            x, y, w, h = cv2.boundingRect(c)
            if not (10 <= w <= 39 and 10 <= h <= 39 and 0.67 <= w / h <= 1.5):
                continue
            if not 0.10 * w * h < cv2.contourArea(c) < 0.84 * w * h:
                continue
            if any(
                abs((x + x + w) - (l + r)) < 5 and abs((y + y + h) - (t + b)) < 5
                for l, t, r, b in boxes
            ):
                continue
            boxes.append((x, y, x + w, y + h))
            tile = mask[y : y + h, x : x + w]
            rows.append(cv2.resize(tile, (SIDE, SIDE), interpolation=cv2.INTER_AREA))
            if len(boxes) >= 160:
                break
        if len(boxes) >= 160:
            break
    x = np.asarray(rows, np.float32).reshape(-1, SIDE * SIDE) / 255
    return np.asarray(boxes, np.int32).reshape(-1, 4), x


def softmax(z, axis=-1):
    p = np.exp(z - z.max(axis=axis, keepdims=True))
    return p / p.sum(axis=axis, keepdims=True)


class ControlScorer:
    def __init__(self, path):
        shapes = {
            "fw": (WIDTH, 20),
            "fb": (20,),
            "fh": (20,),
            "aw": (SIDE * SIDE, 20),
            "ab": (20,),
            "ah": (20, 4),
            "ac": (4,),
        }
        with np.load(path, allow_pickle=False) as data:
            if int(data["version"]) != FORMAT:
                raise ValueError("Unrecognized control format")
            for name, shape in shapes.items():
                v = data[name]
                if (
                    v.shape != shape
                    or v.dtype != np.float32
                    or not np.isfinite(v).all()
                ):
                    raise ValueError("Incompatible control weights")
                setattr(self, name, v)

    def field(self, frame, gray, cue):
        x = field_features(frame, gray, cue)
        if not len(x) or not frame.n:
            return None
        hidden = x @ self.fw + self.fb
        z = (hidden / (1 + np.exp(-np.clip(hidden, -60, 60)))) @ self.fh
        # The virtual zero-logit candidate expresses "no matching field".
        p = softmax(np.append(z, np.float32(0)))[:-1]
        i = int(p.argmax())
        confidence = float(p[i])
        if x[i, 1] < 0.40 or max(x[i, 5:7]) < 0.72:
            confidence = 0.0
        index = i + frame.end
        return Hint(
            tuple(map(int, frame.points[index])),
            tuple(map(float, frame.boxes[index])),
            confidence,
            "control-field",
        )

    def arrow(self, bgr, direction):
        boxes, x = symbols(bgr)
        if not len(boxes):
            return None
        hidden = x @ self.aw + self.ab
        z = (hidden / (1 + np.exp(-np.clip(hidden, -60, 60)))) @ self.ah + self.ac
        p = softmax(z)[:, DIRECTIONS.index(direction)]
        i = int(p.argmax())
        h, w = bgr.shape[:2]
        l, t, r, b = map(int, boxes[i])
        # A cyan interior and its black outline can yield two contours of
        # the same arrow. Only a spatially distinct one creates ambiguity.
        centers = (boxes[:, :2] + boxes[:, 2:]) * 0.5
        same = (np.abs(centers - centers[i]) < np.array([r - l, b - t]) * 0.52).all(
            axis=1
        )
        confidence = float(p[i]) if not np.any((p >= 0.70) & ~same) else 0.0
        return Hint(
            ((l + r) // 2, (t + b) // 2),
            (l / w, t / h, r / w, b / h),
            confidence,
            "control-arrow",
        )


class WindowControl:
    """Opt-in extension of WindowPoint. Use one instance per serialized stream."""

    def __init__(self, models="models", *, base=None):
        self.base = base if base is not None else WindowPoint(models)
        self.scorer = ControlScorer(Path(models) / "window_control.npz")
        self._cache = None

    def clear(self):
        self._cache = None
        self.base.clear()

    def _edits(self, bgr, cancel):
        """Avoid the separate dense glyph pass for typed-field requests."""
        size = (bgr.shape[1], bgr.shape[0])
        sig = (size, hashlib.sha256(bgr).digest()) if self.base.ttl else None
        if self._cache is not None and self._cache[1] == sig:
            return self._cache[2]
        labels = self.base.reader(bgr, cancel)
        check(cancel)
        labels += small_captions(self.base.reader.reader, bgr, labels, cancel)
        check(cancel)
        index = Frame(size, labels, [], edit_boxes(bgr))
        if self.base.ttl:
            self._cache = (time.monotonic(), sig, index)
        return index

    def suggest(self, bgr, query, *, threshold=None, cancel=lambda: False):
        if threshold is None:
            threshold = self.base.scorer.threshold
        if not 0 <= threshold <= 1:
            raise ValueError("Threshold must lie in [0,1]")
        if (
            not isinstance(bgr, np.ndarray)
            or bgr.dtype != np.uint8
            or bgr.ndim != 3
            or bgr.shape[2] != 3
            or min(bgr.shape[:2]) < 1
        ):
            raise ValueError("Expected non-empty uint8 BGR pixels")
        try:
            check(cancel)
            if (
                self._cache is not None
                and time.monotonic() - self._cache[0] >= self.base.ttl
            ):
                self.clear()
            cue = Cue.parse(query)
            kind = route(cue)
            if kind is None:
                return self.base.suggest(bgr, query, threshold=threshold, cancel=cancel)
            if kind == "field":
                frame = self._edits(np.ascontiguousarray(bgr), cancel)
                check(cancel)
                result = self.scorer.field(
                    frame, cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), cue
                )
            else:
                result = self.scorer.arrow(bgr, kind)
            check(cancel)
            return result if result and result.confidence >= threshold else None
        except Exception:
            self.clear()
            raise
        finally:
            if not self.base.ttl:
                self.clear()
