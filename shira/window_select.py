"""Local, image-only hints for a named checkbox, radio or dropdown arrow.

A small learned glyph reader differentiates the requested controls from one
another and from letters. OCR ties a visible caption on the correct row to
each glyph. No screen capture, input device or language model is needed.
"""

from __future__ import annotations

import time
from pathlib import Path

import cv2
import numpy as np

from .quick_ocr import check
from .window_control import WindowControl, softmax
from .window_features import _match
from .window_point import Hint
from .window_text import QUOTED, Cue, _unit, translate

SIDE = 12
WIDTH = SIDE * SIDE + 4
HIDDEN = 24
FORMAT = 1
ROLES = ("select", "check", "radio")
MAX_COMPONENTS = 1500


def role(cue, query):
    # Discard quoted filenames or captions before testing command words.
    tokens = Cue.parse(QUOTED.sub(" ", query)).tokens if cue.quoted else cue.tokens
    if tokens & {"field", "input", "поле", "файл", "file", "textbox"}:
        return None
    dropdown = bool(
        tokens & {"dropdown", "combobox", "выпадающий", "раскрывающийся"}
        or {"drop", "down"} <= tokens
        or tokens & {"списка", "список"}
        and tokens
        & {
            "стрелку",
            "стрелка",
            "стрелке",
            "раскрой",
            "раскрыть",
            "разверни",
        }
    )
    checkbox = bool(
        tokens & {"checkbox", "галочку", "флажок", "чекбокс", "галочка", "флажка"}
        or {"check", "box"} <= tokens
    )
    radio = bool(
        tokens & {"переключатель", "радиокнопка", "радиокнопку"}
        or {"radio", "button"} <= tokens
    )
    kinds = [kind for kind, active in zip(ROLES, (dropdown, checkbox, radio)) if active]
    return kinds[0] if len(kinds) == 1 else None


def variants(cue):
    name = cue.primary
    if not cue.quoted:
        name = name.replace("drop down", "dropdown")
        name = " ".join(
            token
            for token in name.split()
            if token
            not in {
                "radio",
                "button",
                "dropdown",
                "drop",
                "combobox",
                "arrow",
                "checkbox",
                "check",
                "box",
                "раскрой",
                "разверни",
                "раскрыть",
                "стрелку",
                "стрелка",
                "список",
                "списка",
                "выпадающий",
                "раскрывающийся",
                "чекбокс",
                "радиокнопка",
                "радиокнопку",
                "переключатель",
                "галочку",
                "галочка",
                "флажок",
                "флажка",
            }
        )
    return tuple(_unit(s) for s in dict.fromkeys((name, translate(name))) if s)


def components(gray):
    """Sample isolated marks and glyphs including several pixels of context."""
    if gray[::16, ::16].mean() < 120.0:
        gray = 255 - gray
    dark = cv2.compare(gray, 210, cv2.CMP_LT)
    _, _, stats, _ = cv2.connectedComponentsWithStats(dark)
    stats = stats[1:]
    x, y, w, h, a = stats.T
    keep = (
        (w >= 4)
        & (h >= 2)
        & (w <= 30)
        & (h <= 27)
        & (w >= h * 0.72)
        & (w <= h * 3)
        & (a >= 7)
        & (a <= 0.91 * w * h)
        & (a >= 0.105 * w * h)
    )
    boxes = stats[keep][:MAX_COMPONENTS]
    if not len(boxes):
        return np.empty((0, 4), np.int32), np.empty((0, WIDTH), np.float32)
    x, y, w, h, a = boxes.astype(np.float32).T
    cx = x + 0.5 * (w - 1)
    cy = y + 0.5 * (h - 1)
    side = np.maximum(w, h) * 1.35
    # A single remap samples all patches. Fewer tiny arrays reach Python.
    unit = (np.arange(SIDE, dtype=np.float32) + 0.5) / SIDE - 0.5
    xi = cx[:, None] + side[:, None] * unit
    yi = cy[:, None] + side[:, None] * unit
    xx = np.repeat(xi, SIDE, axis=0)
    yy = np.repeat(yi.reshape(-1, 1), SIDE, axis=1)
    patch = cv2.remap(gray, xx, yy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    ink = (245 - patch.reshape(len(boxes), -1).astype(np.float32)) / 245
    x = np.column_stack((ink, h / w, a / (w * h), w / 16, h / 16))
    return boxes[:, :4], x


class SelectScorer:
    def __init__(self, path):
        shapes = {
            "weight": (WIDTH, HIDDEN),
            "bias": (HIDDEN,),
            "head": (HIDDEN, 4),
            "offset": (4,),
        }
        with np.load(path, allow_pickle=False) as arrays:
            if int(arrays["version"]) != FORMAT:
                raise ValueError("Unrecognized choice model")
            for key, shape in shapes.items():
                a = arrays[key]
                if (
                    a.shape != shape
                    or a.dtype != np.float32
                    or not np.isfinite(a).all()
                ):
                    raise ValueError("Incompatible choice weights")
                setattr(self, key, a)

    def glyphs(self, gray):
        boxes, x = components(gray)
        h = x @ self.weight + self.bias
        z = (h / (1 + np.exp(-np.clip(h, -60, 60)))) @ self.head + self.offset
        p = softmax(z)[:, :3]
        keep = p.max(axis=1) >= 0.3
        return boxes[keep].astype(np.float32), p[keep]


def score(frame, glyphs, cue, kind):
    boxes, p = glyphs
    channel = p[:, ROLES.index(kind)]
    keep = channel >= 0.3
    units = variants(cue)
    if not units or not np.any(keep) or not frame.n:
        return None
    x, y, w, h = boxes[keep].T
    cx, cy = x + w / 2, y + h / 2
    left, top, right, bottom = frame.edges[: frame.n].T
    overlap = _match(units, frame.words)
    identity = np.maximum(overlap[:, 2], overlap[:, 3])
    lexical = 0.73 * overlap[:, 9] + 0.27 * overlap[:, 10]
    lexical = np.maximum(lexical, np.minimum(overlap[:, 15], overlap[:, 16]) * 0.90)
    # Short numbers must have been read, not inferred from their neighbours.
    digits = units[0][0].digit
    if digits:
        lexical *= np.array([word.digit == digits for word, _ in frame.words])
    row_height = np.maximum(
        bottom - top, (1.45 * w if kind == "select" else h)[:, None]
    )
    dy = np.abs(cy[:, None] - (top + bottom) * 0.5) / np.maximum(row_height, 1)
    if kind == "select":
        # Label can be far left of the dropdown. Never match a caption on a
        # different row even when the correct one has no arrow.
        gap = (x[:, None] - right) / row_height
        valid = (gap >= -0.1) & (gap <= 60)
        distance = np.maximum(gap, 0) / 160
    else:
        # A box or tick is often merged with the first character by OCR.
        gap = (left - x[:, None]) / np.maximum(w[:, None], 1)
        valid = (gap >= -0.6) & (gap <= 2.7) & ((right - cx[:, None]) >= 3)
        distance = np.maximum(gap - 1.75, 0) * 0.12
    association = valid * (dy < 0.68) * np.exp(-2.9 * dy**2 - distance)
    if kind == "select" and frame.count > frame.end:
        # A second layout has the caption *above* the left edge of the
        # drop-down. Require a measured long control ending at this arrow,
        # so alignment alone cannot steal a caption from a previous row.
        l, t, r, b = frame.edges[frame.end :].T
        height = np.maximum(1, b - t)
        linked = (
            (r - l >= 2.6 * height)
            & (abs(cy[:, None] - (t + b) * 0.5) < 0.34 * height)
            & (r >= cx[:, None])
            & (r - cx[:, None] < 0.82 * height)
        )
        dx = np.abs(l[:, None] - left) / height[:, None]
        gap = (t[:, None] - bottom) / height[:, None]
        above = ((dx < 0.85) & (gap >= -0.15) & (gap < 0.95)) * np.exp(
            -0.4 * dx - 0.7 * np.abs(gap)
        )
        aligned = linked.astype(np.float32) @ above
        relation = np.maximum(association, np.minimum(aligned, 1.0))
        dy[aligned > association] = 0
        association = relation
    pairs = association * (
        lexical + identity * 0.045 + 0.02 * frame.recognition[: frame.n]
    )
    label = pairs.argmax(axis=1)
    chosen = np.arange(len(label)), label
    support = pairs[chosen] * channel[keep]
    i = int(support.argmax())
    if support[i] <= 0.0:
        return None
    j = label[i]
    evidence = float(lexical[j])
    confidence = min(float(channel[keep][i]), 1 / (1 + np.exp(-21 * (evidence - 0.69))))
    conflict = (np.abs(cx - cx[i]) > w[i]) | (np.abs(cy - cy[i]) > max(h[i], 5))
    if np.any(conflict & (support > support[i] * 0.84)) or dy[i, j] > 0.48:
        confidence = 0.0
    return Hint(
        (int(cx[i]), int(cy[i])),
        tuple(
            map(
                float,
                (
                    x[i] / frame.width,
                    y[i] / frame.height,
                    (x[i] + w[i]) / frame.width,
                    (y[i] + h[i]) / frame.height,
                ),
            )
        ),
        float(confidence),
        "control-" + kind,
    )


class WindowSelect:
    """Advisory extension of WindowControl for one serialized pixel stream."""

    def __init__(self, models="models", *, control=None, weights=None):
        self.control = control if control is not None else WindowControl(models)
        self.base = self.control.base
        self.scorer = SelectScorer(weights or Path(models) / "window_select.npz")
        self._cache = None

    def clear(self):
        self._cache = None
        self.control.clear()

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
            cue = Cue.parse(query)
            kind = role(cue, query)
            if kind is None:
                self._cache = None
                return self.control.suggest(
                    bgr, query, threshold=threshold, cancel=cancel
                )
            previous = self.control._cache
            if previous is not None and time.monotonic() - previous[0] >= self.base.ttl:
                self.clear()
            frame = self.control._edits(np.ascontiguousarray(bgr), cancel)
            check(cancel)
            if self._cache is not None and self._cache[0] is frame:
                glyphs = self._cache[1]
            else:
                glyphs = self.scorer.glyphs(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY))
                if self.base.ttl:
                    self._cache = frame, glyphs
            check(cancel)
            result = score(frame, glyphs, cue, kind)
            check(cancel)
            return result if result and result.confidence >= threshold else None
        except Exception:
            self.clear()
            raise
        finally:
            if not self.base.ttl:
                self.clear()
