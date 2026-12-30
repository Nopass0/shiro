"""CPU-only advisory screen pointing. No input injection, logging or network."""

from __future__ import annotations

import hashlib
import math
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .glyph_dense import dense_candidates
from .glyphs import Glyphs
from .quick_ocr import QuickIndex, QuickReader, check
from .window_features import Frame, field_boxes, small_captions
from .window_text import Cue

FORMAT = 1
WIDTH = 130
EVIDENCE = 10
LIMIT = 180


@dataclass(frozen=True, slots=True)
class Hint:
    """Image-pixel point and observed normalized box. Confidence is advisory."""

    point: tuple[int, int]
    box: tuple[float, float, float, float]
    confidence: float
    source: str


def evidence(features, logits, i, points, edges):
    """Summary of support for the best point, not the target or its location.

    Nearby OCR and stroke centers often describe a single clickable object.
    Vote them together for reliability, retaining the best point as the hint.
    """
    dx, dy = np.abs(points - points[i]).T
    l, t, r, b = edges[i]
    near = (dx < max(11, (r - l) * 0.43)) & (dy < max(10, (b - t) * 0.45))
    gap = logits[i] - logits[~near].max(initial=-1.0e6)
    p = np.exp(logits - logits[i])
    posterior = float(p[near].sum() / p.sum())
    row = features[i]
    text, icon, weak = row[67], row[31], row[32]
    relation = max(row[74:77].max(), row[128])
    return np.array(
        [
            1.0,
            posterior,
            min(1.0, float(gap) / 6),
            min(1.0, float(gap)),
            text,
            icon,
            weak,
            relation,
            row[40],
            max(text, icon, weak, relation),
        ],
        np.float32,
    )


def supported(cue, frame, features, i, support):
    """Conservative guards for mixed-script names and duplicate targets."""
    if i < frame.n:
        row = features[i]
        expected = cue.variants[0][0] if cue.variants else None
        chosen = frame.words[i][0]
        if expected and expected.digit and expected.digit != chosen.digit:
            return False
        if row[67] < 0.48 and min(row[15], row[16]) < 0.87:
            return False
        if cue.quoted and row[67] < 0.65 and min(row[15], row[16]) < 0.9:
            return False
        if (
            expected
            and not expected.digit
            and chosen.digit
            and cue.quoted
            and not row[5]
        ):
            return False
        # Equal, spatially distinct labels require disambiguation. Two
        # overlapping OCR fragments from the same label are not a conflict.
        if not any(cue.sides) and not cue.anchor:
            for j, (word, _) in enumerate(frame.words):
                if (
                    i != j
                    and word.look == chosen.look
                    and np.abs(frame.points[j] - frame.points[i]).max() > 12
                ):
                    return False
    elif support[-1] < 0.15:
        return False
    return True


class Scorer:
    """Numeric listwise model. No pickle, Torch or ONNX exporter at runtime."""

    def __init__(self, path):
        with np.load(path, allow_pickle=False) as data:
            if int(data["version"]) != FORMAT:
                raise ValueError("Unrecognized pointer model")
            self.threshold = float(data["threshold"])
            self.weight, self.bias, self.head, self.calibration = (
                data[k] for k in ("weight", "bias", "head", "calibration")
            )
        if self.weight.ndim != 2:
            raise ValueError("Incompatible pointer weights")
        dim = self.weight.shape[-1]
        if (
            self.weight.shape != (WIDTH, dim)
            or not 1 <= dim <= 192
            or self.bias.shape != (dim,)
            or self.head.shape != (dim,)
            or self.calibration.shape != (EVIDENCE,)
            or not 0 < self.threshold <= 1
            or any(
                a.dtype != np.float32 or not np.isfinite(a).all()
                for a in (self.weight, self.bias, self.head, self.calibration)
            )
        ):
            raise ValueError("Incompatible pointer weights")

    def logits(self, x):
        h = x @ self.weight + self.bias
        return (h / (1 + np.exp(-h))) @ self.head

    def score(self, frame: Frame, cue: Cue):
        """Return a single hypothesis and raw logits. The caller applies a threshold."""
        if not frame.count or not cue.phrase:
            return None, np.empty(0, np.float32)
        x = frame.features(cue)
        z = self.logits(x)
        i = int(z.argmax())
        signal = evidence(x, z, i, frame.points, frame.edges)
        logit = float(signal @ self.calibration)
        confidence = 1.0 / (1.0 + math.exp(-max(-60.0, min(logit, 60.0))))
        if not supported(cue, frame, x, i, signal):
            confidence = 0.0
        hint = Hint(
            tuple(map(int, frame.points[i])),
            tuple(map(float, frame.boxes[i])),
            confidence,
            frame.source(i),
        )
        return hint, z


class WindowPoint:
    """One object per stream. No access to the display or to input devices.

    Call clear() when switching streams or closing the window. Repeated
    instructions use cached detections only on an exact image signature.
    ttl=0 disables reuse. Accesses are synchronous and should be serialized.
    """

    def __init__(self, models="models", *, ttl=8.0, fast=False):
        root = Path(models)
        self.scorer = Scorer(root / "window_point.npz")
        path = root / "window_read.onnx"
        self.reader = QuickIndex(
            QuickReader(
                path if path.is_file() else root / "glyph_check.onnx", margin=12
            ),
            limit=350,
            ttl=ttl,
            split=True,
        )
        self.glyphs = Glyphs(root)
        from .symbol import SymbolPoint

        icon_path = root / "window_symbol.npz"
        self.symbols = (
            SymbolPoint(icon_path, self.glyphs, ttl=ttl)
            if icon_path.is_file()
            else None
        )
        self.ttl = ttl
        self.fast = fast
        self.clear()

    def clear(self):
        self.reader.clear()
        if self.symbols is not None:
            self.symbols.clear()
        self._cache = None

    def suggest(self, bgr, query, *, threshold=None, cancel=lambda: False):
        """Find a point in a uint8 BGR image. Return None for low support.

        threshold=0 is for evaluation of unfiltered top-1 guesses only.
        The caller is responsible for confirming the frame before any action.
        """
        if threshold is None:
            threshold = self.scorer.threshold
        if not 0.0 <= threshold <= 1.0:
            raise ValueError("Threshold must lie in [0,1]")
        if (
            not isinstance(bgr, np.ndarray)
            or bgr.ndim != 3
            or bgr.shape[2] != 3
            or bgr.dtype != np.uint8
            or min(bgr.shape[:2]) < 1
        ):
            raise ValueError("Expected non-empty uint8 BGR pixels")
        try:
            check(cancel)
            if (
                self._cache is not None
                and time.monotonic() - self._cache[0] >= self.ttl
            ):
                self.clear()
            cue = Cue.parse(query)
            if not cue.phrase:
                return None
            frame = self._frame(np.ascontiguousarray(bgr), cue, cancel)
            check(cancel)
            best, _ = self.scorer.score(frame, cue)
            check(cancel)
            return best if best and best.confidence >= threshold else None
        except Exception:
            self.clear()
            raise
        finally:
            if not self.ttl:
                self.clear()

    def _frame(self, bgr, cue, cancel):
        size = bgr.shape[1], bgr.shape[0]
        signature = (size, hashlib.sha256(bgr).digest()) if self.ttl else None
        if self._cache is not None and self._cache[1] == signature:
            return self._cache[2]
        labels = self.reader(bgr, cancel)
        check(cancel)
        if (
            self.fast
            and not any(cue.roles[:4])
            and not cue.roles[4]
            and not cue.roles[11]
        ):
            text = Frame(size, labels, [])
            best, _ = self.scorer.score(text, cue)
            if best and best.confidence >= 0.94:
                return text
        labels += small_captions(self.reader.reader, bgr, labels, cancel)
        check(cancel)
        glyphs = dense_candidates(self.glyphs, bgr, LIMIT)
        check(cancel)
        result = Frame(size, labels, glyphs, field_boxes(bgr))
        if self.ttl:
            self._cache = (time.monotonic(), signature, result)
        return result
