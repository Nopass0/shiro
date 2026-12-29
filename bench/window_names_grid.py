"""Long-list geometry for native Win32 rasters. No access outside the image."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from bench.window_names_search import Layout, Search
from shira.window_list import Unclear, signature
from shira.window_names_read import (
    Names,
    header_language,
    multiscale,
    row_grid,
    separators,
)
from shira.window_units import CaptionReader


def step_width(profile, length):
    """Estimate aligned digit advance from repeated strokes, not whitespace."""
    axis = np.flatnonzero(profile)
    if not len(axis):
        raise Unclear("numbers")
    left, right = int(axis[0]), int(axis[-1]) + 1
    w = right - left
    mid = round(w / length)
    if mid < 4:
        raise Unclear("digit stride")
    v = np.pad(profile[left:right].astype(float), 2)
    scores = []
    for k in range(mid - 1, mid + 2):
        if abs(w - k * length) > k * 0.48:
            continue
        first = v[:-k] - v[:-k].mean()
        second = v[k:] - v[k:].mean()
        total = np.linalg.norm(first) * np.linalg.norm(second)
        scores.append(((first @ second) / total if total > 0 else 0, k))
    if not scores or max(scores)[0] < 0.5:
        raise Unclear("digit width")
    advance = max(scores)[1]
    return left + (w - length * advance) // 2, advance


@dataclass(frozen=True)
class Baseline(Layout):
    """Keep the whole overlap, aligning the cut at visible interline whitespace."""

    @classmethod
    def read(cls, gray, reader, extra, length, cancel):
        cols = separators(gray)
        language = header_language(gray, cols, reader, extra, cancel)
        start, pitch, count, profile = row_grid(gray, cols)
        left = cols[1][0]
        origin, advance = step_width(profile, length)
        if not pitch * 0.25 <= advance <= pitch * 0.82 or origin < 1:
            raise Unclear("width")
        return cls(
            start,
            pitch,
            count,
            tuple(cols),
            left + origin,
            advance,
            length,
            language,
        )

    def keys(self, gray):
        ends = self.top + self.pitch * self.rows
        return tuple(
            signature(gray[y : y + self.pitch])
            for y in range(self.top, ends, self.pitch)
        )


class GridSearch(Search):
    """Specialize fixed column geometry without changing number vetoes."""

    def __init__(self, root=Path("models"), *, token_model=None):
        super().__init__(root, token_model=token_model)
        self.general = self.caption
        # Pick one number reader for the entire run. Never retry a conflicting
        # reading with another network. Both paired arms use the same headers.
        self.caption = CaptionReader(root / "window_table.onnx")
        self.titles = self.names or Names(root / "window_names.onnx")

    def layout(self, gray, length, cancel):
        return Baseline.read(gray, self.general, self.titles, length, cancel)

    def read_names(self, gray, boxes, _numeric, small, lang, cancel):
        return multiscale(gray, boxes, self.general, small, lang, cancel)
