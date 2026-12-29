"""Keep strict vetoes while moving row cuts into true whitespace."""

from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pytest

from bench.window_names import LOCK, lock, tasks
from bench.window_names_cases import source
from bench.window_names_grid import (
    Baseline,
    header_language,
    multiscale,
    separators,
    step_width,
)
from bench.window_names_search import HEADERS
from shira.camera import Cancelled
from shira.window_list import Unclear, overlap


def test_separators_span_entire_title():
    gray = np.full((300, 410), 255, np.uint8)
    gray[:26, [170, 300, 390]] = 172
    gray[10:26, 245] = 0  # 16 px false edge, e.g. a descending р in the header
    gray[26] = 166
    assert separators(gray) == [(0, 0, 169, 26), (172, 0, 299, 26), (302, 0, 389, 26)]
    gray[50:54, 401] = 16
    with pytest.raises(Unclear, match="extra column"):
        separators(gray)
    gray[50:54, 401] = 255
    gray[0, 170] = 255
    with pytest.raises(Unclear):
        separators(gray)


def test_a_conflicting_header_never_becomes_a_name_lookup():
    values = list(HEADERS[0])
    votes = {h: values.copy() for h in (19, 22, 25)}
    reader = SimpleNamespace(
        _read=lambda *a, height: [(v, 0.99) for v in votes[height]]
    )
    extra = SimpleNamespace(read=lambda *a, **k: [[("folder", 0.95)] * 3])
    cols = [None] * 3

    def read():
        return header_language(None, cols, reader, extra, lambda: False)

    assert read() == 0
    votes[19][2] = "number"
    with pytest.raises(Unclear):
        read()
    for row in votes.values():
        row[2] = "fo1der"
    assert read() == 0
    for row in votes.values():
        row[1] = "folder"
    with pytest.raises(Unclear):
        read()


def test_ink_stride_uses_local_period_and_refuses_flat_cells():
    digit = np.asarray([0, 3, 5, 4, 3, 5, 7, 5, 2])
    ink = np.pad(np.tile(digit, 5), (6, 20))
    _, stride = step_width(ink, 5)
    assert stride == len(digit)
    with pytest.raises(Unclear):
        step_width(np.zeros(60), 5)
    with pytest.raises(Unclear):
        step_width(np.ones(41), 5)


def test_exact_overlap_after_boundary_correction_and_tiny_edits():
    top, pitch, n = 29, 23, 10
    frame = np.full((top + pitch * n + 3, 500), 255, np.uint8)
    frame[top - 1] = 166
    frame[: top - 1, [190, 360]] = 166
    digit = np.tile([0, 1, 1, 0, 0, 1, 1, 1, 0, 0], 5)

    def view(first):
        g = frame.copy()
        for i in range(n):
            y = top + pitch * i
            g[y + 6 : y + 18, 197:247][:, digit == 1] = 0
            g[y + 6 : y + 19, 368:401] = 0
            g[y + 6 : y + pitch + 2, 10 + first + i : 13 + first + i] = 0
        return g

    header = SimpleNamespace(_read=lambda *a, **k: [(w, 0.99) for w in HEADERS[0]])
    a, b = view(0), view(6)
    layout = Baseline.read(a, header, None, 5, lambda: False)
    assert layout.top >= top + 2 and layout.rows == n
    assert overlap(layout.keys(a), layout.keys(b)) == 4
    for row in (0, 1, 2, 3):
        changed = b.copy()
        changed[layout.top + row * pitch + 1, 15] -= 1
        with pytest.raises(Unclear, match="overlap"):
            overlap(layout.keys(a), layout.keys(changed))


def test_full_spelling_requires_independent_majorities():
    main = SimpleNamespace(_read=lambda *a, **k: [("объем", 0.96)])
    secondary = SimpleNamespace(read=lambda g, b, h, lang: [[("объём", 0.92)] * len(h)])

    def test_vote(cancel=False):
        return next(multiscale(None, [None], main, secondary, 1, lambda: cancel))

    assert test_vote() == "объём"
    secondary.read = lambda g, b, h, lang: [[("обьём", 0.99)] * len(h)]
    assert test_vote() == ""
    with pytest.raises(Cancelled):
        test_vote(True)


def test_fresh_grid_uses_distinct_names_and_unchanged_gates():
    assert lock() == json.loads(LOCK.read_bytes())
    fresh = source(fresh=True)
    assert 'L"Реестр"' not in fresh
    assert 'L"Объём"' in fresh and 'L"Объем"' in fresh
    held = list(tasks("test", fresh=True))
    assert len(held) == 222 and sum(n == 1024 for _, n, _ in held) == 6
    assert all(n > 150 for _, n, _ in held)
