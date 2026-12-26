"""Small toolbar controls in synthetic clutter, plus the local vector cache."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from bench.glyph_window import decode, encode, load
from shira.glyph_dense import dense_candidates
from shira.glyphs import Glyphs

cv2.setNumThreads(1)


@pytest.fixture(scope="module")
def engine():
    return Glyphs(Path(__file__).resolve().parents[1] / "models")


def clutter():
    frame = np.full((470, 820, 3), 247, np.uint8)
    for i in range(16):
        cv2.putText(
            frame,
            "Section 123        Subtotal        Average       1275.94      March",
            (25, 22 + 28 * i),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.64,
            (40, 50, 46),
            1,
            cv2.LINE_AA,
        )
    cv2.rectangle(frame, (308, 234), (467, 272), (255, 255, 255), -1)
    for x in (330, 390, 450):
        if x == 330:
            cv2.line(frame, (x - 5, 247), (x + 5, 257), (20, 20, 20), 1, cv2.LINE_AA)
            cv2.line(frame, (x + 5, 247), (x - 5, 257), (20, 20, 20), 1, cv2.LINE_AA)
        elif x == 390:
            cv2.line(frame, (x - 5, 252), (x + 5, 252), (20, 20, 20), 1, cv2.LINE_AA)
            cv2.line(frame, (x, 247), (x, 257), (20, 20, 20), 1, cv2.LINE_AA)
        else:
            for u in (x - 5, x, x + 5):
                cv2.circle(frame, (u, 252), 1, (20, 20, 20), -1, cv2.LINE_AA)
    return frame


def test_isolation_near_distractors(engine):
    frame = clutter()
    before = frame.copy()
    items = dense_candidates(engine, frame)
    np.testing.assert_array_equal(frame, before)
    assert 3 <= len(items) <= 180
    for x in (330, 390, 450):
        assert any(
            abs(g.point[0] - x) <= 3 and abs(g.point[1] - 252) <= 3 for g in items
        )
    assert dense_candidates(engine, frame, limit=0) == []
    assert len(dense_candidates(engine, frame, limit=2)) == 2
    assert dense_candidates(engine, np.zeros_like(frame)) == []


def test_lossless_rank_and_bounded_similarity_drift(engine, tmp_path):
    frame = clutter()
    items = dense_candidates(engine, frame)
    data = encode(items, frame.shape, "unit-test", 0.7)
    assert set(data) == {
        "format",
        "items",
        "ms",
        "signature",
        "vectors",
        "height",
        "width",
    }
    file = tmp_path / "synthetic.json"
    file.write_text(json.dumps(data), encoding="utf-8")
    saved = load(file)
    light = load(file, visual=False)
    for phrase in ("нажми плюс", "крестик слева", "more options", "unknown"):

        def rank(seq, query=phrase):
            return [(s, item.point) for s, item in Glyphs.rank(query, seq)]

        assert rank(items) == rank(saved) == rank(light)
    for a, b, c in zip(items, saved, light, strict=True):
        assert a.box == b.box == c.box
        assert a.labels == b.labels == c.labels
        assert not b.descriptor.flags.writeable
        assert not c.descriptor.any()
    original = np.stack([g.descriptor for g in items])
    compressed = np.stack([g.descriptor for g in saved])
    assert np.max(np.abs(original @ original.T - compressed @ compressed.T)) < 0.015


def test_empty_cache():
    data = encode([], (150, 150, 3), "unit-test", 0.0)
    assert decode(data) == []
    assert decode(data, visual=False) == []


def test_bad_payload_rejected():
    data = encode([], (150, 150, 3), "unit-test", 0.0)
    with pytest.raises(ValueError):
        decode({**data, "format": "old"})
    with pytest.raises(ValueError):
        decode({**data, "vectors": "AAAA"})
