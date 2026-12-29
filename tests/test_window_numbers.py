"""Bounded local CPU inference including rejection of noise and bad metadata."""

import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from shira.camera import Cancelled
from shira.window_numbers import SYMBOLS, Numbers, decode

ROOT = Path(__file__).resolve().parents[1]
WEIGHTS = ROOT / "models/window_numbers.onnx"


def test_weights_match_training_record_and_empty_input():
    log = json.loads((ROOT / "reports/window-numbers-training.json").read_text("utf8"))
    assert log["symbols"] == SYMBOLS
    assert hashlib.sha256(WEIGHTS.read_bytes()).hexdigest() == log["sha256"]
    image = np.full((48, 240), 255, np.uint8)
    reader = Numbers(WEIGHTS)
    samples = [(20, 5, 210, 43)]
    with pytest.raises(Cancelled):
        reader.read(image, samples, lambda: True)
    assert reader.read(image, samples) == [[("", 0.0), ("", 0.0)]]
    for invalid in ([], samples * 11):
        with pytest.raises(ValueError):
            reader.read(image, invalid)


def test_nonblank_score_tracks_single_uncertain_digit_and_separate_repetitions():
    k = SYMBOLS.index("5") + 1
    scores = np.full((2, 9, len(SYMBOLS) + 1), -8.0, np.float32)
    scores[0, np.arange(9), [0, k, k, 0, k, k, 0, k, 0]] = 8.0
    scores[0, 4, 0] = 7.99
    scores[1, :, 0] = 8.0
    first, empty = decode(scores)
    assert first[0] == "555" and 0.49 < first[1] < 0.51
    assert empty == ("", 0.0)


def test_own_amount_and_date_crops_use_both_views():
    image = cv2.imread(str(ROOT / "data/window-row/compare-ru.png"), 0)
    text = Numbers(WEIGHTS).read(image, [(196, 84, 280, 102), (351, 84, 426, 104)])
    assert [[t for t, _ in pair] for pair in text] == [
        ["13.08.2027"] * 2,
        ["36 466,69"] * 2,
    ]
