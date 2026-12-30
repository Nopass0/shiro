"""Stress, explicit accent and acoustic diagnostic controls."""

import numpy as np
import pytest

from bench.voice_agreement import TOKEN, target
from bench.voice_endings import signature
from bench.voice_quantity import SIGNATURE
from bench.voice_quantity_board import CONTROLS, DEVELOPMENT, MANUAL, TRANSFER
from bench.voice_quantity_fit import BANDS, fit, project, slots
from shira.articulation import ArticulatedFront
from shira.mel_stress import lookup


@pytest.fixture(scope="module")
def front():
    from pathlib import Path

    front = ArticulatedFront(".local/models/accent.bin")
    front.readings = lookup(Path("models/voice_stress.bin"))
    return front


def test_everyday_size_and_quantity_readings(front):
    assert signature((DEVELOPMENT, TRANSFER)) == SIGNATURE
    assert len({row[0] for row in DEVELOPMENT + TRANSFER}) == 48
    for _, _, ref in DEVELOPMENT + TRANSFER:
        idx, expected = target(ref)
        assert TOKEN.findall(front.stress(ref.replace("+", "")))[idx] == expected


def test_distinguish_comparatives_and_preserve_manual_accents(front):
    for ref in CONTROLS:
        idx, expected = target(ref)
        assert TOKEN.findall(front.stress(ref.replace("+", "")))[idx] == expected
    for text, expected in MANUAL:
        assert expected in TOKEN.findall(front.stress(text))
    assert "снег+а" in front.stress("Это много. Снега за окном тают.")
    assert "больш+ие" in front.stress("Сними все большие коробки со шкафа.")
    assert "б+ольшую" in front.stress("Кот проспал большую часть дня.")


def test_diagnostic_uses_separate_vowel_slots_and_bounded_labels():
    rows = list(slots("две больш+ие.", np.full(12, 5)))
    assert [(row[0], row[2]) for row in rows] == [
        ("о", False),
        ("и", True),
        ("е", False),
    ]
    np.testing.assert_allclose(BANDS.sum(0), 1.0, atol=1e-6)
    mel = np.random.default_rng(13).normal(0, 1, (80, 100))
    spans = [(10, 16), (23, 31), (45, 49)]
    x = project(mel, spans)
    np.testing.assert_allclose(x, project(mel + 1, spans), atol=1e-5)
    assert x.shape == (3, 64)
    with pytest.raises(ValueError):
        project(mel, [(0, 2), (79, 81)])
    beta = fit(x, np.array([0, 1, 0]))
    assert np.isfinite(beta).all()
    assert np.argmax(x @ beta[1:] + beta[0]) == 1
