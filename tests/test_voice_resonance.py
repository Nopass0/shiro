"""Physical scope and invariants of the guarded spectral experiment."""

from types import SimpleNamespace

import numpy as np
import pytest

from bench.voice_resonance import FREQ, Held, Resonance, experiment
from bench.voice_tint_profile import NODES
from shira import mel_edges
from shira.mel_emphasis import SOURCE


def model(cls, scale):
    rng = np.random.default_rng(74380)
    return cls(SOURCE, (rng.random((74, len(NODES))) * scale).astype("f"))


@pytest.mark.parametrize("cls", (Held, Resonance))
def test_harmonic_guard_only_lifts_voiced_low_frequencies(cls):
    labels = np.array(list("будем ждать."))
    n = len(labels)
    h = np.zeros((n, 4), "f")
    q = np.zeros((n, 4), "f")
    q[:3, 1:3] = 1
    q[3:6, 1] = -0.5
    q[3:6, 2] = 1
    q[6:, 1] = 1
    q[6:, 2] = -1.3
    q[0, 0] = 4 * np.log(180 / 245)
    q[1, 0] = 4 * np.log(330 / 245)
    before = q.copy()
    corr = model(cls, 0).residual(labels, h, q, 1.24)
    assert corr.shape == (n, 100) and corr.dtype == np.float32
    np.testing.assert_array_equal(q, before)
    np.testing.assert_array_equal(corr[3:], 0)
    np.testing.assert_allclose(corr[:3, -1], -1.1, rtol=1e-6)
    if cls is Resonance:
        for j, target in enumerate((180, 330, 245)):
            assert abs(FREQ[0, corr[j].argmax()] - target) < 16
            assert 0.52 < corr[j].max() <= 0.55001
    else:
        assert np.max(corr) == 0
    for factor in (-11.5, 11.5):
        change = model(cls, factor).residual(labels, h, q, 1.24)
        assert -3.40001 <= change.min() < change.max() <= 3.20001


def test_scope_rejects_invalid_graph_tag_and_releases_patch():
    head = model(Resonance, 0.15)
    scope = experiment(head)
    voice = SimpleNamespace(identity=SOURCE)
    old = mel_edges.adjust
    with pytest.raises(ValueError):
        scope(voice, "unknown")
    with pytest.raises(ValueError):
        scope(SimpleNamespace(identity="other"), "joint")
    with pytest.raises(ValueError, match="unexpected cadence"), scope(voice, "joint"):
        mel_edges.adjust("accent")
    assert mel_edges.adjust is old
