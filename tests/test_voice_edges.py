"""Bounds, phase, cancellation and spillover tests for cl15 phrase edges."""

from pathlib import Path
from threading import Event

import numpy as np
import pytest

from bench.voice_edges_fit import aligned, fit
from bench.voice_reactions_eval import Trace, check_pair
from shira.mel import letters
from shira.mel_edges import WEIGHTS, features, suggest, track
from shira.mel_reactions import Handoff, Intro, glide
from shira.mel_sampler import DesktopVoice


def contour(n=128):
    q = np.zeros((n, 4), "f")
    q[:, 1:] = 1.0
    q[:15, 0] = np.linspace(1.4, 0.0, 15)
    q[-20:, 0] = np.linspace(0.0, -2.5, 20)
    q[-20:, 2] = np.linspace(1.0, 0.3, 20)
    return q


def test_seeded_robust_linear_problem():
    g = np.random.default_rng(2042)
    x = g.normal(size=(500, 37))
    y = g.uniform(-0.07, 0.07, (500, 2))
    m = fit(x, y)
    assert m.shape == WEIGHTS[0].shape == (37, 2)
    expected = np.linalg.solve(x.T @ x + 1000 * np.eye(37), x.T @ y)
    np.testing.assert_allclose(m, expected, atol=1e-9)
    y[0, 1] = 1.0e10
    adapted = fit(x, y)
    np.testing.assert_allclose(m[:, 0], adapted[:, 0])
    assert np.linalg.norm(adapted[:, 1]) < 0.10


def test_pairs_are_monotone_and_cannot_reach_the_opposite_half():
    q = contour()
    y = q.copy()
    y[:3, 1] = -1
    y[14:17, 1] = -1
    a, b = track(q), track(y)
    for side in (0, 1):
        x, _, time, _ = features(q, "обычная фраза.", side, a)
        assert x.shape == (len(q), 37)
        assert np.isfinite(x).all()
        v, u = aligned(a, b, side, time)
        assert len(v) == 14
        sign = 1 if side == 0 else -1
        assert np.all(sign * np.diff(v) > 0) and np.all(sign * np.diff(u) > 0)
        assert np.max(np.abs(v - u)) < 18
        if side == 0:
            assert u[0] == 3
            assert v[-1] < len(q) / 2
        else:
            assert v[-1] > len(q) / 2


@pytest.mark.parametrize("mode", ["edges", "accent"])
@pytest.mark.parametrize("n", [1, 19, 32, 41, 42, 55, 89, 129, 655])
def test_corrections_stay_local_and_bounded(mode, n):
    text = "к+ажется, дождь законч+ился."
    plain = text.replace("+", "")
    _, h = letters(text)
    d = np.full(len(h), 7)
    q = contour(max(42, n))[:n].copy()
    q[8:11, 1] = -1
    q[-5:-2, 1] = -1
    old = q.copy()
    result = suggest(mode, q, plain, h, d)
    np.testing.assert_array_equal(q, old)
    if n < 42:
        assert result is None
        return
    assert result.shape == (n, 2)
    assert np.all(result[q[:, 1] < 0] == 0)
    assert np.isfinite(result).all()
    assert np.max(np.abs(result[:, 0])) <= 2.30001
    assert np.max(np.abs(result[:, 1])) <= 2.00001
    assert np.all(result[27:-27] == 0)
    protected = suggest(mode, q, plain, h, d, protect_end=True)
    assert np.all(protected[n // 2 :] == 0)
    assert suggest(mode, q, plain[:-1] + "?", h, d) is None
    q[:, 1] = -1
    assert suggest(mode, q, plain, h, d) is None


@pytest.mark.parametrize("kind", ["sigh", "giggle"])
def test_reaction_shape_does_not_depend_on_block_size(kind):
    q = contour()
    q[35:51, 0] = 1.4 if kind == "sigh" else -0.3
    plan = Handoff.predict(kind, 70, 95, q)
    assert plan is not None
    assert len(plan.shift) == len(plan.gain) == 95
    assert np.max(np.abs(plan.shift)) <= 0.1121
    assert np.max(np.abs(plan.gain)) <= 2.201
    assert Handoff.predict("laugh", 70, 95, q) is None
    source = np.random.default_rng(72632).uniform(-6, 2, (128, 100)).astype("f")
    np.testing.assert_array_equal(glide(source, 0.0), source)
    intro = Intro(43, source[:38], 95, handoff=plan)
    x = source.copy()
    intro.soften(x, 0)
    for size in [1, 6, 24, 47, 94]:
        y = source.copy()
        for j in range(0, len(y), size):
            intro.soften(y[j : j + size], j)
        np.testing.assert_allclose(x, y, atol=2.0e-6)
        np.testing.assert_array_equal(source[95:], y[95:])
    q[:, 1] = -1
    assert Handoff.predict(kind, 70, 95, q) is None


@pytest.fixture
def calibrated(tmp_path):
    base = Path("runs/mel90-base")
    if not (base / "mel/flow.onnx").is_file():
        pytest.skip("requires optional local voice")
    try:
        for name in ("mel", "accent.bin"):
            (tmp_path / name).symlink_to(
                (base / name).resolve(), target_is_directory=name == "mel"
            )
        for f in Path("models").glob("voice_*.npz"):
            (tmp_path / f.name).symlink_to(f.resolve())
    except OSError:
        pytest.skip("optional local voice is not linked")
    v = DesktopVoice(tmp_path, threads=1, groups="aligned", cadence=False, bridge=False)
    if not v.reactions or not v.boundaries:
        pytest.skip("incomplete cl15 profile")
    v.fast_cpu = False
    return v


def test_reaction_and_word_edges_are_disjoint_and_cancel_cleanly(calibrated):
    v = calibrated
    trace = Trace(v.synth)

    def speak(text, style="neutral", **kw):
        trace.intro = None
        return np.concatenate(list(v.stream(text, style=style, **kw)))

    phrase = "Мне нужно занести письмо соседке."
    other = ("Мне ну́жно занести письмо соседке.", "Мне нужно занести письмо соседке?")
    old = speak(phrase)
    guards = [speak(t) for t in other]
    v.cadence = "edges"
    v.bridge = True
    new = speak(phrase)
    assert len(new) == len(old) and not np.array_equal(old, new)
    for t, g in zip(other, guards, strict=True):
        np.testing.assert_array_equal(speak(t), g)
    for style, text in (
        ("calm", "Ах, я опять оставила тетрадь дома."),
        ("playful", "Хи-хи, всё равно секрет не раскрою."),
    ):
        # Compare to the same clock. Explicit openings bypass the ordinary
        # utterance-edge readout, which would otherwise change the ending.
        v.cadence = False
        raw = speak(text, style, expression={"reactions": False})
        assert trace.intro is None
        v.cadence = "edges"
        actual = speak(text, style)
        intro = trace.intro
        assert intro and intro.handoff is not None
        check_pair(raw.astype("f") / 32768.0, actual.astype("f") / 32768.0, intro)
        trace.intro = None
        cancel = Event()
        stream = v.stream(text, style=style, cancel=cancel.is_set)
        first = next(stream)
        np.testing.assert_array_equal(actual[: len(first)], first)
        cancel.set()
        assert list(stream) == []
        np.testing.assert_array_equal(speak(phrase), new)
    v.cadence = False
    v.bridge = False
    np.testing.assert_array_equal(speak(phrase), old)
