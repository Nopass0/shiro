"""Finiteness, gain limits, cancellation and contiguous handoff tests."""

from pathlib import Path
from threading import Event

import numpy as np
import pytest

from bench.voice_reactions_eval import Trace, check_pair
from shira.mel_dialogue import CENTRES, SIZE
from shira.mel_reactions import Handoff, Intro, register
from shira.mel_sampler import DesktopVoice


def block(n, hz, level=0.0):
    t = np.arange(n)
    f = hz + np.sin(t * 0.7) * 9.0
    return (
        level - 8 + 10 * np.exp(-0.5 * ((CENTRES[None, :] - f[:, None]) / 31.0) ** 2)
    ).astype("f")


def test_measurement_rejects_noise_and_silence():
    x = np.full((41, 100), -7.0, "f")
    assert register(x) is None
    x[:, CENTRES > 3700] = 1.0
    assert register(x) is None
    x[:3, :] = block(3, 260)
    assert register(x) is None
    assert register(block(15, 170), 13) is None
    for hz in (185, 230, 265, 318):
        observed = register(block(34, hz), 6)
        assert observed and abs(observed[0] - hz) < 18
        assert observed[2] == 6
        assert 0.5 <= observed[3] <= 1.0


@pytest.mark.parametrize("kind", ["sigh", "giggle"])
@pytest.mark.parametrize("pair", [(207, 290), (340, 226), (292, 292), (186, 344)])
@pytest.mark.parametrize("first", ["а", "з", "н"])
def test_handoff_bounded_independent_of_block_size(kind, pair, first):
    y = block(32, pair[0])
    q = block(41, pair[1], 0.8)
    old = y.copy(), q.copy()
    h = Handoff.local(kind, first, 9, 35, y, q)
    assert h is not None
    assert np.max(abs(h.shift)) <= 0.060001
    assert np.max(abs(h.gain)) < 1.4
    assert abs(h.trim) / SIZE < 4.0
    assert abs(h.tilt) <= 0.130001
    assert h.shift.shape == (35,) and h.gain.shape == (35,)
    assert np.all(h.shift[:9] == 0.0)
    intro = Intro(8, y, 35, handoff=h)
    original = q.copy()
    intro.soften(original, 0)
    chunks = q.copy()
    for j in range(0, len(q), 7):
        intro.soften(chunks[j : j + 7], j)
    np.testing.assert_array_equal(original, chunks)
    np.testing.assert_array_equal(original[35:], old[1][35:])
    np.testing.assert_array_equal(y, old[0])
    np.testing.assert_array_equal(q, old[1])
    assert Handoff.local("query", first, 9, 35, y, q) is None
    assert Handoff.local(kind, first, 9, 35, np.zeros_like(y), q) is None
    assert Handoff.local(kind, first, 9, 35, y, np.zeros_like(q)) is None


def test_reaction_tail_cancel_replay_and_literal_text(tmp_path):
    base = Path("runs/mel90-base")
    if not (base / "mel/flow.onnx").is_file():
        pytest.skip("local voice graph not installed")
    try:
        for name in ("mel", "accent.bin"):
            (tmp_path / name).symlink_to(
                (base / name).resolve(), target_is_directory=name == "mel"
            )
        for f in Path("models").glob("voice_*.npz"):
            (tmp_path / f.name).symlink_to(f.resolve())
    except OSError:
        pytest.skip("local voice profiles unavailable")
    v = DesktopVoice(tmp_path, threads=1, bridge="local")
    if not v.reactions or not v.clusters:
        pytest.skip("incomplete cl15 profile")
    v.fast_cpu = False
    trace = Trace(v.synth)

    def speak(t, style, **kwargs):
        trace.intro = None
        return np.concatenate(list(v.stream(t, style=style, **kwargs)))

    for style, t in (
        ("calm", "Ах, я совсем забыла о билетах."),
        ("joy", "Хи-хи, ты снова нажал на пробел!"),
    ):
        v.bridge = "local"
        baseline = speak(t, style, expression={"reactions": False})
        assert trace.intro is None
        altered = speak(t, style)
        intro = trace.intro
        assert intro and intro.handoff
        check_pair(baseline.astype("f") / 32768, altered.astype("f") / 32768, intro)
        trace.intro = None
        cancel = Event()
        stream = v.stream(t, style=style, cancel=cancel.is_set)
        first = next(stream)
        np.testing.assert_array_equal(first, altered[: len(first)])
        cancel.set()
        assert list(stream) == []
        np.testing.assert_array_equal(speak(t, style), altered)
        guard = "Повтори слово «ах» без изменений."
        literal = speak(guard, style)
        assert trace.intro is None
        v.bridge = False
        np.testing.assert_array_equal(speak(guard, style), literal)
        normal = speak(t, style)
        assert trace.intro and trace.intro.handoff is None
        assert len(normal) == len(altered)
        assert not np.array_equal(normal, altered)
