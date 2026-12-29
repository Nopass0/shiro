"""Dialogue fitting, calibrated client gating and natural boundary accounting."""

from __future__ import annotations

import shutil
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from bench.voice_link import DIALOGUE, PARAGRAPHS, group, positions, transitions
from shira.mel_dialogue import (
    VERSION,
    WEIGHTS,
    Dialogue,
    contour_gate,
    glide,
    harmonics,
    mix_pause,
    release,
)
from shira.mel_sampler import DesktopVoice, soften_peaks

CHECKPOINT = "7" * 64
SOURCE = Path("runs/mel90-base")
ASSETS = Path("models")


def fields():
    return {k: np.zeros(shape, "f") for k, shape in WEIGHTS.items()}


def test_soft_peaks_preserve_ordinary_samples_and_chunk_boundaries():
    x = np.linspace(-2, 2, 10001, dtype="f")
    y = x.copy()
    soften_peaks(y)
    assert np.max(np.abs(y)) <= 0.970001
    assert np.min(np.diff(y)) >= 0
    np.testing.assert_array_equal(y, -y[::-1])
    np.testing.assert_array_equal(y[3000:7001], x[3000:7001])
    for part in np.array_split(x, 17):
        soften_peaks(part)
    np.testing.assert_array_equal(y, x)


def test_file_and_graph_compatibility(tmp_path):
    path = tmp_path / "voice_dialogue.npz"
    assert Dialogue.load(path, CHECKPOINT) is None
    np.savez(path, source=CHECKPOINT, version=VERSION, **fields())
    assert Dialogue.load(path, "9" * 64) is None
    assert Dialogue.load(path, CHECKPOINT).source == CHECKPOINT
    np.savez(path, source=CHECKPOINT, version="unsupported", **fields())
    assert Dialogue.load(path, CHECKPOINT) is None


@pytest.mark.parametrize(
    "key,value",
    [
        ("source", "x" * 64),
        ("response", np.zeros((35, 456), "f")),
        ("readout", np.full((257, 4), np.nan, "f")),
        ("noise", np.full(100, -1, "f")),
        ("rho", np.full(8, 1.1, "f")),
        ("breath", np.full((24, 100), 65, "f")),
    ],
)
def test_invalid(key, value):
    p = Dialogue(CHECKPOINT, **fields())
    with pytest.raises(ValueError):
        replace(p, **{key: value})


def test_gate_only_touches_the_boundary():
    text = "мы успели! поехали к друзьям?"
    spans = np.full(len(text), 7, dtype="i8")
    gate = contour_gate(text, spans, (int(spans.sum()) + 1) // 2)
    assert gate.min() == gate[0] == gate[-1] == 0
    assert gate.max() == pytest.approx(0.46)
    assert gate[34] > 0
    assert not contour_gate(text.replace("!", "?"), spans, len(gate)).any()
    assert not contour_gate("нашла! там", np.full(10, 5), 25).any()
    assert contour_gate(text, spans, len(gate), entering=True)[0] > 0
    assert contour_gate(text[:-1] + ".", spans, len(gate), following=True)[-1] > 0


def test_glide_is_voicing_normalized_and_bounded():
    q = np.array([[0.48, 0.94, 0.7, 0.0]] * 15, "f")
    q[6:9, 1] = -1.0
    q[6:9, 0] = -2.7
    # A quieter voicing confidence cannot drag a sustained F0 towards zero.
    np.testing.assert_allclose(glide(q), q, atol=1e-6)
    np.testing.assert_allclose(glide(q[:1]), q[:1], atol=1e-6)
    q[3, 0] = 2.64
    y = glide(q)
    assert 0 < q[3, 0] - y[3, 0] <= 0.175001
    assert np.max(np.abs(y[:, 0] - q[:, 0])) <= 0.175001
    np.testing.assert_array_equal(y[:, 1:], q[:, 1:])
    np.testing.assert_array_equal(y[6:9], q[6:9])
    assert np.allclose(glide(q[::-1])[::-1], y, atol=1e-6)


def test_vowels_and_short_utterances():
    text = "мы успели! поехали?"
    spans = np.full(len(text), 5, dtype="i8")
    spans[8:11] = 2, 25, 14
    adjusted = release(text, spans, 1.09)
    assert adjusted[8] == 5 and adjusted[9:11].sum() < 39
    np.testing.assert_array_equal(adjusted[:8], spans[:8])
    assert spans[8] == 2
    assert release(text, spans, 1.09, following=True)[-1] >= 15
    np.testing.assert_array_equal(release("ого, да!", np.ones(8), 1.09), np.ones(8))


def test_explicit_stress_not_overridden():
    class Enc:
        def run(self, *args):
            raise AssertionError("manual accent should not be rewritten")

    x = np.zeros((1, 12, 256), "f")
    d = np.zeros((1, 12), "f")
    assert Dialogue.encode("ур+а, усп+ели!", None, Enc(), x, d, explicit=True)[0] is x
    assert Dialogue.encode("+ура, усп+ели!", None, Enc(), x, d)[0] is x
    assert Dialogue.encode("аг+а, усп+ели!", None, Enc(), x, d)[0] is x
    assert Dialogue.encode("нашл+а! усп+ели!", None, Enc(), x, d)[0] is x


def test_air_is_sampled_once_and_does_not_depend_on_chunk_sizes():
    p = Dialogue(CHECKPOINT, **fields())
    p = replace(
        p,
        noise=np.full(100, 0.3, "f"),
        basis=np.full((8, 100), 0.25, "f"),
        rho=np.full(8, 0.82, "f"),
    )
    a = p.air(22, np.random.default_rng(12))
    b = p.air(22, np.random.default_rng(12))
    np.testing.assert_array_equal(a, b)
    assert not np.array_equal(a, p.air(22, np.random.default_rng(13)))
    assert np.isfinite(a).all() and np.max(a) < 0.5
    x = np.full((60, 100), -8.0, "f")
    y = x.copy()
    pause = (15, a)
    mix_pause(y, 0, pause)
    np.testing.assert_array_equal(y[:15], x[:15])
    np.testing.assert_array_equal(y[37:], x[37:])
    for i in range(0, len(x), 7):
        mix_pause(x[i : i + 7], i, pause)
    np.testing.assert_array_equal(x, y)


def test_voice_features_and_optional_air():
    p = Dialogue(CHECKPOINT, **fields())
    x = np.zeros((1, 40, 256), "f")
    prior = np.zeros((1, 40, 200), "f")
    # Negative voicing and log-energy targets mean silence. A zero
    # logit is the halfway point of the learned voicing predictor.
    p.readout[-1, 1:3] = -1
    q = p.estimate(x)
    assert harmonics(q).shape == (40, 36)
    cond, mel = p.adjust("тест.", np.array([14, 17, 18, 23, 8]), x, prior)
    np.testing.assert_array_equal(cond, x)
    np.testing.assert_array_equal(mel, prior)
    assert (
        p.pause("наконец получилось. подожди немного!", np.full(36, 16), "serious")
        is None
    )
    assert (
        p.pause("наконец получилось. подожди немного!", np.full(36, 4), "calm") is None
    )


def test_measured_junctions_are_in_pcm_coordinates():
    spans = np.array([12, 16, 9, 20, 10, 12, 9, 6, 6, 8])
    records = [("вот. пять.", spans, False), ("да.", np.array([20, 20, 8]), False)]
    assert list(positions(records)) == [(52.0, ".", False), (107.0, ".", True)]
    t = np.arange((108 + 48 - 2) * 256) / 24000
    phase = np.where(t < 0.55, 220 * t, 220 * 0.55 + 275 * (t - 0.55))
    x = (0.1 * np.sin(2 * np.pi * phase)).astype("f")
    info = transitions(x, records)
    assert len(info) == 2 and info[0]["step_st"] == pytest.approx(3.86, abs=0.3)
    assert group(info)["rollover"]["n"] == 1


@pytest.mark.skipif(
    not (SOURCE / "mel/flow.onnx").is_file()
    or not (ASSETS / "voice_dialogue.npz").is_file(),
    reason="local cl15 graphs required",
)
def test_client_gate_pause_and_cancel(tmp_path):
    for name in ("accent.bin", "mel"):
        (tmp_path / name).symlink_to(
            (SOURCE / name).resolve(), target_is_directory=name == "mel"
        )
    for name in ("voice_profile.npz", "voice_dialogue.npz"):
        shutil.copyfile(ASSETS / name, tmp_path / name)
    voice = DesktopVoice(tmp_path, threads=1)
    assert voice.dialogue is not None
    inactive = DesktopVoice(tmp_path, threads=1, dialogue=False)
    assert inactive.dialogue is None
    for style, text in DIALOGUE[:1]:
        x = np.concatenate(list(voice.stream(text, mode=style)))
        y = np.concatenate(list(inactive.stream(text, mode=style)))
        assert not np.array_equal(x, y)
    halted = False
    stream = voice.stream(PARAGRAPHS[0][1], cancel=lambda: halted)
    assert len(next(stream)) > 0
    halted = True
    assert list(stream) == []
    assert list(voice.stream("Стоп.", cancel=lambda: True)) == []
    assert not voice.breaths
    list(voice.stream("Так.", expression={"breath": True}))
    assert voice.synth.settings["breaths"]
    list(voice.stream("Так.", expression={"breath": "no"}))
    assert not voice.synth.settings["breaths"]
    (tmp_path / "voice_profile.npz").unlink()
    assert DesktopVoice(tmp_path, threads=1).dialogue is None
