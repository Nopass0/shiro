"""No optional breath may move subsequent words or steal a Vocos tail."""

from __future__ import annotations

import shutil
from pathlib import Path
from threading import Event
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

from bench.voice_air import local, play
from bench.voice_air_board import board
from shira import mel_air, mel_pacing
from shira.mel_sampler import DesktopVoice
from shira.vocos import HOP, RADIUS


def mock_signal():
    t = "я сейчас приду. ты пока посиди здесь."
    d = np.full(len(t), 6, "i")
    i = t.index(".")
    d[i : i + 2] = [11, 6]
    n = int(d.sum())
    a = int(d[:i].sum())
    q = np.ones(((n + 1) // 2, 4), "f")
    q[(a - 4) // 2 : (a + 21) // 2, 1] = -1
    p = np.full((len(q) * 2, 100), 1.2, "f")
    p[a - 2 : a + 20] = -2.5
    model = SimpleNamespace(
        estimate=lambda _: q,
        noise=np.full(100, 0.21, "f"),
        basis=np.ones((8, 100), "f") * 0.09,
        breath=np.ones((24, 100), "f") * -2,
        rho=np.full(8, 0.8, "f"),
    )
    return t, d, p, q, a, model


def test_picker_speech_protection_and_deterministic_seed():
    t, d, p, q, a, model = mock_signal()
    with patch.object(mel_air, "CHANCE", 1.0):
        rv = mel_air.pickup(model, t, d, "calm", None, p)
        assert isinstance(rv, mel_air.Gap)
        z = mel_air.pickup(model, t, d, "calm", None, p)
        assert rv.start == z.start
        np.testing.assert_array_equal(rv.energy, z.energy)
        assert rv.energy.dtype == np.float32
        assert np.isfinite(rv.energy).all()
        assert rv.start >= a - 1 and rv.start + len(rv.energy) <= a + 18
        assert 0 < rv.energy.sum(1).max() <= 2.25001
        np.testing.assert_array_equal(rv.energy[[0, -1]], 0)
        for tag in ("serious", "focused", "neutral", "unknown"):
            assert mel_air.pickup(model, t, d, tag, None, p) is None
        assert mel_air.pickup(model, t, d[:-1], "calm", None, p) is None
        assert mel_air.pickup(model, t, d, "calm", None, p[:-2]) is None
        assert mel_air.pickup(model, t, d, "calm", None, p * 0) is None
        assert mel_air.pickup(model, t, d, "calm", None, p + np.nan) is None
        q[:, 1] = 1
        assert mel_air.pickup(model, t, d, "calm", None, p) is None
    with patch.object(mel_air, "CHANCE", 0):
        assert mel_air.pickup(model, t, d, "joy", None, p) is None


def test_widest_gap_wins_and_silent_edges_are_guarded():
    plain = "он уже уехал. нам нужно успеть! я позвоню после игры."
    spans = np.full(len(plain), 7)
    spans[plain.index("!")] = 12
    e = np.zeros(spans.sum(), "f")
    v = np.zeros_like(e)
    choices = []
    for mark in ".!":
        i = plain.index(mark)
        a = int(spans[:i].sum())
        b = a + int(spans[i : i + 2].sum())
        e[a:b] = -48
        choices.append((a, b))
    candidates = list(mel_air.candidates(plain, spans, e, v))
    assert [row[1:] for row in candidates] == choices
    assert max(candidates)[1:] == choices[1]
    for a, b in choices:
        v[(a + b) // 2] = 0.5
    assert not list(mel_air.candidates(plain, spans, e, v))


class FakeVocoder:
    def render(self, mel):
        y = mel.mean(1)
        taps = np.ones(2 * RADIUS + 1, "f") / (2 * RADIUS + 1)
        y = np.convolve(np.pad(y, RADIUS), taps, "valid")
        return np.repeat(y[:-1] + y[1:], HOP)


@pytest.mark.parametrize("batch", [7, 24, 56, 64, 122])
def test_vocoder_variant_crossfades_only_within_exact_gap(batch):
    rng = np.random.default_rng(9220)
    mel = rng.normal(-4, 0.2, (203, 100)).astype("f")
    copy = mel.copy()
    pause = mel_air.Gap(108, np.full((21, 100), 0.001, "f"))
    raw = FakeVocoder().render(mel)
    out = []
    for start in range(0, len(mel) - 1, batch):
        end = min(start + batch, len(mel) - 1)
        left = max(0, start - RADIUS - 1)
        right = min(len(mel), end + RADIUS + 2)
        x = mel[left:right]
        y = mel_air.render(
            FakeVocoder(), x, FakeVocoder().render(x), left, start, end, pause
        )
        out.append(y[(start - left) * HOP : (end - left) * HOP])
    pcm = np.concatenate(out)
    expected = mel_air.render(FakeVocoder(), mel, raw.copy(), 0, 0, len(mel) - 1, pause)
    np.testing.assert_array_equal(expected, pcm)
    np.testing.assert_array_equal(raw[: 108 * HOP + 1], pcm[: 108 * HOP + 1])
    np.testing.assert_array_equal(raw[129 * HOP - 1 :], pcm[129 * HOP - 1 :])
    assert not np.array_equal(pcm, raw)
    np.testing.assert_array_equal(mel, copy)


def test_real_voice_breath_does_not_leak_after_cancellation(tmp_path):
    src = Path("runs/mel90-base")
    if not (src / "mel/flow.onnx").is_file():
        pytest.skip("requires cl15 speech assets")
    try:
        for name in ("mel", "accent.bin"):
            (tmp_path / name).symlink_to(
                (src / name).resolve(), target_is_directory=name == "mel"
            )
    except OSError:
        pytest.skip("cannot link local voice")
    for f in Path("models").glob("voice_*.npz"):
        shutil.copyfile(f, tmp_path / f.name)
    v = DesktopVoice(tmp_path, threads=1)
    v.fast_cpu = False
    _, style, t, rate = next(board())
    dry, _, _, _ = play(v, t, style, rate, "dry")
    wet, active, _, _ = play(v, t, style, rate, "optional")
    assert len(active) == 1
    assert local(dry, wet, *active[0])["outside_pcm"] == 0
    stop = Event()
    it = v.stream(t, style, rate, cancel=stop.is_set, expression={"breath": True})
    head = next(it)
    np.testing.assert_array_equal(wet[: len(head)], head)
    stop.set()
    assert not list(it)
    np.testing.assert_array_equal(np.concatenate(list(v.stream(t, style, rate))), dry)

    # Even a disjoint edit changes the absolute gap coordinates. Favour
    # the same row deletion as the dry signal and suppress the pickup.
    def shorten(plain, spans, *args, **kwargs):
        return np.arange(int(spans.sum()) - 4)

    with (
        patch.object(mel_pacing, "quiet_rows", shorten),
        patch.object(v, "pacing", "phrase"),
    ):
        normal, *_ = play(v, t, style, rate, "dry")
        with_air, active, *_ = play(v, t, style, rate, "optional")
        assert len(normal) < len(dry) and not active
        np.testing.assert_array_equal(normal, with_air)
    with patch.object(mel_air, "CHANCE", 1.0):
        for line, opt in (
            (t, {"mode": "angry"}),
            (t, {"mode": "elated"}),
            (t.replace("Закрой", "Закро́й"), {}),
            (t, {"prior_mark": ","}),
        ):
            plain = np.concatenate(list(v.stream(line, style, rate, **opt)))
            enabled = np.concatenate(
                list(v.stream(line, style, rate, expression={"breath": True}, **opt))
            )
            np.testing.assert_array_equal(plain, enabled)
