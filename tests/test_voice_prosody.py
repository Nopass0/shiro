"""Check the private-data-free math for the cl15 paired contour profile."""

import dataclasses
from pathlib import Path

import numpy as np
import pytest

from bench.voice_prosody import DIMS, SIZES, VERSION, Prosody, design, mean
from shira.mel import letters
from shira.mel_dialogue import Dialogue
from shira.mel_emphasis import SOURCE


def weights():
    rng = np.random.default_rng(17)
    result = {}
    for name, shape in SIZES.items():
        result[name + ".weight"] = rng.normal(0, 0.05, shape).astype("f")
        result[name + ".bias"] = rng.normal(0, 0.05, shape[:1]).astype("f")
    return result


def sample():
    rng = np.random.default_rng(732)
    text = "а т+ы?"
    plain = text.replace("+", "")
    hints = letters(text)[1]
    spans = np.array([12, 0, 5, 7, 3], "i4")
    n = (int(spans.sum()) + 1) // 2
    cond = rng.normal(size=(1, n, 256)).astype("f")
    prior = rng.normal(size=(1, n, 200)).astype("f")
    dialogue = Dialogue.load(Path("models/voice_dialogue.npz"), SOURCE)
    return dialogue, "playful", plain, hints, spans, cond, prior


def test_clock_handles_zero_and_odd_spans_and_explicit_stress():
    d, style, text, h, spans, c, _ = sample()
    q = d.estimate(c)
    x = design(style, text, h, spans, q)
    assert x.shape == (14, DIMS)
    orig = np.repeat(np.arange(len(h)), spans)[::2]
    np.testing.assert_array_equal(x[:, 4:16], h[orig])
    assert x[:, 6].sum() == 3
    for invalid in (spans[:-1], -spans, spans * 0, spans + 2, spans.astype("f")):
        with pytest.raises(ValueError, match="clock"):
            design(style, text, h, invalid, q)
    for invalid in (q[:, :-1], q[:-1], np.full_like(q, np.inf)):
        with pytest.raises(ValueError, match="clock"):
            design(style, text, h, spans, invalid)


@pytest.mark.parametrize("length", [1, 2, 5, 96])
@pytest.mark.parametrize("radius", [1, 4, 15])
def test_means_at_edges(length, radius):
    x = np.arange(length * 4, dtype=np.float32).reshape(-1, 4)
    short = [x[max(0, i - radius) : i + radius + 1].mean(0) for i in range(length)]
    padded = np.pad(x, ((radius, radius), (0, 0)), mode="edge")
    repeat = [padded[i : i + radius * 2 + 1].mean(0) for i in range(length)]
    np.testing.assert_allclose(mean(x, radius), short)
    np.testing.assert_allclose(mean(x, radius, repeat=True), repeat)


def test_invalid_weights_never_change_a_different_graph(tmp_path):
    path = tmp_path / "voice_prosody.npz"
    assert Prosody.load(path, SOURCE) is None
    w = weights()
    np.savez(path, version=VERSION, source=SOURCE, **w)
    profile = Prosody.load(path, SOURCE)
    assert Prosody.load(path, "0" * 64) is None
    np.savez(path, version="unrelated", source=SOURCE, **w)
    assert Prosody.load(path, SOURCE) is None
    d, style, text, h, spans, c, p = sample()
    for alt, mix, colour in (
        (d, 0, 0),
        (dataclasses.replace(d, source="0" * 64), 1, 1),
    ):
        cc, pp = profile.adjust(
            alt, style, text, h, spans, c, p, mix=mix, colour=colour
        )
        assert cc is c and pp is p
    for value in (-0.01, np.nan, 1.01):
        with pytest.raises(ValueError):
            profile.adjust(*sample(), mix=value)
    for bad in (np.array([0]), w["head.bias"] * np.nan, w["head.bias"].astype("f8")):
        with pytest.raises(ValueError, match="weights"):
            Prosody(SOURCE, {**w, "head.bias": bad})


def test_numpy_profile_matches_gradient_model_without_torch_at_runtime():
    torch = pytest.importorskip("torch")
    from bench.voice_prosody_fit import Transfer

    d, style, text, h, spans, c, p = sample()
    w = weights()
    q = d.estimate(c)
    x = design(style, text, h, spans, q)
    originals = (c.copy(), p.copy())
    with torch.random.fork_rng(devices=[]):
        net = Transfer()
        net.load_state_dict({key: torch.from_numpy(a) for key, a in w.items()})
        inputs = {
            "x": x[None],
            "q": q[None],
            "m": np.ones((1, len(q), 1), "f"),
            "c": c,
            "p": p,
        }
        result = net({k: torch.from_numpy(v) for k, v in inputs.items()})
        (result[0].square().sum() + result[1].square().sum()).backward()
        assert all(torch.isfinite(a.grad).all() for a in net.parameters())
        predicted = Prosody(SOURCE, w).adjust(d, style, text, h, spans, c, p)
        for before, passed, ref, actual in zip(
            originals, (c, p), result[:2], predicted, strict=True
        ):
            np.testing.assert_array_equal(before, passed)
            np.testing.assert_allclose(ref.detach().numpy(), actual, atol=4e-6)
            assert actual.dtype == np.float32
            assert not np.array_equal(actual, passed)


def test_differentiable_periodicity_prefers_the_right_pitch_window():
    torch = pytest.importorskip("torch")
    from bench.voice_prosody_fit import autocorr

    x = torch.arange(8192, dtype=torch.float32)
    wave = torch.stack(
        [(x * 2 * np.pi * 245 / 24000).sin(), (x * 2 * np.pi * 101 / 24000).sin()]
    )
    wave.requires_grad_(True)
    state = torch.ones(2, 16, 4)
    state[:, :, 0] = 0
    conf, weight = autocorr(wave, state)
    assert conf.shape == weight.shape == (2, 15, 1)
    assert conf[0].mean() > 0.95
    assert conf[1].mean() < conf[0].mean() - 0.10
    (weight * conf).mean().backward()
    assert torch.isfinite(wave.grad).all()
    assert wave.grad.norm() > 0


def test_paired_prompts_group_both_recognition_offsets_before_bootstrap():
    from bench.voice_prosody_eval import ROWS, deltas, summary

    assert len({k for k, _, _ in ROWS}) == 48
    a = [
        {"key": "x", "words": 10, "errors": 0, "errors_220": 2},
        {"key": "y", "words": 5, "errors": 1, "errors_220": 0},
    ]
    for row in a:
        row.update(
            f0_hz=200,
            span_st=8.0,
            hnr_db=None,
            timbre=0.7,
            within=0.6,
            weak_core_pct=1,
            longest_pause_ms=350,
        )
    b = [dict(a[0], errors=1, errors_220=1), dict(a[1], errors=1, errors_220=1)]
    result = deltas(a, b)
    assert result == deltas(a, b)
    assert result["wer_pc"]["delta"] == round(100 / 30, 5)
    assert result["wer_pc"]["ci95"] == [0.0, 10.0]
    assert "hnr_db" not in result
    with pytest.raises(ValueError, match="mismatched"):
        deltas(a, b[::-1])
    with pytest.raises(ValueError, match="incomplete"):
        summary([], None, 0)
