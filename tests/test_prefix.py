"""Incremental parity, end-of-speech boundaries and absence of action side effects."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from bench.preview_fit import Net, array
from shira.duplex import Front
from shira.prefix import PACKET, Mel, Preview, Step, accept, features


def test_stft_has_no_lookahead_and_reset_matches_new_stream():
    pcm = np.random.default_rng(1391).integers(-25000, 24000, PACKET * 77, dtype="<i2")
    mel = Mel()
    many = features(mel.frames(pcm))
    mel.reset()
    actual = np.concatenate([features(mel.frames(x)) for x in pcm.reshape(-1, PACKET)])
    np.testing.assert_allclose(actual, many, atol=2e-5)
    np.testing.assert_allclose(
        many[:7], features(Mel().frames(pcm[: 7 * PACKET])), atol=2e-5
    )
    with pytest.raises(ValueError):
        mel.frames(pcm[:-1])


def test_causal_ring_matches_trained_torch_and_reset_after_many_wraps():
    torch.manual_seed(38411)
    model = Net().eval()
    pcm = np.random.default_rng(21).integers(-1700, 2200, PACKET * 257, dtype="<i2")
    x = features(Mel().frames(pcm))
    predictor = Step(array(model))
    for data in (x, x[31:], x[:2]):
        predictor.reset()
        expected = model(torch.tensor(data[None])).detach().softmax(-1).numpy()[0]
        y = np.stack([predictor.push(z) for z in data])
        np.testing.assert_allclose(y, expected, atol=2e-5)
    bad = array(model)
    bad["b1"][4] = np.nan
    with pytest.raises(ValueError):
        Step(bad)


def test_hold_resets_when_confidence_or_voice_drops_and_never_predicts_stop():
    p = np.zeros(13, dtype="f")
    for k in range(13):
        p.fill(0)
        p[k] = 1.0
        assert accept(p, 0.93, 1, 0, 0, False) == (0, 0, None)
        if k in [0, 1]:
            assert accept(p, 0.93, 1, 1, 3, True) == (0, 0, None)
            continue
        assert accept(p, 0.93, 2, k, 1, True) == (k, 2, (k, 1.0))
        assert accept(p, 0.93, 2, k - 1, 1, True) == (k, 1, None)
        p[k] = 0.91
        assert accept(p, 0.93, 2, k, 3, True) == (0, 0, None)


def test_packaged_preview():
    m = Preview(Path("models/preview.npz"))
    assert 1 <= len(m.ensemble) <= 2
    for _ in range(76):
        assert m.push(np.zeros(PACKET, "<i2"), False) is None
    m.reset()
    assert not m.sent and all(model.count == 0 for model in m.ensemble)


def test_subtitles_never_enter_decoder_control_or_override_a_later_stop(
    monkeypatch, tmp_path
):
    monkeypatch.setattr(
        "shira.duplex.Activity",
        lambda _: SimpleNamespace(
            reset=lambda: None, probability=lambda x: float(x[0] > 0)
        ),
    )

    def play(with_hint):
        events, jobs = [], []
        words = iter([0, 0, 1, 1, 0, 0, 0, 0, 0, 0])
        monkeypatch.setattr(
            "shira.duplex.Spotter",
            lambda _: SimpleNamespace(
                reset=lambda: None, push=lambda _: (next(words), 1.0)
            ),
        )
        pipe = Front(Path("."), tmp_path, events.append, jobs.append, lambda *_: None)
        if with_hint:
            pipe.preview = SimpleNamespace(
                reset=lambda: None,
                push=lambda x, enabled: (3, 0.999) if enabled else None,
            )
        for i in range(27):
            pipe.packet(np.full(PACKET, 1300 if i < 16 else 0, "<i2"))
        return events, jobs

    prev, a = play(False)
    new, b = play(True)
    assert prev == [e for e in new if not e.get("provisional")]
    assert any(e["event"] == "keyword" and e["code"] == 3 for e in new)
    assert any(e["event"] == "stop" for e in new)
    for x, y in zip(a, b, strict=True):
        assert x[:2] == y[:2]
        np.testing.assert_array_equal(x[2], y[2])
    assert a[-1][-1] == (1, False)
