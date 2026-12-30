"""Streaming parity, score policies, isolation and waveform-free updates."""

from __future__ import annotations

import itertools

import numpy as np
import pytest
import torch

from bench.brake_compare import first, load
from bench.brake_fit import Net
from bench.brake_memory import score
from bench.brake_policies import archive
from bench.brake_transfer import check, loss, predict, read
from shira.brake import Brake
from shira.brake_memory import Memory, enroll, speech_band
from shira.prefix import DIM, PACKET, Mel, features


def snapshot(tmp_path, method="mean", count=1):
    paths = {}
    with torch.random.fork_rng():
        for i in range(count):
            torch.manual_seed(314 + i)
            path = tmp_path / f"initial{i}.npz"
            np.savez(path, **Net().arrays())
            paths[str(i)] = path
    out = tmp_path / "brake.npz"
    archive(out, {"method": method, "ids": list(paths), "cut": 3.2, "hold": 2}, paths)
    return out, [load(v) for v in paths.values()]


@pytest.mark.parametrize(("method", "n"), [("mean", 1), ("mean", 2), ("min", 2)])
def test_streaming_matches_training_over_multiple_ring_wraps(tmp_path, method, n):
    path, networks = snapshot(tmp_path, method, n)
    rng = np.random.default_rng(361)
    blocks = rng.integers(-20000, 20000, size=(143, PACKET), dtype="<i2")
    handler = Brake(path)
    actual = [handler.step(x) for x in blocks]
    x = torch.tensor(features(Mel().frames(blocks.reshape(-1)))).unsqueeze(0)
    with torch.inference_mode():
        out = np.array([m(x)[0].numpy() for m in networks])
    diff = out[:, :, 1] - out[:, :, 0]
    compare = diff.mean(0) if method == "mean" else diff.min(0)
    np.testing.assert_allclose(actual, compare, rtol=2.0e-5, atol=5.0e-6)
    handler.reset()
    np.testing.assert_array_equal(actual[:4], [handler.step(x) for x in blocks[:4]])
    assert handler.trigger(6.0, True) is False
    assert handler.trigger(6.0, False) is False
    assert not handler.trigger(float("nan"), True)
    assert not handler.trigger(7.0, True)
    assert handler.trigger(7.0, True)
    assert not handler.trigger(8.0, True)
    handler.reset()
    assert not handler.trigger(9.0, True)
    assert handler.trigger(7.0, True)
    for bad in (np.zeros(PACKET, "f"), np.zeros((1, PACKET), "<i2"), np.zeros(8, "i2")):
        with pytest.raises(ValueError):
            handler.step(bad)


def test_unknown_brake_is_inert(tmp_path):
    assert Brake.optional(tmp_path) is None
    path, _nets = snapshot(tmp_path)
    assert Brake.optional(tmp_path) is not None
    with np.load(path, allow_pickle=False) as f:
        values = {k: f[k] for k in f}
    for key, z in (
        ("hold", np.int32(0)),
        ("method", np.float32(1)),
        ("cut", np.float32(np.nan)),
        ("m0_head", np.array([0.0])),
        ("m0_w2", np.full_like(values["m0_w2"], np.inf)),
    ):
        np.savez(path, **{**values, key: z})
        assert Brake.optional(tmp_path) is None
    path.write_bytes(b"PK\x03\x04")
    assert Brake.optional(tmp_path) is None


def test_cut_does_not_count_two_separate_bursts():
    d = {
        "mask": np.array([[0, 1, 1, 1, 1], [1, 1, 0, 1, 1], [0, 1, 1, 1, 1]], bool),
        "first": np.zeros(3),
        "target": np.array([1, 0, 0], bool),
        "kind": np.array(["a", "b", "b"]),
        "dt": np.tile([32.0, 64.0, 96.0, 128.0, 160.0], (3, 1)),
        "duration": np.array([160.0, 100.0, 100.0]),
    }
    z = np.array([[4, 4, 4, 0, 0], [0, 4, 4, 4, 0], [4, 1, 2, 4, 4]], "f")
    r = check(d, z, 2, 3, details=True)
    assert r["correct"] == 1 and r["false"] == 1 and r["p50"] == 96
    assert r["detail"]["b"]["false"] == 1
    t, bad = first(d, z, 3, 2)
    assert t[0] == 96 and np.isnan(t[1:]).all() and bad.tolist() == [False, False, True]


def test_feature_replay_cuts_hidden_state_at_vad_end(tmp_path):
    path, models = snapshot(tmp_path)
    path2 = tmp_path / "trace.npz"
    wave = np.random.default_rng(78).integers(-7000, 7000, (51, PACKET), dtype="<i2")
    splits = [0, 10, 15, 46, 51]
    speech = np.full(51, 3, "u2")
    resets = np.zeros(51, bool)
    resets[splits[:-1]] = True
    x = np.concatenate(
        [Mel().frames(wave[i:j].ravel()) for i, j in itertools.pairwise(splits)]
    )
    np.savez(
        path2,
        x=x,
        n=np.array([15, 36]),
        speech=speech,
        reset=resets,
        kind=np.array(["a", "b"]),
        first=np.zeros(2),
        target=np.array([True, False]),
    )
    d = read(path2)
    y = predict(models[0], d)
    model = Brake(path)
    actual = []
    for flag, packet in zip(resets, wave, strict=True):
        if flag:
            model.reset()
        actual.append(model.step(packet))
    np.testing.assert_allclose(np.r_[y[0, :15], y[1]], actual, atol=8e-6)


def test_positive_and_negative_peaks_have_finite_gradients():
    rng = np.random.default_rng(518)
    model = Net()
    x = torch.tensor(rng.normal(size=(2, 56, DIM)), dtype=torch.float32)
    data = (
        x,
        torch.full((2,), 310.0),
        torch.full((2,), 340.0),
        torch.tensor([True, False]),
        [(np.array([0]), 2), (np.array([1]), 3)],
        [],
    )
    for kind in ("frames", "peak"):
        model.zero_grad(set_to_none=True)
        cost = loss(model, data, rng, kind)
        assert torch.isfinite(cost) and cost > 0
        cost.backward()
        assert all(
            p.grad is not None and torch.isfinite(p.grad).all()
            for p in model.parameters()
        )


def sample(seed):
    x = np.zeros(20 * PACKET, "<i2")
    x[3 * PACKET : 13 * PACKET] = np.random.default_rng(seed).integers(
        -10000, 10000, 10 * PACKET, dtype="<i2"
    )
    return x


def test_enrollment_score_is_causal_and_resettable():
    x = sample(8)
    with pytest.raises(ValueError):
        enroll(np.zeros_like(x))
    m = Memory([(1, enroll(x)), (2, enroll(sample(33))), (0, enroll(sample(89)))])
    spec = Mel().frames(x)
    assert speech_band(spec).shape == (40, 21)
    r = score(m, [("stop", True, 0, spec, np.ones(20), np.array([1] + [0] * 19, bool))])
    y = np.concatenate([m.push(packet) for packet in x.reshape(-1, PACKET)])
    order = np.stack([y[:, m.labels == k].max(1) for k in (1, 2, 0)], axis=1)
    np.testing.assert_allclose(r[0][-1], order, atol=2e-6)
    assert order[:, 0].max() > 0.98
    m.reset()
    np.testing.assert_allclose(y[:2], m.push(x[:PACKET]), atol=2e-6)
    with pytest.raises(ValueError):
        m.push(x)
    with pytest.raises(ValueError):
        Memory([(3, enroll(x))])
