"""Numerical checks for the standalone, optional post-flow correction."""

import numpy as np
import pytest

from bench.voice_carrier import PARAMS, VERSION, Carrier, warp
from shira.mel_emphasis import SOURCE


def sample(seed=941, n=57):
    rng = np.random.default_rng(seed)
    params = {k: rng.normal(0, 0.07, shape).astype("f") for k, shape in PARAMS.items()}
    x = rng.normal(-2, 1.5, (n, 100)).clip(-10, 4).astype("f")
    q = rng.normal(0, 0.55, (n, 4)).astype("f")
    shift = rng.uniform(-2.3, 2.3, n).astype("f")
    shift[::4] = 0.0
    return params, x, q, shift


def test_carrier_has_no_frame_or_request_history():
    params, x, q, shift = sample()
    model = Carrier(SOURCE, params)
    y = model.restore(x, q, shift)
    assert y.shape == x.shape and y.dtype == np.float32 and np.isfinite(y).all()
    assert not np.array_equal(x, y)
    assert np.array_equal(y[::4], x[::4])
    windows = []
    for begin, end in [(0, 1), (1, 17), (17, 30), (30, len(x))]:
        sl = slice(begin, end)
        windows.append(model.restore(x[sl], q[sl], shift[sl]))
    np.testing.assert_allclose(y, np.vstack(windows), atol=2e-6, rtol=0)
    np.testing.assert_array_equal(model.restore(x, q, shift), y)
    assert model.restore(x, q, shift * 0.0) is x
    np.testing.assert_array_equal(model.restore(x, q, shift, 0), warp(x, shift))


@pytest.mark.parametrize(
    "issue", ["bad_model", "bad_q", "missing", "nan", "short", "large", "float64"]
)
def test_offline_profile_rejects_unsafe_movements(issue):
    params, x, q, shift = sample()
    if issue == "bad_q":
        q[0, 0] = np.inf
    elif issue == "missing":
        del params["A.bias"]
    elif issue == "nan":
        params["B.weight"][0, 1] = np.nan
    elif issue == "short":
        shift = shift[:-1]
    elif issue == "large":
        shift[2] = -5.0
    elif issue == "float64":
        x = x.astype(float)
    with pytest.raises(ValueError):
        Carrier("wrong" if issue == "bad_model" else SOURCE, params).restore(
            x, q, shift
        )


def test_profile_requires_matching_graph_and_version(tmp_path):
    path = tmp_path / "carrier.npz"
    assert Carrier.load(path, SOURCE) is None
    params, x, q, shift = sample()
    np.savez(path, version="other", source=SOURCE, **params)
    assert Carrier.load(path, SOURCE) is None
    np.savez(path, version=VERSION, source=SOURCE, **params)
    assert Carrier.load(path, SOURCE + "x") is None
    profile = Carrier.load(path, SOURCE)
    assert sum(int(a.size) for a in profile.weights.values()) == 289
    assert np.isfinite(profile.restore(x, q, shift)).all()


def test_training_renderer_matches_numpy():
    torch = pytest.importorskip("torch")
    from bench.voice_carrier_fit import Repair

    params, x, q, delta = sample(n=38)
    q[1::2] = q[::2]
    base = warp(x, delta)
    net = Repair()
    net.load_state_dict({k: torch.tensor(w) for k, w in params.items()})
    with torch.no_grad():
        training = net(
            torch.tensor(x[None]),
            torch.tensor(q[None, ::2]),
            torch.tensor(base[None]),
            torch.tensor(delta[None, :, None]),
        )[0].numpy()
    y = Carrier(SOURCE, params).restore(x, q, delta)
    np.testing.assert_allclose(y, training, rtol=0, atol=3e-6)


def test_known_pitch_target_monitors_coverage_and_gain():
    from bench.voice_carrier_eval import errors, target

    q = np.ones((41, 4), "f")
    movement = target(q, 81)
    assert movement.shape == (81,) and movement.dtype == np.float32
    assert np.max(abs(movement)) <= 2.55
    y = np.zeros(71)
    w = np.ones_like(y)
    shifted = np.interp(20 + 10 * np.arange(len(y)), np.arange(81) * 256 / 24, movement)
    w2 = w.copy()
    w2[:10] = 0
    result = errors((y, w, None), (shifted, w2, None), movement)
    assert result["error_st"] < 1e-6
    assert result["response"] == pytest.approx(1.0, abs=2e-4)
    assert result["coverage_percent"] == pytest.approx(100 * 61 / 71)
    with pytest.raises(ValueError):
        target(q, 83)


def test_paired_validation_rejects_missing_or_shuffled_rows():
    from bench.voice_carrier_eval import FIELDS, MODES, statistics

    rows = [
        {"index": i, "tag": tag, **dict.fromkeys(FIELDS, float(i))}
        for i in range(6)
        for tag in MODES
    ]
    assert statistics(rows, 6)["paired"]["C-B"]["self"]["delta"] == 0.0
    with pytest.raises(ValueError):
        statistics(rows[:-1], 6)
    rows[2], rows[5] = rows[5], rows[2]
    with pytest.raises(ValueError):
        statistics(rows, 6)
