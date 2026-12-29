"""Streaming causal inputs and transition evaluation on two artificial recordings."""

import copy
import json

import numpy as np
import pytest
import torch

from bench.motion_cue import INPUTS, stack, target
from bench.motion_early import Criterion, edge_counts, jitter, match, ratios
from bench.train_motion import batch_data, episodes, fit_step
from shira.motion import AUX, ROLL, WIDTH, targets, torch_model
from shira.optim import optimizer


def test_compact_training_is_identical_to_cast_before_batching(tmp_path):
    torch.manual_seed(8197)
    rng = np.random.default_rng(8)
    rows = []
    for i, n in enumerate((2 * ROLL, ROLL + 9, ROLL + 11)):
        meta = {"episode": f"c06/{i:05d}", "group": "c06", "part": "train"}
        x = rng.normal(size=(n, WIDTH)).astype("e")
        y = rng.integers(2, size=(n, AUX)).astype("f")
        y[:, -2:] -= 0.99
        rows.append((x, y))
        np.savez(
            tmp_path / f"c06-{i:05d}.npz",
            x=x,
            y=y,
            meta=np.frombuffer(json.dumps(meta).encode(), "B"),
        )
    x, y, aux, starts, _ = batch_data(tmp_path, "train", 0)
    assert x.dtype == np.float16
    full = np.concatenate([r[1] for r in episodes(tmp_path, "train")])
    assert full.nbytes == x.nbytes * 2
    assert np.array_equal(full, x)
    assert np.array_equal(aux, np.concatenate([targets(r[1]) for r in rows]))
    ids = np.repeat(np.arange(len(rows)), [len(r[0]) for r in rows])
    for _ in range(100):
        idx = jitter(starts, aux, rng)[:, None] + np.arange(ROLL)
        assert np.all(ids[idx] == ids[idx[:, :1]])
    a = torch_model(12, 10)
    b = copy.deepcopy(a)
    loss = []
    for inputs, net in ((x, a), (full, b)):
        opt = optimizer("shira", net.parameters(), 0.003)
        loss.append(
            fit_step(
                net,
                opt,
                (inputs[idx], y[idx], aux[idx]),
                0.65,
                True,
                0.25,
                Criterion(0.2, 0.1, 0.4, 0.3),
            )
        )
    assert abs(loss[1] - loss[0]) < 1e-7 and np.isfinite(loss[0])
    for p, q in zip(a.parameters(), b.parameters(), strict=True):
        torch.testing.assert_close(p, q, rtol=0, atol=0)


def test_edge_one_to_one_no_cross_boundary():
    assert match([1, 3], [2], 1) == 1
    assert match([1, 3, 7], [2, 4], 1) == 2
    assert match([1, 3, 7], [2, 4], 0) == 0
    with pytest.raises(ValueError):
        match([0], [0], -1)
    p = np.zeros((12, 4), bool)
    g = np.zeros_like(p)
    p[[1, 3, 5, 8], 0] = True
    g[[2, 7], 0] = True
    assert edge_counts(p, g, [0, 6])[:, 0, :].tolist() == [
        [0, 4, 2],
        [2, 4, 2],
        [2, 4, 2],
    ]
    p[8] = False
    g[0] = True
    # Tick 5 and tick 7 belong to different recordings, though just 100 ms apart.
    assert edge_counts(p, g, [0, 6])[2, 0, 0] == 1
    assert edge_counts(p, g, [0])[2, 0, 0] == 2
    assert np.isfinite(ratios(edge_counts(p, g, [0, 6]))).all()


def test_cue_features_do_not_use_or_wrap_future_frames():
    v = np.arange(INPUTS * 9, dtype="f").reshape(9, INPUTS)
    a = stack(v)
    assert not a[0, INPUTS:].any()
    assert not a[1, INPUTS * 2 :].any()
    v[6:] += 9
    np.testing.assert_array_equal(a[:6], stack(v)[:6])
    y = np.zeros((4, AUX), "f")
    y[:, -1] = [-0.75, -0.74, 0.74, 0.75]
    assert target(y)[:, -2:].tolist() == [[1, 0], [0, 0], [0, 0], [0, 1]]


def test_expanded_is_disjoint_and_respects_the_publisher():
    from bench.motion_study import EXTRA, ORIGINAL, index

    examples = index({"o": ORIGINAL, "n": EXTRA})
    assert len(examples) == 459
    for part, count, n in [("train", 407, 1956360), ("dev", 40, 220734)]:
        sample = [r for _, r in examples.values() if r["part"] == part]
        assert len(sample) == count
        assert sum(r["count"] for r in sample) == n
    assert not any(
        group == "n" and row["fold"] == "test" for group, row in examples.values()
    )
    with pytest.raises(ValueError):
        index({"a": ORIGINAL, "b": ORIGINAL})


def test_reset_hysteresis_and_comparison_fail_closed():
    from bench.motion_study import compare, held, locked

    x = np.array([0.9, 0.41, 0.65, 0.54, 0.41, 0.81, 0.42, 0.19])
    np.testing.assert_array_equal(held(x, [0, 4], 0.4, 0.6), [0, 0, 1, 1, 0, 1, 1, 0])
    np.testing.assert_array_equal(
        held(x[:4], [0], 0.4, 0.6), held(x, [0, 4], 0.4, 0.6)[:4]
    )
    with pytest.raises(ValueError):
        held(x, [0], 0.6, 0.4)
    from pathlib import Path

    with pytest.raises(ValueError):
        locked(Path("reports/motion_test.json"), Path("models/motion.npz"))
    subset = {"episodes": [{"episode": "fake", "frames": 11, "triple": [0.6, 3, 4, 6]}]}
    a = {
        "part": "dev",
        "manifests": {},
        "combined": subset,
        "original": subset,
        "extra": subset,
    }
    b = copy.deepcopy(a)
    b["combined"]["episodes"][0]["triple"] = [0.5, 2, 2, 6]
    r = compare(a, b)
    assert r["combined"]["paired_effect"] == -0.1
    assert r["extra"]["worse_episodes"] == 1
    b["combined"]["episodes"][0]["frames"] += 1
    with pytest.raises(ValueError, match="misaligned"):
        compare(a, b)


def test_previous_motor_error_is_a_fixed_training_target():
    from shira.motion import MOTOR

    # One previous value affects the residual but receives no gradient. This
    # matters for an alternating error signal on two consecutive video frames.
    for rho in (-0.60, 0, 0.60):
        z = torch.zeros((1, 2, MOTOR), requires_grad=True)
        y = torch.zeros((1, 2, AUX))
        y[0, 1, 0] = 1.0
        value = Criterion(innovation=1.4, carry=rho)(z, y)
        (g,) = torch.autograd.grad(value, z)
        assert torch.isfinite(value) and torch.isfinite(g).all()
        assert torch.count_nonzero(g[0, 0]) == 0
        assert g[0, 1, 0].item() == pytest.approx(
            1.4 / 4 * 2 * (-0.5 - 0.5 * rho) * 0.25
        )


def test_delay_credit_uses_only_past_change_and_late_reaction():
    from shira.motion import MOTOR

    z = torch.zeros((1, 3, MOTOR), requires_grad=True)
    y = torch.zeros((1, 3, AUX))
    y[:, 1:, 0] = 1
    with torch.no_grad():
        z[0, 2, 0] = 2
    value = Criterion(delay=0.95)(z, y)
    g = torch.autograd.grad(value, z)[0]
    assert value > 0 and torch.isfinite(value)
    assert torch.count_nonzero(g) == 1 and g[0, 1, 0] < 0
    assert Criterion(delay=0.95)(z, torch.zeros_like(y)).item() == 0
    assert Criterion(delay=0.95)(-z, y).item() == 0
    # An episode cut before a future response carries no delay information.
    short = Criterion(delay=0.95)(z[:, :2], y[:, :2])
    assert torch.isfinite(short) and short.item() == 0


@pytest.mark.parametrize("sign", [-1, 1])
def test_rotating_and_jumping_are_scored_in_the_same_frame(sign):
    from bench.motion_early import overlap_loss
    from shira.motion import BINS, MOTOR

    y = torch.zeros(1, 10, AUX)
    y[:, :4, [0, 4]] = 1
    y[:, :4, -1] = 0.76 * sign  # Below quantization threshold but above 0.75 deg.
    z = torch.zeros(1, 10, MOTOR + AUX)
    z[..., [0, 4]] = -4
    z[:, :4, [0, 4]] = 4
    z[:, :4, 9 + BINS + 7 + 4 * sign] = 9
    z[:, 4:, 9 + BINS + 7] = 9
    good = overlap_loss(z, y, rest=0.08)
    wrong = z.clone()
    wrong[..., 9 + BINS : MOTOR] = torch.flip(wrong[..., 9 + BINS : MOTOR], [-1])
    assert good < overlap_loss(wrong, y, rest=0.08)
    assert good < overlap_loss(z.roll(2, dims=1), y, rest=0.08)
    simultaneous = z.clone()
    simultaneous[:, :4, 4] = -4
    simultaneous[:, 4:8, 4] = 4
    assert good < overlap_loss(simultaneous, y, rest=0.08)
    z.requires_grad_()
    overlap_loss(z, y, rest=0.08).backward()
    assert z.grad.isfinite().all()
    assert overlap_loss(z, torch.zeros_like(y), rest=0.08).isfinite()
    with pytest.raises(ValueError):
        overlap_loss(z, y, temp=0)
