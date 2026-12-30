"""End-to-end sanity checks on frozen-head speech supervision."""

import numpy as np
import torch

from bench.voice_coast_fit import D
from bench.voice_coda_fit import TAPER, change, geometry_loss
from bench.voice_coda_targets import LEFT, RIGHT, WINDOW, aligned, geometry
from shira.mel import stretch


def test_windows_align_to_last_letter_without_right_word_or_preceding_prefix():
    for n in (4, 11):
        d = np.full(7, n, dtype="i8")
        d[-1] = 9
        raw = np.r_[2, d]
        k = raw[:-1].sum()
        # Later letters begin with a loud peak. Smaller dip inside the actual
        # space should leave all frames through the third quiet one.
        mel = np.ones((raw.sum() + 7, 100), dtype=np.uint8)
        mel[:k] = 135
        mel[k + 3 :] = 242
        x, region = aligned({"mel": mel, "dur": raw}, 7, 9, d)
        assert x.shape == (WINDOW, 100) and x.dtype == np.uint8
        assert region[:LEFT].sum() == min(LEFT, 6 * n)
        assert np.all(x[:LEFT][region[:LEFT]] == 135)
        assert region[LEFT:].sum() == 3 and np.max(x[LEFT:]) == 1
        i, p, mask = geometry(d)
        ids, ref = stretch(d)
        out = slice(max(0, LEFT - 6 * n), WINDOW)
        src = slice(max(0, 6 * n - LEFT), 6 * n + RIGHT)
        np.testing.assert_array_equal(i[out], ids[src])
        np.testing.assert_array_equal(p[out], ref[src])
        assert np.all(mask >= region)


def test_observed_loss_ignores_all_masked_values():
    src = torch.ones((1, WINDOW, 100))
    ref = src.clone()
    ref[:, LEFT:] = 0.0
    info = {
        "idx": torch.full((1, WINDOW), 5),
        "region": (torch.arange(WINDOW) < LEFT)[None],
    }
    assert all(t.item() == 0.0 for t in geometry_loss(src, ref, info))
    ref[:, LEFT - 1] = 0.0
    assert all(t.item() > 0.0 for t in geometry_loss(src, ref, info))


def test_changes_keep_prefix_frozen_and_have_a_valid_gradient():
    y = torch.ones((2, 7, D + 1), requires_grad=True)
    original = torch.zeros((2, 7, D))
    mask = torch.ones((2, 7))
    mask[0, :4] = 0
    z, delta = change(original, y, {"active": mask})
    assert not z[0, :4].count_nonzero() and not z[1, :2].count_nonzero()
    assert torch.allclose(z[1, :, 0], torch.tensor(TAPER))
    assert z.shape == original.shape and not original.count_nonzero()
    z.sum().backward()
    assert (
        torch.allclose(y.grad[..., :D], delta) and not y.grad[..., -1].count_nonzero()
    )
