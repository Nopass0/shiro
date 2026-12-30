from __future__ import annotations

import copy

import pytest
import torch

from shira.optim import ShiraStep, state_bytes
from shira.packed_step import PackedStep, decode, encode


@pytest.mark.parametrize("width", [1, 2, 20, 63, 64, 65, 126, 193, 312, 999])
def test_refit_preserves_sum_and_never_worsens_squared_error(width):
    gen = torch.Generator().manual_seed(88)
    x = torch.randn(8, width, generator=gen)
    x[0] = 0
    x[1] = -1.5
    x[2].mul_(1e-5)
    x[3, ::7].mul_(13)
    x[4] = 7.0
    direct = encode(x, affine=False)
    packed = encode(x)
    assert direct[0].dtype == torch.uint8
    assert torch.equal(packed[0], direct[0])
    assert packed[0].shape == (8, (width + 1) // 2)
    first = decode(*direct, width)
    second = decode(*packed, width)
    assert torch.isfinite(second).all()
    for off in range(0, width, 64):
        s = slice(off, off + 64)
        a = (x[:, s] - first[:, s]).square().sum(1)
        b = (x[:, s] - second[:, s]).square().sum(1)
        assert torch.all(b <= a + 5e-5 + 1e-5 * a)
        assert torch.allclose(x[:, s].mean(1), second[:, s].mean(1), atol=2e-6)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_checkpoint_dormant_rows_and_new_gradient(dtype):
    torch.manual_seed(391)
    p = torch.nn.Parameter(torch.randn(3, 91, dtype=dtype))
    opt = PackedStep([p], lr=0.07, block=32)
    p.grad = torch.randn_like(p)
    opt.step()
    check = copy.deepcopy(opt.state_dict())
    q = torch.nn.Parameter(p.detach().clone())
    restored = PackedStep([q])
    restored.load_state_dict(check)
    for _ in range(8):
        before = p.detach().clone().float()
        grad = torch.randn_like(p)
        grad[0] = 0
        p.grad = grad
        q.grad = grad.clone()
        opt.step()
        restored.step()
        assert torch.equal(p, q)
        change = before - p.detach().float()
        assert (grad.float() * change).sum(1)[1:].min() > 0
        assert change[0].abs().max() == 0
    assert restored.state[q]["bits"].dtype == torch.uint8
    assert restored.state[q]["scale"].dtype == torch.float32


def test_actual_state_has_only_two_codes_per_byte_plus_row_statistics():
    p = torch.nn.Parameter(torch.zeros(120, 312))
    o = PackedStep([p])
    s = ShiraStep([p])
    p.grad = torch.ones_like(p)
    o.step()
    s.step()
    assert state_bytes(o) == 120 * 156 + 120 * 5 * 8 + 4 * (120 + 312)
    assert state_bytes(o) < state_bytes(s) / 2
    assert not o.state[p]["bits"].is_floating_point()


def test_singleton_shape_zero_and_invalid_width():
    p = torch.nn.Parameter(torch.tensor(3.0))
    with pytest.raises(ValueError):
        PackedStep([p], block=3)
    opt = PackedStep([p], affine=False)
    opt.step()
    for _ in range(3):
        p.grad = torch.zeros_like(p)
        opt.step()
    assert p.item() == 3.0
    p.grad = torch.tensor(-1.0)
    opt.step()
    assert p.item() > 3.0
