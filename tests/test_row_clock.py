from __future__ import annotations

from copy import deepcopy

import pytest

torch = pytest.importorskip("torch")

from shira.optim import state_bytes
from shira.row_clock import RowClock, clip_rows, collect_rows, direction


def coo(keys, vals, shape=(7, 3)):
    return torch.sparse_coo_tensor(
        torch.tensor([keys]), torch.tensor(vals, dtype=torch.float32), shape
    )


@pytest.mark.parametrize("packing", ["float", "int8", "bf16"])
def test_clock_updates_exactly_the_nonzero_rows_after_summing_duplicate_tokens(packing):
    p, q = [torch.nn.Parameter(torch.zeros(7, 3)) for _ in range(2)]
    a, b = [RowClock([w], packing=packing) for w in [p, q]]
    stream = [
        coo([1, 6, 1, 6, 0], [[1, 2, 3], [2, -3, 0], [2, 0, 1], [-2, 3, 0], [0, 0, 0]]),
        coo([0, 4, 4], [[1, 0, 0], [1, 1, 1], [1, 2, 3]]),
        coo([0, 6, 0], [[1, 0, 2], [1, 2, 3], [-1, 0, -2]]),
        coo([1, 4], [[-1, 2, 3], [5, 3, 0]]),
    ]
    for g in stream:
        p.grad = g
        q.grad = g.to_dense()
        n1, n2 = [clip_rows([w], 0.2) for w in (p, q)]
        assert n1 == pytest.approx(n2) and n1 > 0.2
        assert p.grad.is_coalesced()
        assert torch.linalg.vector_norm(p.grad.values()).item() == pytest.approx(
            0.2, abs=1e-6
        )
        a.step()
        b.step()
        torch.testing.assert_close(p, q)
    assert a.state[p]["age"].flatten().tolist() == [1, 2, 0, 0, 2, 0, 1]
    assert torch.count_nonzero(a.state[p]["m"][2:4]) == 0
    if packing == "int8":
        assert state_bytes(a) == p.numel() + 16 * 7


def test_collect_rows_does_not_duplicate_an_equal_and_opposite_pair():
    g = coo([3, 5, 3], [[1, 2, 0], [3, 4, 5], [-1, -2, 0]])
    k, rows = collect_rows(g)
    assert k.tolist() == [5] and rows.tolist() == [[3.0, 4.0, 5.0]]
    with pytest.raises(ValueError):
        collect_rows(g.to_dense())
    bad = coo([0], [[float("nan"), 0, 1]])
    p = torch.nn.Parameter(torch.zeros(7, 3))
    p.grad = bad
    with pytest.raises(ValueError, match="nonfinite"):
        clip_rows([p], 1.0)


@pytest.mark.parametrize("packing", ["float", "int8", "bf16"])
def test_restart_preserves_clock_signed_codes_and_live_rows(packing):
    p = torch.nn.Parameter(torch.zeros((4, 2)))
    q = torch.nn.Parameter(p.detach().clone())
    a = RowClock([p], packing=packing, response=0.3)
    b = RowClock([q], packing="float")
    p.grad = torch.tensor([[-0.5, 0.3], [1.5, -0.7], [0.7, 0.18], [0.0, 0.0]])
    a.step()
    a.state[p]["age"][0, 0] = 8388609
    q.data.copy_(p.data)
    b.load_state_dict(deepcopy(a.state_dict()))
    assert b.state[q]["age"][0, 0].item() == 8388609
    assert b.state[q]["m"].dtype == a.state[p]["m"].dtype
    old = deepcopy(a.state[p])
    q.grad = p.grad = torch.tensor([[-0.5, 0.3], [0.0, 0.0], [0.0, 0.0], [1.0, 0.4]])
    a.step()
    b.step()
    torch.testing.assert_close(p, q, atol=0, rtol=0)
    for name, value in a.state[p].items():
        assert torch.equal(value, b.state[q][name])
        assert torch.equal(value[1:3], old[name][1:3])


def test_variable_gain_renormalizes_constant_rows_and_bounds_actual_displacement():
    gen = torch.Generator().manual_seed(301)
    for width in (1, 5, 64):
        g = torch.randn((75, width), generator=gen)
        histories = [
            torch.randn(g.shape, generator=gen) * 100,
            torch.full((75, 1), 0.5),
            torch.full((75, 1), 0.01),
            torch.ones(75, 1, dtype=torch.int32),
        ]
        d, *_ = direction(
            g, *histories, b1=0.9, b2=0.995, response=0.6, align=0.2, eps=1e-8, cap=0.75
        )
        assert (d.square().mean(1).sqrt() <= 0.750001).all()
        assert ((g * d).sum(1) > 0).all()
    h = RowClock(
        [p := torch.nn.Parameter(torch.zeros((3, 4)))],
        lr=0.1,
        packing="float",
        response=2.0,
    )
    p.grad = torch.tensor([[0.25] * 4, [-0.5] * 4, [0.0] * 4])
    for _ in range(9):
        h.step()
    torch.testing.assert_close(
        p, torch.tensor([[-0.9] * 4, [0.9] * 4, [0.0] * 4]), atol=2.0e-6, rtol=1e-6
    )


@pytest.mark.parametrize(
    "kw",
    [
        {"lr": 0.0},
        {"betas": (1.0, 0.99)},
        {"response": -1.0},
        {"packing": "4"},
        {"align": 2.0},
        {"cap": float("nan")},
        {"eps": 0},
    ],
)
def test_invalid_settings(kw):
    with pytest.raises(ValueError):
        RowClock([torch.nn.Parameter(torch.ones(2))], **kw)
