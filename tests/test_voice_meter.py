"""The metrical probe must protect timing references and split isolation."""

import json

import numpy as np
import pytest

from bench.voice_clock import digest
from bench.voice_meter_data import calculate, chunks, pack, phones
from shira.mel import letters


def archive(folder, takes):
    rng = np.random.default_rng(91)
    buffers = {k: [] for k in ("x", "h", "target", "d")}
    text, group, part = [], [], []
    for value, kind, split in takes:
        _, h = letters(value)
        text.append(value.replace("+", ""))
        group.append(kind)
        part.append(split)
        n = len(h)
        d = rng.integers(3, 14, n, dtype=np.uint8)
        h = h.astype("f2")
        for k, z in {
            "x": rng.normal(size=(n, 256)).astype("f2"),
            "h": h,
            "target": d + np.uint8(1),
            "d": d,
        }.items():
            buffers[k].append(z)
    start = np.cumsum([0, *map(len, text)])
    path = folder / "test.npz"
    np.savez(
        path,
        part=part,
        group=group,
        style=["calm"] * len(part),
        txt=text,
        id=np.arange(len(part)),
        confidence=[0.86] * len(part),
        start=start,
        **{k: np.concatenate(v) for k, v in buffers.items()},
    )
    (folder / "index.json").write_text(
        json.dumps([[path.name, int(start[-1]), len(part), digest(path)]])
    )
    return path


def test_meter_uses_original_stress_and_preposition_edges():
    text = "ты под под+ушкой?"
    _, h = letters(text)
    plain = text.replace("+", "")
    d = np.full(len(plain), 7, "f")
    m, word = phones(plain, h, d)
    assert m.shape == (len(d), 93)
    assert word[5] == word[6] and word[6] != word[7]
    assert m[5, 15] == 1 and m[7, 15] == 0
    assert m[6, 23] == 1 and m[7, 24] == 1
    assert h[10, 2] and not h[4, 2]
    assert np.isfinite(m).all()


def test_cache_tampering_and_canonical_cross_split(tmp_path):
    path = archive(
        tmp_path,
        [("ч+ёрный кот.", "direct", "dev"), ("ч+ерный кот!", "shards", "train")],
    )
    with pytest.raises(ValueError, match="split"):
        list(chunks(tmp_path))
    path.write_bytes(b"mismatch")
    with pytest.raises(ValueError, match="cached"):
        list(chunks(tmp_path))


def test_numpy_and_torch_residual_agree_before_rounding(tmp_path):
    torch = pytest.importorskip("torch")
    from bench.voice_meter_fit import MODES, Clock, batch, compute

    archive(
        tmp_path,
        [
            ("пойдем к рек+е.", "direct", "train"),
            ("за окн+ом растёт берёза.", "shards", "train"),
        ],
    )
    rows = list(chunks(tmp_path))
    data = list(pack(tmp_path))
    with torch.random.fork_rng():
        torch.manual_seed(17)
        net = Clock(meta=rows[0][5].shape[1])
        torch.nn.init.normal_(net.g, std=0.2)
    params = {k: v.detach().numpy() for k, v in net.named_parameters()}
    assert sum(v.size for v in params.values()) == 4289
    inputs = batch(
        [
            (torch.from_numpy(x), torch.tensor(ids, dtype=torch.long), 1.0)
            for x, ids, _ in data
        ]
    )
    for key in MODES:
        net.zero_grad()
        objective, states = compute(net, *inputs, key)
        assert torch.isfinite(objective)
        objective.backward()
        assert all(
            p.grad is not None and torch.isfinite(p.grad).all()
            for p in net.parameters()
        )
        for i, (t, h, x, d, *_) in enumerate(rows):
            delta = calculate(t, h, x, d, params)
            assert delta[-1] == 0
            assert np.max(abs(delta)) <= 3.36
            np.testing.assert_allclose(
                d + delta, states[0][i, : len(d)].detach().numpy(), atol=0.0015
            )
