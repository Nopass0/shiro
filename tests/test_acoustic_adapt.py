import json
import math

import numpy as np
import torch

from shira.nano_train_model import Examples, prompt_consistency
from shira.train_nano import evaluate


def examples(tmp_path):
    labels = ["studio-1-10", "studio-1-06", "pick04-03", "a", "b", "c", "d"]
    splits = ["train"] * 3 + ["valid"] * 3 + ["validation2"]
    rows = [
        [n, i % 4, split, [19 + i]] for i, (n, split) in enumerate(zip(labels, splits))
    ]
    meta = dict(prefix=[22], after=[30], suffix=[31], examples=rows)
    x = {
        f"a{i}": np.full((2 + i, 16), i + 1, dtype=np.int32) for i in range(len(labels))
    }
    path = tmp_path / "ds.npz"
    np.savez(path, manifest=np.frombuffer(json.dumps(meta).encode(), np.uint8), **x)
    return Examples(path)


def test_references_are_distinct_train_only_and_frames_match(tmp_path):
    ds = examples(tmp_path)
    assert ds.n_styles == 4 and ds.newval == [6]
    ids = ds.train + ds.val + ds.newval
    for jitter in (0, 1, 0.5):
        pairs = ds.views(ids, jitter, True)
        for (j, a), (i, b) in zip(pairs, pairs[len(ids) :]):
            assert i == j and len({i, a, b}) == 3 and a in ds.train and b in ds.train
    x, s, row, t, y, keep = ds.batch(ids, "cpu", paired=True, stride=2)
    for item in (y, s, keep):
        p, q = item.chunk(2)
        assert torch.equal(p, q)
    assert not torch.equal(*x.chunk(2))
    assert (x[row, t, 0] == 6).sum() == 2 * len(ids)


def test_js_symmetry_same_prompt_bound_and_gradient():
    generator = torch.Generator().manual_seed(19)
    z = torch.randn(20, 6, 133, generator=generator, requires_grad=True)
    mask = torch.tensor([1, 1, 0, 1, 1, 0, 1, 1, 1, 0] * 2)
    a, b = z.chunk(2)
    value = prompt_consistency(z, mask)
    assert 0 < value < math.log(2)
    assert torch.allclose(value, prompt_consistency(torch.cat([b, a]), mask))
    assert abs(float(prompt_consistency(torch.cat([b, b]), mask).detach())) < 2e-7
    value.backward()
    assert torch.isfinite(z.grad).all() and z.grad.abs().sum() > 0
    assert not z.grad[~mask.bool()].any()
    assert not z.grad[:, 4:].any()


def test_validation_is_invariant_to_final_batch_size(tmp_path):
    class Net:
        device = "cpu"

        def eval(self):
            pass

        def train(self):
            pass

        def __call__(self, x, s, row, t, y, stop, k):
            v = y[stop.bool(), :k].float().mean(0)
            return v, stop.float().mean(), 1 - stop.float().mean()

    ds = examples(tmp_path)
    results = [
        evaluate(Net(), ds, ds.val, bs, 2, 1, torch.tensor([0.4, 0.6]))
        for bs in (1, 2, 3)
    ]
    for key in results[0]:
        assert np.allclose([r[key] for r in results], results[0][key], atol=1e-6)
