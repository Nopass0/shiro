from pathlib import Path

import numpy as np
import pytest

from bench.prism import coast_report as evaluate
from bench.prism.steer import ACTIONS, COUNTS, INPUTS, MAGIC, batch


def test_disjoint_complete_paired_maps():
    dev, held = [set(evaluate.cases(part)) for part in ("dev", "held")]
    assert len(dev) == 2560 and len(held) == 3072
    a, b = [{k[0] for k in rows} for rows in (dev, held)]
    assert len(a) == 80 and len(b) == 96 and a.isdisjoint(b)
    assert (a | b).isdisjoint(range(2_181_000, 2_181_540))
    for seed, start, rate, method in held:
        assert (seed, 1 - start, rate, method) in held
        assert (seed, start, rate, "original") in held
        assert (seed, start, rate, "coast") in held


def test_weights_and_records(tmp_path):
    assert evaluate.WEIGHTS.stat().st_size == 4 + 4 * COUNTS and COUNTS == 8528
    assert evaluate.WEIGHTS.read_bytes()[:4] == MAGIC
    path = tmp_path / "sample.f32"
    z = np.zeros((2, INPUTS + ACTIONS), dtype="<f4")
    z[:, 73] = 1
    z.tofile(path)
    x, y = batch(path)
    assert x.shape == (2, INPUTS) and y.shape == (2, ACTIONS)
    z[1, -1] = 1
    z.tofile(path)
    with pytest.raises(ValueError):
        batch(path)
    z[1, 71] = 1
    z[0, 74] = 0.5
    z.tofile(path)
    with pytest.raises(ValueError):
        batch(path)
    z[:] = np.nan
    z.tofile(path)
    with pytest.raises(ValueError):
        batch(path)


def test_reject_partial_results():
    with pytest.raises(ValueError):
        evaluate.load_rows(b"seed,start,rate,method\n", "dev")
    assert Path("models/motion/prism.bin") in evaluate.FILES


def test_bootstrap_pairs_both_starts_by_map():
    rows = {}
    for k in ("original", "coast"):
        for i in range(12):
            for start in (0, 1):
                rows[i, start, "5", k] = {
                    "finish": 150 if start == (k == "coast") else 0,
                    "distance": 0.9,
                    "hits": 0,
                    "blocked": 0,
                }
    stats = evaluate.paired(rows, "original")
    assert stats["finish"] == {"delta": 0.0, "interval": [0.0, 0.0]}
    assert stats["wins"] == stats["losses"] == 12
