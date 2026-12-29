import itertools
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
import pytest

from shira.letter_beam import ALPHABET, BLANK, SPACE, AcousticLanguage, paths, text


def brute(rows, labels):
    out = defaultdict(float)
    for path in itertools.product(labels, repeat=len(rows)):
        collapsed = bytes(
            c for i, c in enumerate(path) if c != BLANK and (not i or c != path[i - 1])
        )
        seq = collapsed.strip(bytes([SPACE]))
        out[seq] += math.prod(math.exp(rows[i, c]) for i, c in enumerate(path))
    peak = max(out.values())
    return {s: math.log(v / peak) for s, v in out.items()}


@pytest.mark.parametrize("alphabet", [(0, 1, BLANK), (SPACE, 2, BLANK)])
def test_small_unpruned_beam_agrees_with_exact_marginal(alphabet):
    rng = np.random.default_rng(801)
    for length in range(1, 6):
        rows = np.full((length, 35), -1000.0)
        rows[:, alphabet] = np.log(rng.uniform(0.1, 0.9, (length, len(alphabet))))
        check = rows.copy()
        found = dict(paths(rows, width=64, cutoff=10))
        exact = brute(rows, alphabet)
        assert found.keys() == exact.keys()
        for k, v in found.items():
            assert v == pytest.approx(exact[k], abs=1e-9)
        assert np.array_equal(rows, check)


def test_blank_is_a_boundary_for_doubles_and_does_not_add_letters():
    rows = np.full((8, 35), -10000.0)
    rows[range(8), [BLANK, 0, 0, BLANK, 0, SPACE, SPACE, BLANK]] = 0
    assert paths(rows) == [(b"\x00\x00", 0)]
    assert text(paths(rows)[0][0]) == "аа"
    assert paths(np.empty((0, 35))) == [(b"", 0)]
    assert len(ALPHABET) == 34


@pytest.mark.parametrize("shape", [(1, 34), (3, 35, 1), (1101, 35)])
def test_size_limit(shape):
    with pytest.raises(ValueError):
        paths(np.zeros(shape))


def test_nonfinite_or_empty_beam_is_refused():
    with pytest.raises(ValueError):
        paths(np.array([[np.nan] * 35]))
    with pytest.raises(ValueError):
        paths(np.zeros((1, 35)), 0)


def test_expanded_embedding_table_equals_dense_score():
    model = Path("models/letters.npz")
    lm = AcousticLanguage(model)
    with np.load(model, allow_pickle=False) as z:
        emb, w1, b1, w2, b2, w3, b3 = (z[f"p{i}"].astype(np.float64) for i in range(7))
    words = [b"", b"\1\2\3", bytes(range(34)), b"\1\2\4", b"\1\2\3"]
    expected = []
    for word in words:
        seq = bytes([BLANK]) * 9 + word + bytes([SPACE])
        total = 0.0
        for j in range(9, len(seq)):
            x = emb[list(seq[j - 9 : j])].reshape(-1)
            y = np.maximum(0, w1 @ x + b1)
            z = w3 @ np.maximum(0, w2 @ y + b2) + b3
            total += z[seq[j]] - np.logaddexp.reduce(z)
        expected.append(total)
    assert np.allclose(lm.evaluate(words), expected, rtol=2e-6, atol=1e-5)
    assert lm.evaluate([]).size == 0
