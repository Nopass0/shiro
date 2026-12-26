"""The propagation adapters may see labels of demonstrations only."""

from pathlib import Path

import numpy as np
import pytest

from bench import arc_transfer as transfer
from shira import arc
from shira.train_recursion import DIRECTIONS, Recursor, generate

WEIGHTS = Path("models/recursion.npz")


@pytest.mark.parametrize("mask", range(1, 16))
def test_bfs_and_network_match_procedural_examples(mask):
    cases = generate(np.random.default_rng(412 + mask), [mask])
    directions = [d for i, d in enumerate(DIRECTIONS) if mask & (1 << i)]
    result = transfer.bfs(cases.question[0], directions)
    assert np.array_equal(result, cases.answer[0])
    if WEIGHTS.is_file():
        net = Recursor(WEIGHTS)
        answer, depth = transfer.recurse(net, cases.examples[0], cases.question)
        assert 1 <= depth <= 64
        assert np.array_equal(answer, cases.answer)


def _pair(a, b):
    return {"input": a, "output": b}


def _search(training, question):
    return arc._Search(*arc._validated(training, question), float("inf"), lambda: False)


def test_multiple_sizes_and_palette_roles():
    examples = [
        _pair([[4, 7, 7, 8], [8, 8, 7, 8]], [[4, 4, 4, 8], [8, 8, 4, 8]]),
        _pair([[8, 8, 8], [7, 4, 7], [7, 7, 8]], [[8, 8, 8], [4, 4, 4], [4, 4, 8]]),
    ]
    scenes = list(
        transfer.scenes(_search(examples, [[7, 8, 7, 7, 4], [7, 8, 8, 8, 8]]))
    )
    assert scenes
    guesses = [grid.tolist() for view in scenes for grid in transfer.classical(view)]
    assert [[7, 8, 4, 4, 4], [7, 8, 8, 8, 8]] in guesses


def test_no_query_before_full_demonstration_check():
    # A deterministic fill cannot produce two different grids from the same input.
    x = [[0, 1, 0], [0, 1, 0], [2, 1, 0]]
    examples = [
        _pair(x, [[2, 1, 0], [2, 1, 0], [2, 1, 0]]),
        _pair(x, [[2, 1, 2], [2, 1, 2], [2, 1, 2]]),
    ]
    scenes = list(transfer.scenes(_search(examples, x)))
    assert scenes
    assert not any(list(transfer.classical(view)) for view in scenes)
    if WEIGHTS.is_file():
        net = Recursor(WEIGHTS)
        assert not any(list(transfer.neural(net, view)) for view in scenes)


def test_role_adapter_rejects_shape_changes():
    s = _search([_pair([[2, 2]], [[2]])], [[3, 3]])
    assert not list(transfer.scenes(s))
