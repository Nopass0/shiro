"""Second-pass ARC rules tested on independent constructed examples only."""

from __future__ import annotations

from itertools import combinations

import numpy as np
import pytest

from shira import arc
from shira import arc_rules as rules


def _search(pairs, query):
    train = [{"input": a, "output": b} for a, b in pairs]
    return arc._Search(*arc._validated(train, query), float("inf"), lambda: False)


def _has(search, wanted):
    return any(
        np.array_equal(candidate.output, wanted) for candidate in search.found.values()
    )


def test_largest_rectangles_match_exhaustive_scan():
    random = np.random.default_rng(17)
    for _ in range(75):
        a = random.integers(0, 2, size=tuple(random.integers(1, 7, 2)), dtype=np.uint8)
        for side in (1, 2, 3):
            found, boxes = rules._largest(a, 0, side)
            areas = {}
            for y, v in combinations(range(a.shape[0] + 1), 2):
                for x, u in combinations(range(a.shape[1] + 1), 2):
                    if min(v - y, u - x) >= side and not a[y:v, x:u].any():
                        areas[y, x, v, u] = (v - y) * (u - x)
            assert found == max(areas.values(), default=0)
            assert set(boxes) == {
                bounds for bounds, area in areas.items() if area == found
            }


def test_overlapping_and_disjoint_squares_are_distinct():
    rows = np.array([[0, 0, 0], [0, 0, 0], [1, 0, 0]], np.uint8)
    assert np.array_equal(rules._squares(rows, 0, 2), rows == 0)
    assert rules._squares(rows, 0, 2, True).sum() == 4
    assert not rules._squares(rows, 0, 3).any()
    assert not rules._squares(rows, 0, 4).any()


def _overlay(seed, order=(1, 3, 0, 2), colors=(1, 2, 3, 4)):
    rng = np.random.default_rng(seed)
    layers = np.zeros((4, 5, 6), np.uint8)
    for i, c in enumerate(colors):
        layers[i, rng.random((5, 6)) < 0.39] = c
    # Include evidence for all pairwise precedence constraints.
    for j, (a, b) in enumerate(combinations(range(4), 2)):
        layers[:, 0, j] = 0
        layers[a, 0, j] = colors[a]
        layers[b, 0, j] = colors[b]
    x = layers.reshape(2, 2, 5, 6).transpose(0, 2, 1, 3).reshape(10, 12)
    y = np.zeros((5, 6), np.uint8)
    for i in reversed(order):
        y[layers[i] != 0] = layers[i, layers[i] != 0]
    return x, y


def test_arbitrary_layer_precedence_new_palette_and_first_pass_preserved():
    patterns = [_overlay(i) for i in (31, 7, 80)]
    query, want = _overlay(19, colors=(6, 7, 8, 9))
    old = _search(patterns, query)
    assert old.run(base_only=True) == []
    search = _search(patterns, query)
    assert rules._layer_order(search, lambda g: 0) == [1, 3, 0, 2]
    assert search.run()
    assert _has(search, want)
    for g, y in zip(search.observed, search.ys, strict=True):
        replay = _search(patterns, g.a)
        rules._panorama(replay)
        assert _has(replay, y)


def test_contradictory_layer_order_is_rejected():
    pairs = [_overlay(1), _overlay(2, order=(3, 1, 0, 2))]
    search = _search(pairs, _overlay(3)[0])
    assert rules._layer_order(search, lambda g: 0) is None


def _marks(points, color, shape):
    base = np.zeros(shape, np.uint8)
    for y, x in points:
        base[y, x] = color
    painted = base.copy()
    for y, x in points:
        for dy, dx in ((-1, 0), (1, 1), (0, -2)):
            if (
                0 <= y + dy < shape[0]
                and 0 <= x + dx < shape[1]
                and not base[y + dy, x + dx]
            ):
                painted[y + dy, x + dx] = color
    return base, painted


def test_stencil_is_translation_invariant_and_clips_at_edges():
    train = [_marks([(2, 3), (6, 6)], 2, (9, 9)), _marks([(3, 4)], 6, (7, 9))]
    q, want = _marks([(0, 0), (4, 6), (8, 9)], 4, (9, 10))
    s = _search(train, q)
    rules._stencils(s)
    assert _has(s, want)
    assert np.array_equal(q, s.query.a)
    assert np.array_equal(s.observed[0].a, train[0][0])


def test_offsets_need_multiple_distinct_examples():
    single = _marks([(2, 3)], 5, (7, 8))
    s = _search([single, single], np.zeros((3, 4), np.uint8))
    assert rules._fit_stencil(s, lambda g: 0, lambda g: g.a != 0) is None
    other = _marks([(2, 5)], 5, (7, 8))
    other[1][3, 6] = 0
    s = _search([single, other], single[0])
    rules._stencils(s)
    assert not s.found


def _scale(colors):
    a = np.array([[c, 0] for c in colors], np.uint8)
    return a, np.kron(a, np.ones((len(colors), len(colors)), np.uint8))


def test_variable_scaling_tracks_number_of_foreground_colors():
    train = [_scale([2, 5]), _scale([1, 6, 2])]
    query, want = _scale([9, 5, 2, 8])
    search = _search(train, query)
    rules._tally(search)
    assert _has(search, want)
    assert rules._resize(query, 8, 8) is None


def test_second_pass_cancellation_clears_partial_answers(monkeypatch):
    sample = _overlay(4)
    query, _ = _overlay(40)
    search = _search([sample, _overlay(18)], query)
    monkeypatch.setattr(arc, "_GROUPS", (arc._extended,))
    search.cancel = lambda: bool(search.found)
    assert search.run() == []
    assert search.cancelled and not search.complete and not search.found


def test_no_extra_search_for_existing_hypothesis(monkeypatch):
    def forbidden(_):
        pytest.fail("Secondary search must leave first-pass answers untouched")

    monkeypatch.setattr(rules, "extend", forbidden)
    a = np.array([[3, 4, 5], [1, 2, 3]], np.uint8)
    s = _search([(a, a)], a)
    assert s.run()


def test_prototype_magnification_with_clipping():
    # A lone colored unit marks the right end of a horizontal stripe.
    a = np.zeros((8, 8), np.uint8)
    a[1, 1:4] = [5, 5, 7]
    a[5:7, 3:5] = 7
    answer = a.copy()
    answer[5:7, :3] = 5
    g = arc._View(a)
    assert np.array_equal(rules._complete(g, 0, True, False), answer)


def test_sparse_program_works_with_a_movable_rule_and_new_colors():
    from shira.arc_programs import learn

    def pattern(n, p, q, c):
        a = np.zeros((n, n + 1), np.uint8)
        a[p, 0] = a[p, -1] = a[q, -1] = c
        b = a.copy()
        b[p, :] = c
        return a, b

    cases = [pattern(6, 1, 4, 3), pattern(7, 5, 3, 6), pattern(8, 4, 0, 7)]
    query, answer = pattern(9, 3, 7, 8)
    search = _search(cases, query)
    learn(search, verify=True)
    assert _has(search, answer)


def test_sparse_program_rejects_observations_supported_by_one_example_only():
    from shira.arc_programs import learn

    a = np.array([[0, 1, 0], [0, 1, 0], [0, 0, 0]], np.uint8)
    b = a.copy()
    b[0, 0] = 4
    blank = np.zeros_like(a)
    search = _search([(a, b), (blank, blank)], a[::-1])
    learn(search, verify=True)
    assert not search.found


def test_sparse_program_bounded_on_extreme_inputs_and_stops_immediately():
    from shira.arc_programs import learn

    line = np.arange(30, dtype=np.uint8).reshape(30, 1) % 10
    cases = [(line, line[::-1]), (line.T, line.T[:, ::-1])]
    s = _search(cases, [[8]])
    s.cancel = lambda: True
    with pytest.raises(arc._Stop):
        learn(s)
    s.cancel = lambda: False
    learn(s)
    large = np.tile(line, (1, 30))
    s = _search([(large, large[::-1])] * 7, [[1]])
    learn(s)
    assert not s.found


def test_inner_split_is_reproducible_disjoint_and_order_independent():
    from bench.arc_programs import split

    keys = {str(i): None for i in range(320)}
    fit, check = split(keys)
    assert len(fit) == 240 and len(check) == 80 and set(fit).isdisjoint(check)
    assert split(dict(reversed(list(keys.items())))) == (fit, check)
    assert set(fit) | set(check) == set(keys)


def test_external_benchmark_defers_labels_until_predictions_are_locked(tmp_path):
    from bench import arc_external

    class Guard(dict):
        scored = False

        def __getitem__(self, key):
            if key == "output":
                assert self.scored
            return super().__getitem__(key)

    tasks = [
        {
            "train": [{"input": [[1, 2]], "output": [[1, 2]]}],
            "test": [Guard(input=[[1, 2]], output=[[1, 2]]) for _ in range(3)],
        }
    ]
    assert len(arc_external._key(tasks[0])) == 32
    locked = arc_external.solve(tasks, None)
    Guard.scored = True
    report = arc_external.score(tasks, locked)
    assert report["verified"]["top1"] == {"tasks": 1, "questions": 3}
    bad = tmp_path / "wrong.tar.gz"
    bad.write_bytes(b"not the expected archive")
    with pytest.raises(ValueError):
        arc_external.dataset(bad)


def test_external_benchmark_requires_every_grid_and_keeps_abstentions():
    from bench import arc_external

    tasks = [{"test": [{"output": [[1]]} for _ in range(3)]}]
    x, y = (np.array([[n]], np.uint8) for n in (1, 2))
    guesses = [
        [
            {"pass": 0, "guesses": (x,)},
            {"pass": 1, "guesses": (y, x)},
            {"pass": 2, "guesses": (x,)},
        ]
    ]
    scores = arc_external.score(tasks, guesses)
    assert scores["base"]["abstained"] == 2
    assert scores["two_pass"]["top2"] == {"tasks": 0, "questions": 2}
    assert scores["verified"]["top1"] == {"tasks": 0, "questions": 2}
    assert scores["verified"]["top2"] == {"tasks": 1, "questions": 3}


def test_runtime_packets_omit_answers_and_refuse_misaligned_results():
    from bench import arc_runtime

    data = {
        "example": {
            "train": [{"input": [[1]], "output": [[1]]}],
            "test": [
                {"input": [[2]], "output": [[2]]},
                {"input": [[3]], "output": [[3]]},
            ],
        }
    }
    messages = arc_runtime.packets(data)
    for i, packet in enumerate(messages, 1):
        assert packet["ticket"] == i
        assert set(packet) == {"ticket", "op", "train", "input"}
        assert packet["input"] == [[i + 1]]
    report = {
        "results": [
            {"complete": True, "ms": 1.2, "guesses": [packet["input"]]}
            for packet in messages
        ],
        "requests_sha256": arc_runtime._digest(messages),
    }
    assert arc_runtime.score(data, report)["top1"] == 1
    data["example"]["test"].reverse()
    with pytest.raises(ValueError):
        arc_runtime.score(data, report)
