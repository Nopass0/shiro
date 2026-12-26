"""One-window RGB visual planning. No mouse input or real user windows."""

from __future__ import annotations

import base64
import itertools
import json
import struct
from pathlib import Path

import numpy as np
import pytest

from bench.drag import (
    MODES,
    case_for,
    chain,
    manual_checks,
    snapshot,
    unframe,
    with_frame,
)
from scripts.drag_data import board, jigsaw, paint
from shira.drag import Drag, _assignment, _geometry, _score_layouts, _search

MODELS = Path(__file__).resolve().parents[1] / "models"


@pytest.fixture(scope="module")
def solver():
    return Drag(MODELS)


def assert_pairs(case, result):
    json.dumps(result, ensure_ascii=False, allow_nan=False)
    assert result["kind"] == case.kind
    assert result["status"] == "ready", result
    assert result["total"] == result["remaining"] == len(result["pairs"]) == case.n**2
    assert result["placed"] == 0 and result["placed_match"]
    assert result["move_match"] is None and 0 < result["confidence"] <= 1
    expected = set(range(case.n**2))
    for pair in result["pairs"]:
        a, b = case.identify(pair)
        assert a == b and a in expected
        expected.remove(a)
        for name, key in (("source_box", "start"), ("target_box", "end")):
            l, t, r, b = pair[name]
            x, y = pair[key]
            assert 0 < l < x < r < 1 and 0 < t < y < b < 1
        assert 0 <= pair["score"] <= 1
    assert not expected


@pytest.mark.parametrize("kind", MODES)
@pytest.mark.parametrize("n", (2, 3, 4))
@pytest.mark.parametrize("index", (0, 1, 2))
def test_solve_from_pixels_not_fixed_grid_index(solver, kind, n, index):
    case, _ = case_for(kind, n, 35520 + n * 61 + index, index, True)
    rgb = case.render()
    unused = rgb.copy()
    result = solver.solve_rgb(rgb)
    assert_pairs(case, result)
    np.testing.assert_array_equal(rgb, unused)
    # Counterfactual positions. Assignment must follow the visual content.
    case.sources = case.sources[::-1]
    if kind == "cards":
        case.targets = case.targets[1:] + case.targets[:1]
    changed = solver.solve_rgb(case.render(), mode=kind)
    assert_pairs(case, changed)
    assert changed["pairs"] != result["pairs"]


@pytest.mark.parametrize("kind", MODES)
def test_real_png_boundary_and_incremental_observations(solver, kind):
    case, _ = case_for(kind, 3, 13091, 1, True)
    reason, completed, times = chain(solver, case)
    assert reason == "done"
    assert sorted(completed) == list(range(9))
    assert len(times) == 10


@pytest.mark.parametrize("kind", MODES)
@pytest.mark.parametrize("scale", (0.81, 1.31))
def test_fractional_scale_and_mild_brightness_changes(solver, kind, scale):
    case, _ = case_for(kind, 3, 45011, 1, True)
    rgb = case.render(scale=scale, brightness=11, source_light=-5, noise=1)
    assert_pairs(case, solver.solve_rgb(rgb, mode=kind))


@pytest.mark.parametrize("kind", MODES)
def test_wrong_move_stale_frame_and_wrong_fragment(solver, kind):
    case, _ = case_for(kind, 3, 38861, 1, True)
    frame = case.render()
    response = solver.solve_rgb(frame, mode=kind)
    first = case.identify(response["pairs"][0])[0]
    other = (first + 3) % 9
    for changed in (
        frame,
        case.render([other]),
        case.render([first], wrong={first: other}),
    ):
        result = solver.solve_rgb(changed, mode=kind, before=frame)
        assert result["status"] == "ask" and not result["pairs"]
        assert result["move_match"] is False
    valid = solver.solve_rgb(case.render([first]), mode=kind, before=frame)
    assert valid["placed"] == 1 and valid["remaining"] == 8 and valid["move_match"]
    assert valid["placed_match"]


def test_jigsaw_verifies_locked_cells_without_using_a_reference(solver):
    pic = paint(np.random.default_rng(53781), "terrain", 3)
    case = jigsaw(63642, 3, "normal", pic)
    partial = solver.solve_rgb(case.render([0, 4, 7]), mode="jigsaw")
    assert partial["placed_match"] and partial["remaining"] == 6
    assert all(i == j for i, j in map(case.identify, partial["pairs"]))
    wrong = case.render([0, 4, 7], wrong={0: 4, 4: 0})
    result = solver.solve_rgb(wrong, mode="jigsaw")
    assert result["status"] == "ask" and result["placed_match"] is False
    assert not result["pairs"]


def test_hand_covered_target_and_shuffled_panel(solver):
    case = board(174, "puzzle", 3, "normal", "terrain")
    first = case.render()
    x, y, r, _ = case.targets[0]
    first[y : y + 6, x:r] = 0
    assert solver.solve_rgb(first)["status"] == "ask"
    original = case.render()
    i, _ = case.identify(solver.solve_rgb(original)["pairs"][0])
    case.sources = [(l + 12, t, r + 12, b) for l, t, r, b in case.sources]
    result = solver.solve_rgb(case.render([i]), before=original)
    assert result["status"] == "ask" and not result["move_match"]
    assert not result["pairs"]


def test_duplicate_and_loop_checks(solver):
    assert "unsafe" not in manual_checks(solver).values()
    repeated = np.full((288, 288, 3), [92, 144, 123], np.uint8)
    case = jigsaw(9332, 3, "reverse", repeated)
    result = solver.solve_rgb(case.render(), mode="jigsaw")
    assert result["reason"] == "ambiguous" and not result["pairs"]


def test_no_initial_card_positions_are_inferred_from_green_alone(solver):
    case = board(773, "cards", 4)
    result = solver.solve_rgb(case.render([0, 1]), mode="cards")
    assert result["status"] == "ask" and result["placed_match"] is None
    assert result["reason"] == "initial" and not result["pairs"]


def test_stop_check_during_search_and_missing_weights(solver, monkeypatch):
    case, _ = case_for("jigsaw", 4, 47123, 1, True)
    rgb = case.render()
    calls = 0

    def interrupted():
        nonlocal calls
        calls += 1
        return calls >= 19

    result = solver.solve_rgb(rgb, mode="jigsaw", cancel=interrupted)
    assert result["reason"] == "cancelled" and not result["pairs"]
    monkeypatch.setattr(solver, "seams", None)
    assert solver.solve_rgb(rgb, mode="jigsaw")["reason"] == "no_model"


def test_disallowed_and_invalid_snapshots(solver):
    case = board(993)
    rgb = case.render()
    frame = snapshot(with_frame(rgb))
    initial = solver.solve(frame)
    i, j = case.identify(unframe(initial["pairs"][0], rgb))
    assert i == j
    win = frame["win"]
    for invalid in (
        {},
        frame | {"protected": True},
        frame | {"focus": "password"},
        frame | {"win": win | {"app": "powershell.exe"}},
        frame | {"win": win | {"rect": [0, 0, 3, 8]}},
    ):
        r = solver.solve(invalid)
        assert r["status"] == "blocked" and not r["pairs"]
    assert (
        solver.solve(frame | {"win": win | {"pid": 111}}, before=frame)["reason"]
        == "window_changed"
    )
    oversized = bytearray(base64.b64decode(frame["pixels"]))
    oversized[16:20] = struct.pack(">I", 4096)
    for data in ("invalid%", base64.b64encode(oversized).decode(), None):
        assert not solver.solve(frame | {"pixels": data})["pairs"]
    for bad in (rgb.astype(np.float32), rgb[:, :, 0], rgb[:48], None):
        assert solver.solve_rgb(bad)["reason"] == "image"
    assert solver.solve(frame, mode="cards")["reason"] == "mode"
    assert solver.solve(frame, mode="other")["reason"] == "mode"


def test_small_assignment_and_seam_search_match_exhaustive_solution():
    rng = np.random.default_rng(65529)
    for size in range(1, 7):
        objective = rng.random((size, size))
        pred = _assignment(objective)
        winner = min(
            itertools.permutations(range(size)),
            key=lambda p: sum(objective[i, v] for i, v in enumerate(p)),
        )
        assert pred == list(winner)
    for fixed in ([], [0], [0, 2], [0, 2, 3], list(range(4))):
        matrix = rng.normal(size=(2, 4, 4)).astype(np.float32)
        options, values = _search(matrix, fixed, lambda: False)
        exact = np.array(
            [
                p
                for p in itertools.permutations(range(4))
                if all(p[item] == 4 - len(fixed) + i for i, item in enumerate(fixed))
            ]
        )
        optimum = _score_layouts(matrix, exact, _geometry(2)).max()
        assert values.max() == pytest.approx(optimum)
        assert set(options[values.argmax()]) == set(range(4))
