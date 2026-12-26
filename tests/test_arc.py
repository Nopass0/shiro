"""Replayable ARC checks using generated grids and the training directory only."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from scripts import arc_data
from shira import arc, train_arc
from shira.arc_task import ArcTask

ROOT = Path(__file__).resolve().parents[1]
DEMO = ROOT / "data" / "arc"
X = [[0, 1, 1], [0, 2, 3]]
Y = [[0, 0], [1, 2], [1, 3]]
Q = [[3, 4], [0, 5], [0, 6], [7, 1]]
Z = [[3, 0, 0, 7], [4, 5, 6, 1]]


def pairs():
    return [
        {"input": X, "output": Y},
        {"input": [[8, 9], [6, 3], [7, 2]], "output": [[8, 6, 7], [9, 3, 2]]},
    ]


def request():
    return {"op": "solve", "ticket": 17, "train": pairs(), "input": Q}


def test_unlabeled_query_and_reproducibility(tmp_path):
    first = arc.Solver(tmp_path)
    assert first.model is None
    payload = request()
    before = json.dumps(payload)
    a = first.solve(payload["train"], payload["input"])
    b = first.solve(payload["train"], payload["input"])
    assert json.dumps(payload) == before
    assert a.pop("elapsed_ms") >= 0 and b.pop("elapsed_ms") >= 0
    assert a == b and a["ok"] and a["complete"] and not a["ranker"]
    assert a["status"] == "solved" and a["output"] == Z
    assert a["matched"] == a["total"] == 2 and a["rule"]
    assert not list(tmp_path.iterdir())


def test_contradictory_pairs_do_not_give_a_partial_match():
    r = arc.Solver().solve([{"input": X, "output": X}, {"input": X, "output": Y}], Q)
    assert r["ok"] and r["complete"]
    assert r["status"] == "unknown" and r["output"] is None and not r["hypotheses"]
    assert r["matched"] == 0 and r["confidence"] == 0


def test_distinct_hypotheses_retain_exact_support_only():
    train = [{"input": [[0, 0], [0, 0]], "output": [[0, 0], [0, 0]]}]
    query = [[2, 3], [0, 2]]
    full = arc.Solver().solve(train, query, limit=5)["hypotheses"]
    assert 2 <= len(full) <= 5
    assert len({json.dumps(h["output"]) for h in full}) == len(full)
    for h in full:
        assert h["matched"] == h["total"] == 1 and 0 <= h["confidence"] < 1
        assert h["families"] <= h["variants"]
        assert arc._grid(h["output"]).max() <= 9
    assert arc.Solver().solve(train, query, limit=1)["hypotheses"] == full[:1]


def test_cancel_discards_already_matched_rules():
    calls = 0

    def cancel():
        nonlocal calls
        calls += 1
        return calls > 15

    a = arc.Solver().solve([{"input": X, "output": X}], Q, cancel=cancel)
    assert a["status"] == "cancelled" and not a["complete"] and a["checked"] > 0
    assert not a["hypotheses"] and a["output"] is None
    b = ArcTask().handle(request(), lambda: True)
    assert b["ticket"] == 17 and b["status"] == "cancelled" and b["checked"] == 0


def test_short_budget_marks_incomplete():
    ans = arc.Solver().solve(pairs(), Q, budget_ms=1e-9)
    assert ans["ok"] and not ans["complete"] and ans["status"] == "unknown"


@pytest.mark.parametrize(
    "bad",
    [
        [],
        [[]],
        [0],
        None,
        "1",
        [[10]],
        [[-1]],
        [[False]],
        [[1.0]],
        [[0, 1], [1]],
        [[0] * 31],
        [[0]] * 31,
        np.zeros((1, 1), np.float32),
        np.array([[-1]], np.int16),
        np.zeros((1, 1, 1), np.uint8),
        {"input": Q, "output": Z},
    ],
)
def test_bad_grid(bad):
    solver = arc.Solver()
    assert not solver.solve(pairs(), bad)["ok"]
    assert not solver.solve([{"input": bad, "output": Y}], Q)["ok"]
    assert not solver.solve([{"input": X, "output": bad}], Q)["ok"]


@pytest.mark.parametrize(
    "config",
    [
        {"limit": False},
        {"limit": 0},
        {"limit": 6},
        {"budget_ms": None},
        {"budget_ms": True},
        {"budget_ms": float("nan")},
        {"budget_ms": 0},
        {"budget_ms": 10001},
        {"cancel": 0},
    ],
)
def test_bad_settings(config):
    assert not arc.Solver().solve(pairs(), Q, **config)["ok"]


def test_train_size_bounds():
    for examples in ([], None, [1], pairs() * 11, [{"input": X}]):
        assert not arc.Solver().solve(examples, Q)["ok"]


def test_worker_declines_payloads_with_answers(monkeypatch):
    service = ArcTask()

    def forbidden(*args, **kwargs):
        pytest.fail("No payload containing extra fields may reach the solver")

    monkeypatch.setattr(service.solver, "solve", forbidden)
    for content in (
        None,
        [],
        {},
        {"op": "cancel"},
        request() | {"test": [{"input": Q, "output": Z}]},
        request() | {"id": "training-key"},
        request() | {"output": Z},
        request() | {"reference": Z},
        request() | {"ticket": True},
        request() | {"ticket": 0},
        request() | {"ticket": 1 << 64},
        request() | {"train": [pairs()[0] | {"test": Z}]},
        request() | {"train": []},
    ):
        assert not service.handle(content)["ok"]


def test_worker_matches_ticket_and_does_not_persist(tmp_path):
    service = ArcTask(tmp_path)
    answer = service.handle(request())
    assert answer["ticket"] == 17 and answer["output"] == Z
    assert json.loads(json.dumps(answer, allow_nan=False)) == answer
    second = service.handle(request() | {"ticket": 18, "input": []})
    assert second["ticket"] == 18 and not second["ok"] and not second["hypotheses"]
    assert not list(tmp_path.iterdir())


def _fake_weights(root, **changes):
    params = {name: np.zeros(shape, np.float32) for name, shape in arc._SHAPES.items()}
    params["version"] = np.array(arc.VERSION, np.int32)
    np.savez(root / arc.MODEL, **(params | changes))


def test_small_ranker_and_missing_or_broken_weights(tmp_path):
    _fake_weights(tmp_path)
    assert arc.Solver(tmp_path).solve(pairs(), Q)["ranker"]
    assert arc.Solver(tmp_path, learned=False).model is None
    for ex in (
        {"w1": np.array([0])},
        {"b1": np.full(arc.HIDDEN, np.nan, np.float32)},
        {"b2": np.array([101], np.float32)},
        {"version": np.array(arc.VERSION + 1, np.int32)},
    ):
        _fake_weights(tmp_path, **ex)
        assert arc.Solver(tmp_path).model is None
    for payload in [b"PK", b"a" * 65537, b"", b"PK\x03\x04"]:
        (tmp_path / arc.MODEL).write_bytes(payload)
        answer = arc.Solver(tmp_path).solve(pairs(), Q)
        assert answer["output"] == Z and not answer["ranker"]


def test_rule_grammar_and_color_transfer():
    # A consistent table may transfer a new ordinary color unchanged. A
    # scratch label without a learned substitution must never leak out.
    xs, ys, q = arc._validated([{"input": [[1, 0]], "output": [[2, 0]]}], [[1, 3]])
    s = arc._Search(xs, ys, q, float("inf"), lambda: False)
    s.test("palette", "known", lambda g: g.a)
    assert next(iter(s.found.values())).output.tolist() == [[2, 3]]
    s.test("palette", "hidden", lambda g: np.where(g.a == 3, 10, g.a))
    assert len(s.found) == 1 and next(iter(s.found.values())).variants == 1
    s.test("palette", "strict", lambda g: g.a, strict=True)
    assert len(s.found) == 1 and next(iter(s.found.values())).variants == 1


def test_small_exact_pixel_tree():
    examples = []
    for color, other in ((1, 2), (3, 4)):
        a = np.zeros((4, 5), np.uint8)
        a[::2, 1:3] = color
        a[1::2, ::2] = other
        b = a.copy()
        b[(a != 0) & (np.indices(a.shape)[0] % 2 == 0)] = 7
        examples.append({"input": a, "output": b})
    x, y, q = arc._validated(examples, [[0, 3, 3, 0], [4, 0, 4, 0], [0, 1, 1, 0]])
    s = arc._Search(x, y, q, float("inf"), lambda: False)
    arc._induce_tree(s)
    assert any(
        h.output.tolist() == [[0, 7, 7, 0], [4, 0, 4, 0], [0, 7, 7, 0]]
        for h in s.found.values()
    )


def test_only_demonstrations_fit_ranker():
    class Demonstrations(dict):
        def __getitem__(self, key):
            assert key == "train"
            return pairs()

    examples = list(train_arc._cases({"fitting": Demonstrations()}, 3, 812))
    assert len(examples) == 5 and sum(origin == 1 for origin, *_ in examples) == 3
    for source, index, train, hold in examples:
        assert train and "input" in hold and "output" in hold
        assert all(pair is not hold for pair in train)


def test_generate_and_train_tiny_ranker():
    data = train_arc.collect({"training": {"train": pairs()}}, 12, seed=4)
    assert data["attempts"].tolist() == [2, 12]
    assert set(data["source"].tolist()) == {0, 1}
    a = train_arc.fit(data, seed=42, epochs=3, validation=False)
    b = train_arc.fit(data, seed=42, epochs=3, validation=False)
    assert all(np.array_equal(a[k], b[k]) for k in a)
    assert np.isfinite(arc._logits(a, data["x"])).all()
    assert sum(array.size for array in a.values()) < 2500


def test_demo_files_are_well_formed_and_solved():
    assert {path.stem for path in DEMO.glob("*.json")} == set(arc_data.DEMO)
    assert len(arc_data.DEMO) == 12
    assert (DEMO / "NOTICE.txt").read_text("utf8") == arc_data.NOTICE
    engine = arc.Solver(ROOT / "models")
    for name in arc_data.DEMO:
        task = json.loads((DEMO / (name + ".json")).read_text("utf8"))
        assert len(task["test"]) == 1
        question = task["test"][0]
        report = engine.solve(task["train"], question["input"], budget_ms=5000)
        assert report["complete"] and report["output"] == question["output"], name


def test_source_scope_rejects_other_subsets_and_untrusted_files(tmp_path):
    with pytest.raises(ValueError):
        arc_data._members([], "other", arc_data.SEED)
    bogus = tmp_path / "archive.tgz"
    bogus.write_bytes(b"wrong source")
    with pytest.raises(ValueError):
        arc_data.load(path=bogus)


@pytest.mark.skipif(
    not (ROOT / arc_data.ARCHIVE).is_file(),
    reason="Pinned training archive not installed",
)
def test_disjoint_training_splits_and_unchanged_demos(tmp_path):
    path = ROOT / arc_data.ARCHIVE
    train, dev = (arc_data.load(group, path=path) for group in ["train", "dev"])
    assert len(train) == 320 and len(dev) == 80 and not (set(train) & set(dev))
    assert (
        arc_data.fingerprint(train)
        == "2ea6b151f80aa4c4956cb5c6e8c5a267afbfe03512ed12c58968fbad95d5dc2c"
    )
    assert (
        arc_data.fingerprint(dev)
        == "772b56910373bae76bf80cb67d04112d3199ca02836c77201844b43dfe8c2756"
    )
    assert set(arc_data.DEMO) <= set(train)
    arc_data.demo(tmp_path, path=path)
    for path in tmp_path.iterdir():
        assert path.read_bytes() == (DEMO / path.name).read_bytes()
