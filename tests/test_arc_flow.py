"""Independent grid checks. No official data, IDs, model downloads or network."""

import hashlib
from collections import deque
from pathlib import Path

import numpy as np
import pytest

from bench.arc_exercises import encode, files
from bench.arc_route_pairs import make
from shira import arc, arc_bits, arc_flow, arc_route
from shira.arc_task import ArcTask

MODELS = Path(__file__).resolve().parents[1] / "models"


def _components(a, bg, diag, mono):
    left = {tuple(int(t) for t in pt) for pt in np.argwhere(a != bg)}
    while left:
        p = min(left)
        left.remove(p)
        queue = deque([p])
        found = {p}
        while queue:
            y, x = queue.popleft()
            for dy, dx in arc.EIGHT if diag else arc.CROSS:
                q = y + dy, x + dx
                if q in left and (not mono or a[p] == a[q]):
                    queue.append(q)
                    left.remove(q)
                    found.add(q)
        yield int(a[p]), found


def test_random_components_and_holes_match_flood():
    rng = np.random.default_rng(290)
    for h, w in [(1, 1), (2, 19), (22, 1), (30, 30), (10, 7), (11, 13)]:
        for n in (1, 2, 4, 10):
            a = rng.integers(n, size=(h, w), dtype=np.uint8)
            for bg in (0, -1):
                for diag in (False, True):
                    for mono in (False, True):
                        pieces = arc._pieces(a, bg, diag, mono)
                        for p, (color, points) in zip(
                            pieces, _components(a, bg, diag, mono), strict=True
                        ):
                            assert p.color == color and p.area == len(points)
                            assert p.colors == len({a[idx] for idx in points})
                            assert p.border == any(
                                y in (0, h - 1) or x in (0, w - 1) for y, x in points
                            )
                            assert points == {
                                (p.top + y, p.left + x) for y, x in np.argwhere(p.mask)
                            }
                            assert np.array_equal(a[p.rect], p.crop)
            for mask in (a == 0, a > 1, a[:, ::-1] > 1, a.T % 2 == 1):
                expected = np.zeros_like(mask, bool)
                for _, points in _components(mask, True, False, True):
                    y, x = mask.shape
                    if all(0 < r < y - 1 and 0 < c < x - 1 for r, c in points):
                        for p in points:
                            expected[p] = True
                assert np.array_equal(arc._holes(mask), expected)


def test_source_validation_and_permutation_invariant_features(tmp_path):
    saved = arc_route.Route.read(MODELS)
    assert saved is not None and arc_route.Route.read(None) is None
    f = tmp_path / arc_route.MODEL
    assert arc_route.Route.read(tmp_path) is None
    raw = (MODELS / arc_route.MODEL).read_bytes()
    assert hashlib.sha256(raw).hexdigest() == arc_route.PIN
    f.write_bytes(raw[:-3] + b"xyz")
    assert arc_route.Route.read(tmp_path) is None
    for k in range(8):
        demo, (q, y) = make(0, k, 73)
        a = arc_route.describe(demo)
        assert (
            a.tobytes()
            == arc_bits.describe(demo).tobytes()
            == arc_bits.describe(demo[::-1]).tobytes()
        )

        def order(query, demo=demo):
            s = arc._Search(
                [p[0] for p in demo],
                [p[1] for p in demo],
                query,
                float("inf"),
                lambda: False,
            )
            return saved.order(s)

        target = order(q)
        assert target == order(y) == order(np.zeros((1, 1), np.uint8))
        assert sorted(target) == list(range(8))


@pytest.mark.parametrize("name,task", list(files()))
def test_two_queries_from_independent_reference(name, task):
    engine = ArcTask(MODELS)
    assert (MODELS.parent / "data" / "rules" / (name + ".json")).read_text() == encode(
        task
    )
    for i, row in enumerate(task["test"], 1):
        query = {
            "op": "solve",
            "ticket": i,
            "train": task["train"],
            "input": row["input"],
        }
        assert not engine.handle(dict(query, output=row["output"]))["ok"]
        result = engine.handle(query)
        assert result["complete"] and result["output"] == row["output"]
        assert result["matched"] == result["total"] == 3
        assert result["ticket"] == i
        if name != "magnet":
            assert result["fourth"] == {"trail": 1, "patches": 6, "bands": 7}[name]


def test_abstentions_only_and_no_partial_match():
    _name, t = next(files())
    query = t["test"][0]["input"]

    def search(rows):
        return arc._Search(*arc._validated(rows, query), float("inf"), lambda: False)

    s = search(t["train"])
    assert not s.run()
    assert arc_flow.explore(s) == 1
    saved = list(s.found)
    assert arc_flow.explore(s) is None
    assert list(s.found) == saved
    s = search(t["train"][:1])
    assert arc_flow.explore(s) is None and not s.found
    s = search(
        t["train"]
        + [{"input": t["train"][0]["input"], "output": t["train"][0]["input"]}]
    )
    assert arc_flow.explore(s) is None and not s.found


def test_budget_cancellation_and_large_examples():
    t = next(files())[1]
    query = t["test"][0]["input"]
    limit = arc.Solver(MODELS).solve(t["train"], query, cancel=lambda: True)
    assert (
        not limit["complete"]
        and limit["status"] == "cancelled"
        and not limit["hypotheses"]
    )
    x = np.zeros((30, 30), np.uint8)
    q = arc._Search([x] * 7, [x] * 7, x, float("inf"), lambda: False)
    assert arc_flow.explore(q) is None and not q.checked
    s = arc._Search(*arc._validated(t["train"], query), 0, lambda: False)
    with pytest.raises(arc._Stop):
        arc_flow.explore(s)


def test_paint_catches_cross_grid_and_intra_grid_contradictions():
    shape = (2, 3)
    z = np.zeros(shape, "u1")
    x = np.arange(6, dtype="u1").reshape(shape)
    y = x[::-1]
    for ys in ([x, y], [z, z + 2]):
        s = arc._Search([x, x], ys, x, float("inf"), lambda: False)
        s.test("line", "bad", lambda _: z)
        assert not s.found
    s = arc._Search([x, x], [y, y], x, float("inf"), lambda: False)
    s.test("line", "ok", lambda g: g.a.astype("i8"))
    assert np.array_equal(next(iter(s.found.values())).output, y)


def test_demo_graph_released_without_a_gc_cycle():
    import gc
    import weakref

    route = arc_route.Route.read(MODELS)
    prior = gc.isenabled()
    try:
        gc.disable()
        for _, task in files():
            for query in task["test"]:
                search = arc._Search(
                    *arc._validated(task["train"], query["input"]),
                    float("inf"),
                    lambda: False,
                )
                live = weakref.ref(search)
                raw = weakref.ref(search.first.a)
                test = weakref.ref(search.query.a)
                guesses = search.run(flow=True, route=route)
                assert guesses
                del search, guesses
                assert live() is raw() is test() is None
    finally:
        if prior:
            gc.enable()
