"""No external video needed for the sparse-frame accounting checks."""

import json
from pathlib import Path

import numpy as np
import pytest

from bench import motion_sparse as study


def test_unanswered_opportunities_are_not_model_errors_on_new_pictures():
    answer = np.zeros((1, 8, 9), dtype="i1")
    answer[0, :5, 0] = 1
    full, sparse = np.zeros_like(answer), np.zeros_like(answer)
    full[0, [0, 1, 2, 3], 0] = 1
    sparse[0, [0, 4], 0] = 1
    fresh = np.arange(8)[None] % 2 == 0
    x = study.account(answer, full, sparse, fresh)
    assert x["lost_opportunities"] == 2
    assert x["lost_on_fresh"] == x["gained_on_fresh"] == 1
    assert x["ceiling"] == 0.6
    assert x["difference"] == 2
    # Even a movement when the human is also at rest invalidates the bound.
    sparse[0, 7, -1] = -1
    with pytest.raises(ValueError, match="stale"):
        study.account(answer, full, sparse, fresh)


def test_lag_is_relative_to_the_prediction_and_is_local_to_one_trial():
    y = np.zeros((2, 18, 9), dtype="i1")
    p = np.zeros_like(y)
    y[0, 4, 8] = p[0, 7, 8] = 1
    y[1, 6, 8] = p[1, 9, 8] = -1
    # Even when active, the boundary cannot be evaluated using the next trial.
    p[0, -1] = y[1, 0] = 1
    result = study.lag(y, p, np.ones(y.shape[:2], bool))
    assert result["fresh"] == 20
    assert [r["label_offset_ticks"] for r in result["offsets"] if r["yaw_f1"] == 1] == [
        -3
    ]
    assert max(r["active_exact"] for r in result["offsets"]) == 2


def test_direction_mistakes_count_once_and_only_on_live_active_ticks():
    a = np.zeros((1, 6, 9), dtype="i1")
    p = np.zeros_like(a)
    a[0, :4, 0] = p[0, :4, 0] = 1
    p[0, [0, 2, 4, 5], 8] = 1
    a[0, [1, 2, 3], 8] = -1
    p[0, 3, 1] = 1
    seen = np.array([[True, True, True, True, True, False]])
    m = study.isolated_misses(a, p, seen)
    assert m["yaw"] == {"total": 3, "unwanted": 1, "missing": 1, "opposite": 1}
    assert sum(v["total"] for v in m.values()) == 3


def test_bound_and_reference_rates_are_consistent():
    r = json.loads(Path("reports/motion-sparse-dev.json").read_bytes())
    assert tuple(r["episodes"]) == study.cache.DEV
    assert set(r["episodes"]).isdisjoint(study.cache.TRAIN)
    assert study.cache.sha(study.model.WEIGHTS.read_bytes()) == r["drift"]
    for s, v in r["rates"].items():
        delta = v["difference"]
        assert delta["rest_false_on_stale"] == 0
        assert delta["ceiling_after_warmup"] <= delta["ceiling"]
        assert delta["sparse_active_exact"] <= delta["eligible_active"]
        assert delta["difference"] == (
            delta["lost_opportunities"]
            + delta["lost_on_fresh"]
            - delta["gained_on_fresh"]
        )
        assert sum(x["difference"] for x in v["per_episode"]) == delta["difference"]
        if s == "4":
            assert delta["eligible_active"] == 0
            assert v["cancelled_windows"] == r["windows"]
            assert v["lag"] is None
        else:
            assert len(v["lag"]["offsets"]) == 9
