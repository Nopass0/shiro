"""Holdout isolation and replay checks for the RGB gates specialist."""

import json
from pathlib import Path

import numpy as np

from bench.motion_course import plan, sha
from bench.motion_course_report import (
    EXTRA,
    LOCK,
    METHODS,
    SEEDS,
    TRAINING,
    WEIGHTS,
    verify_lock,
)


def test_weight_recipe_and_development_regression():
    d = json.loads(TRAINING.read_text())
    a, b = d["rounds"]
    assert a["new_seeds"] == [10000, 10287] and b["new_seeds"] == [10288, 10467]
    assert d["optimizer"] == "ShiraStep" and a["fit"]["observations"] == 24318
    assert b["fit"]["observations"] == 39655 and b["fit"]["parameters"] == 4588
    assert sha(WEIGHTS) == b["fit"]["model_sha256"]
    blob = WEIGHTS.read_bytes()
    assert blob[:4] == b"CGR1" and len(blob) == 18356
    assert np.isfinite(np.frombuffer(blob, ">f4", offset=4)).all()
    for p in EXTRA:
        assert sha(p) == d["source"][str(p)]
    for m in (a, b):
        assert m["dev"]["rollouts"]["gates"]["20"]["finishes"] == 20
        assert m["dev"]["rollouts"]["gates"]["5"]["finishes"] == 0
    assert (
        b["dev"]["rollouts"]["gates"]["10"]["finishes"]
        > a["dev"]["rollouts"]["gates"]["10"]["finishes"]
    )


def test_preregistered_split_boundaries():
    verify_lock()
    recipe = json.loads(LOCK.read_text())
    used = set()
    for lo, hi in [recipe["development"], recipe["train"], *recipe["test"].values()]:
        ids = set(range(lo, hi + 1))
        assert used.isdisjoint(ids)
        used.update(ids)
    assert sum(len(list(plan(lo, n, METHODS))) for lo, n in SEEDS.values()) == 5856
    assert recipe["upper_limit_5hz"]["rolling"] < 3 * 5.5 + 1.15
    assert Path("bench/CourseBrain.java").read_text().count("World") == 0
