"""No access to the VPT recordings is required for these regressions."""

from __future__ import annotations

import json
import shutil

import numpy as np
import pytest

from bench.motion_early import stats
from bench.react import base, factors, features, history, labels, sha, summary
from bench.react_cache import BASE, FAMILIES, files, ids
from bench.react_choose import realize
from bench.react_joint import cats, classify, table
from bench.react_release import LOCK, MODELS, TEST, binary
from bench.react_search import build, evaluate, inputs, reference, reset
from scripts.motion import policy_files


def test_every_motion_label_was_held_out_as_a_whole_video():
    documents = {k: json.loads(v.read_text()) for k, v in files(FAMILIES).items()}
    episodes = [r for v in documents.values() for r in v]
    for col in ("episode", "actions_sha256", "sha256"):
        assert len({r[col] for r in episodes}) == len(episodes)
    for name, n, size in (
        ("train", 407, 1956360),
        ("dev", 40, 220734),
        ("reaction", 22, 99700),
    ):
        rows = ids(name)
        assert len(rows) == n
        assert sum(meta["count"] for _, meta in rows) == size


def test_causal_feature_differences_reset_when_episode_changes():
    x = np.arange(12 * 54, dtype="f").reshape(12, 54) / 100
    starts = [0, 2, 3, 9]
    h = history(len(x), starts)
    assert h.tolist() == [0, 1, 0, 0, 1, 2, 3, 4, 4, 0, 1, 2]
    z = features(x, h, np.arange(len(x)))
    assert np.allclose(z[starts, 54:], 0)
    for i in range(len(x)):
        y = x.copy()
        y[i + 1 :] = 553.0
        y[: i - h[i]] = 99
        assert np.array_equal(features(y, h, np.array([i]))[0], z[i])
    actions = np.zeros((12, 11), "f")
    actions[[1, 2, 8], 0] = 1.0
    targets = labels(actions, starts)
    assert np.array_equal(targets[starts, 0], targets[starts, 1])
    assert np.array_equal(targets[[1, 2, 8, 11], 1], targets[[1, 2, 8, 11], 2])


def test_factorized_change_is_a_probability_and_table_covers_exactly_12_actions():
    rng = np.random.default_rng(1009)
    z = rng.random((128, 5, 4))
    _, current, _, opening, closing = factors(z)
    assert np.allclose(current, (1 - z[:, 1]) * z[:, 2] + z[:, 1] * (1 - z[:, 3]))
    assert np.all((current >= 0) & (current <= 1))
    assert np.all(opening + closing <= 1.0)
    assert np.array_equal(cats(table()), np.arange(12))
    assert np.all(table()[:, 2:].sum(1) <= 1)


@pytest.mark.parametrize(
    "preset,tag", [("timing", "primary"), ("timing_alternate", "other_optimizer")]
)
def test_installed_motion_adapter_matches_frozen_protocol(preset, tag):
    d = json.loads(LOCK.read_text())
    test = json.loads(TEST.read_text())
    assert d["base"] == sha(BASE) and sha(LOCK) == test["lock"]
    assert d["inputs"] == {k: sha(path) for k, path in files(FAMILIES).items()}
    if tag == "primary":
        assert d["selected"][tag] == max(
            d["candidates"], key=lambda k: d["candidates"][k]["selection_score"]
        )
    chosen = d["candidates"][d["selected"][tag]]
    assert chosen["train"]["method"] == "fast" and chosen["train"]["params"] == 30760
    assert test[tag]["model"] == d["selected"][tag]
    assert test[tag]["frames"] == 99700
    assert set(test[tag]["episodes"]) == {e for e, _ in ids("reaction")}
    jar, resources = policy_files(preset)
    assert jar.endswith(preset + ".jar")
    weight = MODELS / (preset + ".npz")
    export = resources["shiro/motion.bin"]
    assert chosen["sha256"] == sha(weight) and chosen["binary"] == sha(export)
    assert binary(weight, chosen["params"]) == export.read_bytes()
    assert test[tag]["idle"] < test["baseline"]["idle"]
    assert test[tag]["score"] > test["baseline"]["score"]


def artificial(seed=5727):
    rng = np.random.default_rng(seed)
    n = 625
    x = rng.standard_normal((n, 54)).astype("f")
    visual = rng.normal(0, 0.5, (n, 208)).astype("f")
    y = (rng.random((n, 11)) > 0.7).astype("f")
    y[:, 9:] = rng.normal(size=(n, 2))
    starts = [0, 3, 81, 201, 322, 514]
    return visual, x, y, starts


def test_changing_future_or_previous_episode_has_no_effect_on_prediction():
    visual, x, _y, starts = artificial()
    h = history(len(x), starts)
    w = MODELS / "timing.npz"
    d = json.loads(LOCK.read_text())
    p = d["candidates"][d["selected"]["primary"]]["params"]

    def run():
        raw, _ = classify(w, (visual, x, h))
        return reference(raw, base(x), starts, p)

    result = run()
    visual[:201] = 5.0
    visual[295:] = -2.0
    x[:201] = -3.0
    x[295:] = 3.0
    assert np.array_equal(run()[201:295], result[201:295])


def test_compiled_search_has_independent_causal_reference(tmp_path):
    if shutil.which("g++") is None:
        pytest.skip("a C++17 compiler is required")
    visual, x, y, starts = artificial()
    raw, _ = classify(MODELS / "timing.npz", (visual, x, history(len(x), starts)))
    old = base(x)
    rows = inputs(raw, old, y)
    d = json.loads(LOCK.read_text())
    fn = build(tmp_path)
    for tag in ("primary", "fixed", "other_optimizer"):
        p = d["candidates"][d["selected"][tag]]["params"]
        metrics, act = evaluate(fn, rows, starts, p)
        ref = reference(raw, old, starts, p)
        assert np.array_equal(act, ref)
        k, a = reset(realize(old, ref), starts)
        assert not k[starts, :7].any() and not a[starts].any()
        assert np.all((k[:, 0] * k[:, 1] + k[:, 2] * k[:, 3]) == 0.0)
        assert np.all((k[:, 0] >= k[:, 5]) & (k[:, 5] + k[:, 6] <= 1))
        target = summary(stats(y, k, a, starts))
        assert max(abs(metrics[k] - v) for k, v in target.items()) < 2e-5
    with pytest.raises(ValueError, match="offsets"):
        evaluate(fn, rows, [0, 0], p)
    with pytest.raises(ValueError, match="dimensions"):
        evaluate(fn, rows, starts, p[:3])
