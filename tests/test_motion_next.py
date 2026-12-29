"""Selection and uncertainty tests require no video or network."""

import copy

import pytest

from bench.motion_next import candidates, padded
from bench.motion_refine_report import clustered, idle_diff


def test_missing_publisher_id_is_a_hard_boundary():
    rows = [
        {"episode": "c06/00010", "group": "c06", "shard": 1},
        {"episode": "c06/00012", "group": "c06", "shard": 2},
    ]
    labels = {"c06/00011": "train", "c06/00012": "test", "c06/00014": "test"}
    assert list(candidates(rows, labels, 3)) == []
    labels["c06/00013"] = "train"
    assert list(candidates(rows, labels, 3)) == [(rows[1], "c06/00014", 2)]
    assert len(list(candidates(rows, labels, 1))) == 0
    assert padded(513) == 1024 and padded(512) == 512
    with pytest.raises(ValueError):
        list(candidates(rows, labels, 0))


def test_clustered_does_not_inflate_episode_count_for_repeated_seeds():
    x = {
        "episodes": [
            {"episode": "e1", "frames": 100, "idle": [5, 8], "triple": [0.6, 3, 5, 5]},
            {"episode": "e2", "frames": 100, "idle": [5, 8], "triple": [0.0, 0, 1, 0]},
        ]
    }
    y = copy.deepcopy(x)
    y["episodes"][0]["triple"] = [1.0, 5, 5, 5]
    y["episodes"][1]["idle"] = [3, 8]
    a = clustered([(x, y)], "triple")
    b = clustered([(x, y)] * 4, "triple")
    assert a["mean_effect"] == pytest.approx(4 / 11, abs=1e-6)
    assert a["n_episodes"] == b["n_episodes"] == 2
    assert a["episodes_95"] == b["episodes_95"]
    assert idle_diff(x, y)["effect"] == -0.125
    y["episodes"][0]["episode"] = "mistyped"
    with pytest.raises(ValueError, match="pairing"):
        clustered([(x, y)], "triple")


def test_followup_is_disjoint_by_episode_video_and_control_trace():
    from bench.motion_refine_report import DATA, OUT, index, read, sha

    names = ("vpt_manifest", "vpt_expanded", "vpt_expanded_test", "vpt_followup")
    paths = {k: DATA / (k + ".json") for k in names}
    table = index(paths)
    follow = [r for group, r in table.values() if group == names[-1]]
    report = read(OUT / "motion_refine_test.json")
    assert report["manifest"] == sha(paths[names[-1]])
    assert report["dev_sha256"] == sha(OUT / "motion_refine_dev.json")
    assert all(r["part"] == r["fold"] == "test" for r in follow)
    assert len(follow) == report["n"] == 32
    assert sum(r["count"] for r in follow) == 155675
    for model in report["models"].values():
        subset = model["results"]["episodes"]
        assert {r["episode"]: r["frames"] for r in subset} == {
            r["episode"]: r["count"] for r in follow
        }


@pytest.mark.parametrize("preset,key", [("quiet", "joint"), ("control", "control")])
def test_packaged_movement_rules_match_frozen_weights(preset, key):
    from pathlib import Path

    from bench.motion_refine_report import OUT, dump, load, locked, read, sha
    from scripts.motion import policy_files

    jar, resources = policy_files(preset)
    assert jar.endswith(f"-{preset}.jar")
    weights = Path("models/motion") / (preset + ".npz")
    decision = weights.with_suffix(".json")
    released = resources["shiro/motion.bin"]
    test = read(OUT / "motion_refine_test.json")["models"][key]
    dev = read(OUT / "motion_refine_dev.json")
    assert dev["trial"][dev[key]]["weights"] == test["weights"] == sha(weights)
    assert sha(released) == test["binary"] == read(decision)["export"]
    assert locked(decision, weights) == test["thresholds"]
    assert dump(load(weights), test["thresholds"]) == released.read_bytes()
