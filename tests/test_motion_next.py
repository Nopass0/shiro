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
