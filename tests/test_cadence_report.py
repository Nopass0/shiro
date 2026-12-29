import csv

import pytest

from bench.cadence_report import FIELDS, frozen, paired, read, spec


def trace(tmp_path, *, corrupt=None, mode="full62"):
    rows = []
    for start in range(2):
        seen = start
        for i in range(8):
            fresh = int(i % 4 == 0)
            goal = start ^ int(i >= 3)
            seen = goal if fresh else seen
            rows.append(
                [
                    201,
                    start,
                    goal,
                    i,
                    fresh,
                    seen,
                    49 if i >= 2 else 0,
                    2 if i >= 2 else 0,
                    0,
                    123 if fresh else 5,
                    6,
                    315,
                    int(i >= 2),
                    1,
                    0,
                    0,
                    1,
                    "WrongGate" if i == 7 else "Running",
                ]
            )
    if corrupt:
        i, field, value = corrupt
        rows[i][FIELDS.index(field)] = value
    p = tmp_path / "fixture.csv"
    with p.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(FIELDS)
        writer.writerows(rows)
    return read(p, mode, 201, 2)


def test_freeze_matches_state_in_client():
    assert frozen()["test"] == [900701, 192]
    assert spec("full62k") == ("predict", 6, 2, True)
    assert spec("repeat12") == ("repeat", 1, 2, False)


def test_held_and_rendered_observations_are_distinct(tmp_path):
    r = trace(tmp_path)
    assert (r["rgb_hz"], r["rendered"], r["ticks"]) == (5, 4, 16)
    assert r["forward_turn_jump"] == 12
    assert r["late_colour_ticks"] == 2
    assert r["completed"] == 0
    assert r["mean_seconds_completed"] is None


@pytest.mark.parametrize(
    "bad",
    [
        (0, "mask", 1),
        (0, "start", 1),
        (0, "fresh", 0),
        (3, "seen", 1),
        (4, "fresh", 0),
        (5, "tick", 0),
        (6, "yaw", "nan"),
        (6, "goal", 0),
        (7, "state", "Complete"),
        (8, "seed", 202),
        (15, "state", "Running"),
    ],
)
def test_reject_label_leakage_stale_images_and_incomplete_results(tmp_path, bad):
    with pytest.raises(ValueError):
        trace(tmp_path, corrupt=bad)


def test_equal_track_counts_with_opposite_colours_are_a_tie():
    x, y = {"outcomes": "011100"}, {"outcomes": "100011"}
    r = paired(x, y)
    assert (r["pp"], r["tracks_better"], r["tracks_worse"], r["tracks_tied"]) == (
        0,
        1,
        1,
        1,
    )
    assert r["sign_p_two_sided"] == 1
