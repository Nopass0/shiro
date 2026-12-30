"""Replay timing, scale ambiguity and release provenance."""

import json
from pathlib import Path

import pytest
from PIL import Image

from bench.prism.coast_movie import FPS, LABELS, PAUSES, SCENES, timeline
from bench.prism.coast_release import camera, stats
from scripts.package_windows import PRISM_COAST_SHA, PRISM_SHA


def test_all_control_steps_are_preserved_and_holds_identified():
    rows = list(timeline())
    assert [
        sum(t > 0 for s, t, _, _ in rows if s == scene) for scene in range(3)
    ] == list(SCENES)
    assert sum(r[2] for r in rows) == 492
    assert sum(r[3] for r in rows) == 703 == 492 + sum(PAUSES.values())
    manifest = json.loads(Path("reports/motion-coast-windows.json").read_text())
    assert manifest["release"]["sha256"] == PRISM_COAST_SHA != PRISM_SHA
    assert manifest["release"]["exe_sha256"] in Path("src/cues.rs").read_text()
    clip = manifest["replay_under_wine"]
    assert clip["fps"] == FPS
    accounted = 0
    found = {}
    for stage, tick, _, count in rows:
        if (stage, tick) in LABELS:
            found[LABELS[stage, tick]] = (accounted / FPS, count / FPS)
        accounted += count
    events = clip["events"]
    assert {
        e["canvas"]: (e["start"], e["duration"]) for e in events if e["canvas"]
    } == found
    assert clip["output_frames"] == accounted
    assert manifest["sample_centres"]["samples"] == 2 * 128 * (72 - 11) * len(found)


def test_pixel_comparison_keeps_both_lanes_and_excludes_captions():
    f = Image.new("RGB", (1280, 824))
    f.putpixel((38 + 2, 199 + 2), (255, 255, 255))
    f.putpixel((665 + 2, 199 + 51), (6, 12, 31))
    f.putpixel((38 + 573, 199 + 321), (44, 55, 66))
    crop, cells = camera(f)
    assert crop.shape == (2, 278, 576, 3)
    assert cells.shape == (2, 61, 128, 3)
    assert cells[1, 0, 0].tolist() == [6, 12, 31]
    assert cells[0, -1, -1].tolist() == [44, 55, 66]
    assert cells.sum() == 214
    with pytest.raises(ValueError):
        camera(f.resize((640, 412)))


@pytest.mark.parametrize(
    "key,value", [("steps", 380), ("halt_tick", 61), ("restart_on_return", True)]
)
def test_reject_bad_timing_and_resume(tmp_path, key, value):
    path = tmp_path / "timings.json"
    v = {"steps": 396, "halt_tick": 60, "restart_on_return": False}
    path.write_text(json.dumps(v))
    assert stats(path) == v
    path.write_text(json.dumps({**v, key: value}))
    with pytest.raises(ValueError):
        stats(path)
