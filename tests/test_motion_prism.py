"""The block-course gate is a local test, never a server client."""

import io
import json
import tarfile
from pathlib import Path

import pytest

from bench.motion_course import sha
from bench.prism.layout import DERIVED, scenario
from bench.prism.registry import read_tar
from bench.prism.score import check_tick
from bench.prism.trial import FIRST, MAPS, MOTOR, jobs


def test_split_and_recurring_pair():
    pools = [list(jobs(part)) for part in ("first", "second", "dev", "test")]
    assert list(map(len, pools)) == [170, 170, 156, 1760]
    seen = set()
    for jobs_ in pools:
        assert len(set(jobs_)) == len(jobs_)
        keys = {c[0] for c in jobs_}
        assert keys.isdisjoint(seen)
        seen |= keys
    test = set(pools[-1])
    assert {s for s, *_ in test} == set(range(FIRST, FIRST + MAPS))
    for seed, start, stream, mode in test:
        assert mode != "teach"
        if mode == "learn":
            assert (seed, start, stream, "pace") in test
        if stream == "5":
            assert (seed, start, "5", "press") in test
            assert (seed, 1 - start, "5", mode) in test


def test_render_pin_and_adapter(tmp_path):
    assert sha(scenario(tmp_path)) == DERIVED
    with pytest.raises(FileExistsError):
        scenario(tmp_path)
    training = json.loads(Path("reports/motion-prism-training.json").read_text())
    first, second = training["stages"]
    assert (
        second["weights"]
        == sha(MOTOR)
        == ("9611c5b4db8e6a1f9a9828bb7d9589f9190fe4b0f3bc5002e7fc94afce6f1f72")
    )
    assert first["inputs"] == second["inputs"][:1]
    assert MOTOR.read_bytes()[:4] == b"SPM1"
    assert MOTOR.stat().st_size == 4 + 4 * 9338


def test_only_read_exact_regular_members(tmp_path):
    archive = tmp_path / "input.tgz"
    with tarfile.open(archive, "w:gz") as out:
        file = tarfile.TarInfo("package/expected")
        file.size = 1
        out.addfile(file, io.BytesIO(b"A"))
        link = tarfile.TarInfo("package/bad")
        link.type = tarfile.SYMTYPE
        link.linkname = "../../other"
        out.addfile(link)
    assert read_tar(archive, ["package/expected"]) == {"package/expected": b"A"}
    for name in ("package/bad", "package/no"):
        with pytest.raises(ValueError):
            read_tar(archive, [name])


def test_input_and_packet_audit():
    case = 10, 1, "5", "learn"
    label = dict(zip(("seed", "start", "stream", "policy"), case))
    wire = dict(label, frames=2, edges=2, bytes=76, sha256="0" * 64)
    result = dict(
        label,
        ticks=2,
        leaps=1,
        turning_leaps=1,
        blocked=0,
        equal_actions=0,
        gates=0,
        finish=0,
    )
    frame = dict(
        label,
        tick=1,
        valid=1,
        ground=0,
        keys=49,
        dy=-1.2,
        dp=0.0,
        x=0,
        y=0.41,
        z=0.3,
        active=1,
        scheduled="1",
        collision=0,
        gates=0,
    )
    repeat = dict(frame, tick=2, valid=2, scheduled="0", keys=0, dy=0, y=0.7, z=0.57)
    assert check_tick(case, result, wire, [frame, repeat]) == 2
    for patch in ({"keys": 1}, {"dy": 0.1}, {"valid": 1}, {"z": 1.3}):
        with pytest.raises(AssertionError):
            check_tick(case, result, wire, [frame, {**repeat, **patch}])
    with pytest.raises(AssertionError):
        check_tick(case, result, dict(wire, bytes=72), [frame, repeat])


def test_locked_report():
    report = json.loads(Path("reports/motion-prism-held.json").read_text())
    assert report["stage"] == "test"
    assert report["attempts"] == len(list(jobs("test")))
    assert report["acceptance"]["passed"]
    assert all(report["acceptance"]["criteria"].values())
    checks = [*report["motion"].values(), *report["interrupt"].values()]
    assert sum(el["ticks"] for el in checks) == report["totals"]["frames"]
    assert sum(el["runs"] for el in checks) == report["attempts"]
    assert report["paired_5hz"]["pace"]["finish"]["interval_95_by_map"][0] > 0
    assert report["inputs"]["adapter"] == sha(MOTOR)
    for file, digest in report["inputs"]["sources"].items():
        if file == "MotionCourse.java":
            assert digest == DERIVED
            continue
        roots = (Path("bench"), Path("bench/prism"), Path("models/motion"))
        (candidate,) = [root / file for root in roots if (root / file).is_file()]
        assert sha(candidate) == digest
