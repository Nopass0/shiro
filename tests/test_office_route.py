"""Связные проверки на вымышленных данных. Живой прогон включается явно."""

import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from bench.office_route import (
    Relay,
    interrupted_copy,
    run,
)
from bench.office_route_movie import verified
from bench.office_web.artifacts import workbook
from integrations.office.pipe import Closed
from shira.calc_plan import Edit, Plan


def pending():
    return SimpleNamespace(waiting=True, vars={"project": "Речной"})


def test_result_enters_answer_once():
    desk = pending()
    Relay.accept_totals(desk, Plan((), 6, (), (28, 2039, 48199)))
    assert not desk.waiting and desk.vars["amount"] == "48199"
    assert desk.vars["answer"].endswith(
        "Заказов — 28. Объём — 2039. Общая сумма за смену — 48199 ₽."
    )
    with pytest.raises(Closed):
        Relay.accept_totals(desk, Plan((), 6, (), (9, 999, 222)))


@pytest.mark.parametrize("values", [(), (10, None, 191), (False, 10, 22), (12, 15, -1)])
def test_no_answer_on_incomplete_readback(values):
    desk = pending()
    with pytest.raises(Closed):
        Relay.accept_totals(desk, Plan((), 6, (), values))
    assert set(desk.vars) == {"project"}


def test_no_answer_when_reopened_book_still_needs_changes():
    desk = pending()
    edit = Edit("Объём", 8, 9, (0, 1, 2, 3))
    with pytest.raises(Closed):
        Relay.accept_totals(desk, Plan((edit,), 6, (), (4, 8, 25)))
    assert set(desk.vars) == {"project"}


def test_reject_unknown_container_before_copy():
    book = workbook("team", [("Ритм", 2, 3, 400)])
    assert book != interrupted_copy(book)
    with pytest.raises(ValueError):
        interrupted_copy(book + b"unexpected")


def test_summary_counts_without_stops():
    summary = json.loads(Path("reports/office-route.json").read_bytes())
    cases = summary["cases"]
    assert len(cases) == 3 and all(i["ok"] for i in cases)
    assert summary["checked_frames"] == sum(
        i["browser_frames"] + i["calc_steps"] + 1 for i in cases
    )
    assert summary["input_actions"] == summary["checked_frames"] - 3 * len(cases)
    for i in cases:
        assert len(i["base_checks"]) == 10 and all(i["base_checks"].values())
        assert len(i["checks"]) == 6 and all(i["checks"].values())


@pytest.mark.skipif(
    not (
        os.environ.get("CALC_PROGRAM")
        and os.environ.get("CALC_HEADERS")
        and os.environ.get("OFFICE_WEB_BROWSER") == "1"
    ),
    reason="Для повтора нужны и Calc, и отдельный браузер.",
)
def test_real_local_session(tmp_path):
    location = tmp_path / "exercise"
    args = SimpleNamespace(
        seed=576983278,
        height=800,
        width=1280,
        scale=10,
        delay=220,
        out=location,
        program=Path(os.environ["CALC_PROGRAM"]),
        headers=Path(os.environ["CALC_HEADERS"]),
        browser="auto",
    )
    assert run(args) == 0
    status, frames = verified(location)
    assert status["observed"] == [58, 1546, 707876]
    assert len(frames) == status["browser_frames"] + status["calc_steps"] + 1
    # Подмена локального файла после испытания должна быть замечена.
    target = location / "Проверенный ответ.eml"
    target.write_bytes(target.read_bytes() + b"test")
    with pytest.raises(ValueError):
        verified(location)


def test_windows_real_route_inputs_and_checks():
    data = json.loads(Path("reports/office-route-window.json").read_bytes())
    assert data["ok"] and data["transport"] == "window"
    assert len(data["base_checks"]) == 10 and all(data["base_checks"].values())
    assert len(data["checks"]) == 6 and all(data["checks"].values())
    log = data["calc_trace"]
    assert log["output_sha256"] == data["calc_sha256"]
    assert data["calc_steps"] == len(log["commands"]) == 9
    assert data["browser_frames"] == sum(data["browser_actions"].values()) + 1 == 47
    assert data["observed"] == [58, 1546, 707876]
    assert log["readback"] == [707877, 707876, 1546, 58]
    assert log["corrections"] == data["calc_corrections"] == 1


def test_clock_from_original_zip_requires_matching_frames(tmp_path):
    import zipfile

    from bench.office_route_movie import zip_stamps

    root = tmp_path / "route"
    root.mkdir()
    frames = [Path("a.png"), Path("b.png"), Path("c.png")]
    z = tmp_path / "original.zip"
    with zipfile.ZipFile(z, "x") as archive:
        for path, sec in zip(frames, (10, 10, 12), strict=True):
            (root / path).write_bytes(b"data")
            archive.writestr(
                zipfile.ZipInfo("route/" + path.name, (2026, 5, 12, 11, 21, sec)),
                b"data",
            )
    assert zip_stamps(root, z, frames) == [0, 0, 2]
    (root / frames[0]).write_bytes(b"fake")
    with pytest.raises(ValueError):
        zip_stamps(root, z, frames)


def test_monotonic_frame_timing():
    from bench.office_route_movie import journal

    status = {
        "frame_ms": [12, 24, 120, 140],
        "browser_frames": 2,
        "browser_decision_ms": [3.1, 1.5],
        "wall_ms": 190,
    }
    assert journal(status, 4) == [0, 0.012, 0.108, 0.128]
    with pytest.raises(ValueError):
        journal(status, 3)
    status["frame_ms"][2] = 11
    with pytest.raises(ValueError):
        journal(status, 4)


def test_recorded_windows_route_clock_does_not_accumulate_rounding_errors():
    from bench.office_route_movie import RATE, journal, source_intervals

    data = json.loads(Path("reports/office-route-window-timed.json").read_bytes())
    times = journal(data, 57)
    intervals = source_intervals(data)
    assert times[0] == 0 and len(intervals) == 57
    assert data["ok"] and data["observed"] == [58, 1546, 707876]
    assert data["calc_trace"]["commands"][2]["x"] == 588
    played = 0
    for i, ticks in enumerate(intervals):
        assert abs(played - times[i] * RATE) <= 0.5
        played += ticks
    assert abs(played - (data["wall_ms"] - data["frame_ms"][0]) * RATE / 1000) <= 0.5
    assert played == 476
