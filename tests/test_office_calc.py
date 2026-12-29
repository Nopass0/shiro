"""Тесты зрительного ввода без доступа к чужим окнам или документам."""

import io
import json
import os
import zipfile
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from bench.office_calc import Calc, imported, isolated, patch
from bench.office_calc_eval import REGIMES, evaluate, generated
from bench.office_web.artifacts import workbook
from bench.office_web.verify import sheet_values
from shira.calc_plan import Agent, Edit, Plan, Planner
from shira.calc_read import Grid, Reader, Unreadable


def test_regression_reports_match_weights_and_cells():
    name = "models/calc.npz"
    digest = sha256(Path(name).read_bytes()).hexdigest()

    def report(suffix):
        return json.loads(Path(f"reports/office-calc{suffix}.json").read_bytes())

    t, e, c = report("-training"), report(""), report("-compare")
    assert t["sha256"] == c["model_sha256"]["calc.npz"] == e["model_sha256"] == digest
    assert sum(p.size for p in Reader().weights.values()) == t["parameters"]
    assert len({t["training"]["seed"], t["development"]["seed"], c["seed"]}) == 3
    assert sum(r["ok"] for r in e["cases"]) == e["summary"]["passed"]
    assert (
        sum(r["saved_cells"] for r in e["cases"])
        == e["summary"]["nonempty_saved_cells"]
    )
    assert c["metrics"]["calc"]["correct"] == c["cells"]
    assert c["metrics"]["display"]["correct"] < c["cells"]


def test_empty_cell_and_extra_ink():
    reader = Reader()
    blank = np.full((26, 209), 255, np.uint8)
    assert reader.read([blank]) == [None]
    blank[1:7, 2:8] = 0
    with pytest.raises(Unreadable):
        reader.read([blank])


def test_grid_needs_a_visible_regular_sheet():
    frame = np.full((340, 900), 255, np.uint8)
    with pytest.raises(Unreadable):
        Grid.locate(frame)
    frame[:, 179::180] = 204
    frame[21::22, :] = 204
    grid = Grid.locate(frame)
    assert grid.rect(1, 2) == (360, 22, 539, 43)
    assert grid.at(frame, 3, 1).shape == (21, 179)
    frame[:, 185] = 204
    with pytest.raises(Unreadable):
        Grid.locate(frame)


@pytest.mark.parametrize("headers", [(), ("Итого",), ("Заказов", "Заказов")])
def test_bad_request_before_reading(headers):
    with pytest.raises(Unreadable):
        Planner.page(None, None, headers)


def test_setup_moves_columns_and_preserves_numbers():
    book = workbook("zone", [("Центр", 3, 40, 983)])
    original = sheet_values(book)
    cells = sheet_values(patch(book, {"B3": 20}, order=(2, 0, 3, 1)))
    assert cells[0] == ("Объём", "Район", "Сумма, ₽", "Заказов")
    assert cells[1:] == [(40, "Центр", 983, 3), (40, "Итого", 983, 20)]
    assert original[2][1] == 3
    with pytest.raises(ValueError):
        patch(book, {}, order=(2, 0, 0, 1))


def sheet(cells):
    memory = io.BytesIO()
    with zipfile.ZipFile(memory, "w") as zipf:
        zipf.writestr("xl/sharedStrings.xml", "<sst><si><t>Итого</t></si></sst>")
        zipf.writestr(
            "xl/worksheets/sheet1.xml",
            f"<worksheet><sheetData><row>{cells}</row></sheetData></worksheet>",
        )
    return memory.getvalue()


def test_saved_file_types_formulas_and_duplicates():
    head = '<c r="A1" t="s"><v>0</v></c>'
    assert imported(sheet(head + '<c r="B1"><v>0</v></c>')) == {"A1": "Итого", "B1": 0}
    for extra in (
        head,
        '<c r="B1"><f>1+1</f><v>2</v></c>',
        '<c r="C1" t="x"><v>34</v></c>',
    ):
        with pytest.raises(ValueError):
            imported(sheet(head + extra))


def test_input_validation_before_worker():
    proxy = Calc(None, None)
    for x, y in ((-1, 3), (1, 480), (1200, 20), (True, 3)):
        with pytest.raises(ValueError):
            proxy.click(x, y)
    for text in ("123", True, -1, 1_000_000_000):
        with pytest.raises(ValueError):
            proxy.type(text)


def test_stable_frame_after_partial_edit():
    first = np.zeros((20, 20), np.uint8)
    last = first + 3
    frames = iter([first, first, first + 1, first + 2, last, last])
    fake = SimpleNamespace(frame=lambda: next(frames))
    image, count = Calc.settled(fake, first, interval=0.0)
    assert count == 6 and np.array_equal(image, last)
    stale = SimpleNamespace(frame=lambda: first)
    with pytest.raises(TimeoutError):
        Calc.settled(stale, first, timeout=0.0)


class Planned:
    def __init__(self, *observations):
        self.numbers = self
        self.seen = iter(observations)

    def read(self, cells):
        assert len(cells) == 1 and cells[0].shape == (20, 120)
        return [next(self.seen)]

    def page(self, frame, requested):
        return Plan((Edit("Сумма", None, 152, (30, 10, 150, 30)),), 2, requested)


def test_corrects_once_after_observed_error():
    image = np.zeros((100, 200, 3), np.uint8)
    actor = Agent(Planned(153, 152), ["Сумма"])
    assert actor.next(image).edit.center() == (90, 20)
    assert actor.next(image).kind == "type"
    image[17, 73] = 255
    assert actor.next(image).kind == "click"
    assert actor.next(image).edit.value == 152
    image[15, 80] = 128
    assert actor.next(image).kind == "stop"
    assert actor.readback == [153, 152] and actor.corrections == 1
    with pytest.raises(RuntimeError):
        actor.next(image)


@pytest.mark.parametrize("case", ["page", "stale", "outside", "repeated"])
def test_no_unsafe_repeat_on_changed_sheet(case):
    image = np.zeros((100, 200, 3), np.uint8)
    actor = Agent(Planned(151, 154), ["Сумма"])
    actor.next(image)
    if case == "page":
        image[20, 42] = 1
    else:
        actor.next(image)
    if case == "outside":
        image[10, 30] = 1
        image[90, 30] = 1
    elif case == "repeated":
        image[10, 30] = 1
        actor.next(image)
        actor.next(image)
        image[10, 31] = 1
    with pytest.raises(Unreadable):
        actor.next(image)
    with pytest.raises(RuntimeError):
        actor.next(image)


@pytest.mark.skipif(
    not (os.environ.get("CALC_PROGRAM") and os.environ.get("CALC_HEADERS")),
    reason="Отдельная проверка с библиотеками LibreOfficeKit.",
)
def test_calc_real_cycle():
    planner = Planner()
    program, headers = (Path(os.environ[k]) for k in ("CALC_PROGRAM", "CALC_HEADERS"))
    with isolated(program, headers) as (app, _):
        root = app.root
        for i, mode in enumerate(("transfer", *REGIMES)):
            seed = 576983278 if not i else 350104 + i
            task = generated(root, seed, mode, 10 + i % 5)
            stats, times = evaluate(app, planner, task)
            assert stats["ok"] and stats["saved_correct"] and times, stats
    assert not root.exists()
