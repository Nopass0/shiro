"""Снимок с номером и заголовком. Никаких координат от тестового API."""

from __future__ import annotations

import base64
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from bench.office_receipt.grid_client import card
from integrations.office import receipt
from integrations.office.receipt_grid import (
    Intersections,
    Site,
    ticket,
)
from integrations.office.receipt_scan import Reader


@pytest.fixture(scope="module")
def reader():
    return Reader()


@pytest.mark.parametrize(
    "mode,wanted,unit",
    [
        ("", 75050, "₽"),
        ("different", 75051, "₽"),
        ("odd", -75050, "₽"),
        ("currency", 75050, "€"),
        ("missing_other", 75050, "₽"),
    ],
)
def test_exact_number_with_close_competitors(reader, mode, wanted, unit):
    raw = card(mode)
    result = receipt.verify(raw, "image", "Сумма", reader=reader, code="003291")
    assert result["status"] == "read"
    assert result["cents"] == wanted and result["unit"] == unit
    assert result["source"] == hashlib.sha256(raw).hexdigest()
    assert result["query"] == hashlib.sha256("Сумма#003291".encode()).hexdigest()
    blob = base64.b64decode(result["crop"], validate=True)
    crop = cv2.imdecode(np.frombuffer(blob, np.uint8), cv2.IMREAD_COLOR)
    assert crop.shape[0] <= 120 and crop.shape[1] <= 900
    assert "panel" not in vars(reader)


@pytest.mark.parametrize(
    "mode",
    [
        "dup",
        "gap",
        "missing",
        "header",
        "unit",
        "short",
        "prefix",
        "code",
        "change",
        "%",
        "₽",
        "$",
        "1",
        "руб.",
    ],
)
def test_no_number_or_crop_on_uncertainty(reader, mode):
    r = receipt.verify(card(mode), "image", "Сумма", reader=reader, code="003291")
    assert (
        r["status"] != "read" and r["cents"] is None and not r["crop"] and not r["unit"]
    )


@pytest.mark.parametrize(
    "code",
    [
        "",
        None,
        3291,
        "00329-1",
        " 003291",
        "329",
        "8100261216",
        "750.50",
        "１２３４",
        "45 671",
    ],
)
def test_reject_non_digit_code_and_amount_hint(code):
    source = base64.b64encode(card()).decode("ascii")
    packet = {"code": code, "query": "Сумма", "image": source, "mode": "image"}
    for mutation in [
        {},
        {"code": "003291", "cents": 75050},
        {"code": "003291", "mode": "fiscal"},
        {"code": "003291", "query": "Итого 750"},
    ]:
        values = {**packet, **mutation}
        assert receipt.process(json.dumps(values).encode()) == {"error": "invalid"}


def test_scale_translation_and_alignment():
    boxes = [
        (20, 30, 102, 56),
        (221, 31, 272, 57),
        (474, 32, 556, 55),
        (20, 217, 102, 241),
        (215, 220, 321, 239),
        (449, 218, 548, 240),
    ]
    moved = [
        (a * 2 + 127, b * 2 + 412, c * 2 + 127, d * 2 + 412) for a, b, c, d in boxes
    ]
    a = Site.make(boxes, boxes[1], boxes[3])
    b = Site.make(moved, moved[1], moved[3])
    assert a and b
    model = Intersections(Path("models/receipt_grid.npz"))
    assert np.array_equal(a.vectors(), b.vectors())
    assert model.choose(a) == boxes[4]
    assert model.choose(b) == moved[4]
    assert ticket("0001") and ticket("184563790")


def test_single_key_is_retried_only_on_optical_agreement(monkeypatch, reader):
    from integrations.office.receipt_grid import match_key
    from integrations.office.receipt_scan import components

    image = cv2.imdecode(np.frombuffer(card(), np.uint8), cv2.IMREAD_COLOR)
    g = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    key = "003291"
    boxes = components(g, grid=True)
    pairs = reader.caption._read(g, boxes, lambda: False, height=21)
    (box,) = [b for b, (t, _) in zip(boxes, pairs, strict=True) if t == key]

    def recognize(gray, positions, heights):
        return [[(key, p) for p in (0.92, 0.85, 0.84, 0.98)]]

    monkeypatch.setattr(reader.numbers, "read", recognize)
    monkeypatch.setattr(reader.table, "_read", lambda *a, **kw: [(key, 0.999)])
    monkeypatch.setattr(reader.caption, "_read", lambda *a, **kw: [(key, 0.999)])
    assert match_key(g, box, key, reader, (key, 0.91))
    assert not match_key(g, box, key, reader, ("003297", 0.91))
    assert not match_key(g, box, key, reader, (key, 0.76))
    monkeypatch.setattr(
        reader.caption,
        "_read",
        lambda *a, **kw: [("003297", 0.999)] if kw["height"] == 24 else [(key, 0.999)],
    )
    assert not match_key(g, box, key, reader, (key, 0.91))


def test_pixel_operator_has_no_hint_and_rechecks_changed_row(reader):
    from bench.office_receipt.grid_actor import Decision, Operator, Request

    actor = Operator(Request("Сумма", "003291"), reader)
    current = actor.decide(
        cv2.imdecode(np.frombuffer(card(), np.uint8), cv2.IMREAD_COLOR)
    )
    assert current.action == "open" and current.cents == 75050 and current.unit == "₽"
    assert 348 < current.point[0] < 456 and 300 < current.point[1] < 344
    actor.clicked(current)
    actor.clicked(Decision("back", "mismatch"))
    stale = actor.decide(
        cv2.imdecode(np.frombuffer(card("different"), np.uint8), cv2.IMREAD_COLOR)
    )
    assert (
        stale.action == "stop"
        and stale.reason == "changed_sheet"
        and stale.point is None
    )


@pytest.mark.parametrize("cancel", [False, True])
def test_state_after_cancel_and_repaint(reader, tmp_path, cancel):
    import time

    from bench.office_receipt.grid_actor import Operator, Request
    from bench.office_receipt.grid_browser import run
    from bench.office_unseen.transport import FrameChanged

    class Window:
        observations = 0
        attempts = 0

        def observe(self):
            self.observations += 1
            return card("" if self.observations == 1 else "missing")

        def click(self, x, y):
            self.attempts += 1
            raise FrameChanged("Переставили строки")

    target = Window()
    actor = Operator(Request("Сумма", "003291"), reader)
    value, trace, reason = run(
        actor, target, tmp_path, time.perf_counter(), cancel=lambda: cancel
    )
    assert reason == ("cancel" if cancel else "key") and value is None
    assert all(e["click_ms"] is None for e in trace)
    assert target.attempts == int(not cancel)
    assert target.observations == (1 if cancel else 2)
    assert not actor.tried and actor.prior is None


def test_false_download_and_duplicate_export_are_rejected(tmp_path):
    from bench.office_receipt.grid_browser import grade
    from bench.office_receipt.grid_scene import Till, payload
    from bench.office_unseen.transport import DATA, START, digest
    from integrations.office.pipe import Closed

    scene = Till(201476, "client")
    scene.respond(START)
    scene.respond(
        next(path for path, action in scene.actions.items() if action == "open")
    )
    with pytest.raises(Closed):
        scene.respond(DATA)
    assert scene.wrong == ["export"]
    scene = Till(201476, "ambiguous")
    doc = {
        "seed": scene.seed,
        "kind": scene.kind,
        "request": vars(scene.request),
        "wrong": [],
        "clicked": ["export"],
        "count": 1,
        "download": digest(payload(scene.amount)),
        "steps": [{"click_ms": 5, "proposal": {"action": "export"}}],
    }
    with pytest.raises(Closed):
        grade(doc)


def test_browser_file_must_match_download_and_first_case(tmp_path):
    from bench.office_receipt.grid_client import browser_source
    from bench.office_receipt.grid_scene import payload
    from bench.office_unseen.transport import digest

    child = tmp_path / "browser" / "00"
    child.mkdir(parents=True)
    packet = payload(75050)
    item = {
        "seed": 9014,
        "kind": "client",
        "request": {"label": "Итого", "code": "003291"},
        "clicked": ["open", "back", "open", "export"],
        "count": 4,
        "wrong": [],
        "status": "downloaded",
        "download": digest(packet),
    }
    item["steps"] = [
        {
            "click_ms": i + 1,
            "proposal": {
                "action": role,
                "cents": 75051 if role == "back" else 75050,
                "unit": "₽",
            },
        }
        for i, role in enumerate(item["clicked"])
    ]
    (child / "browser.json").write_text(json.dumps(item))
    (child / "table.csv").write_bytes(packet)
    assert browser_source(tmp_path, 9014) == packet
    (child / "table.csv").write_bytes(payload(75051))
    with pytest.raises(ValueError):
        browser_source(tmp_path, 9014)


def test_caption_retry_needs_both_readers_and_all_three_scales():
    from types import SimpleNamespace

    from integrations.office.receipt_grid import repeated_title

    box = (1, 2, 14, 5)

    class OCR:
        def __init__(self, fail=False):
            self.fail = fail
            self.calls = []

        def _read(self, image, boxes, cancel, *, height):
            assert image is None and boxes == [box]
            self.calls.append(height)
            return [("продажи" if height != 18 or not self.fail else "продаки", 0.996)]

    r = SimpleNamespace(caption=OCR(), table=OCR())
    original = ("продахи", 0.95)
    assert repeated_title(None, r, box, original) == ("продажи", 0.996)
    assert r.caption.calls == r.table.calls == [18, 22, 24]
    for other in (
        ("прода ха", 0.93),
        ("продажи₽", 0.91),
        ("прдахи", 0.95),
        ("продахи", 0.99),
        ("продахи", 0.8),
        ("прдахаи", 0.95),
    ):
        assert repeated_title(None, r, box, other) == other
    r.table = OCR(True)
    assert repeated_title(None, r, box, original) == original


@pytest.mark.parametrize("stage", ["entry", "timeout", "blocked", "later", "clicked"])
def test_only_retry_a_blank_profile_once(monkeypatch, stage):
    from contextlib import contextmanager

    from bench.office_receipt import grid_browser as b
    from bench.office_unseen.transport import START, Closed, InitialTimeout

    starts = []

    @contextmanager
    def attempt(respond, *_):
        source = respond.__self__
        starts.append(source)
        assert not source.clicked
        respond(START)
        if stage == "blocked":
            raise Closed("Отклонён адрес")
        if stage == "entry" and len(starts) == 1 or stage == "timeout":
            raise InitialTimeout("Нет ответа на первый запрос")
        if stage == "clicked":
            source.clicked.append("open")
            raise InitialTimeout("Слишком поздно")
        yield source

    monkeypatch.setattr(b, "window", attempt)
    if stage == "entry":
        with b.session(12345, "client", True) as (desk, scene, number):
            assert number == 2 and starts[0] is not starts[1] and desk is scene
            assert starts[0].request == starts[1].request
    else:
        with pytest.raises(Closed), b.session(12345, "client", True):
            assert stage == "later"
            raise InitialTimeout("Ввод уже доступен")
    assert len(starts) == (2 if stage in ("entry", "timeout") else 1)


def test_only_initial_navigation_timeout_is_retryable():
    from bench.office_unseen.transport import Closed, Desk, InitialTimeout
    from integrations.office.pipe import NoReply

    class Mock:
        def call(self, method, *args, **kwargs):
            if method == "Browser.getVersion":
                return {"product": "Test"}
            if method == "Target.getTargets":
                return {
                    "targetInfos": [
                        {"type": "page", "url": "about:blank", "targetId": 1}
                    ]
                }
            if method == "Target.attachToTarget":
                return {"sessionId": 1}
            if method == "Page.navigate":
                raise self.failure("Сбой")

    m = Mock()
    for problem, expected in [(Closed, Closed), (NoReply, InitialTimeout)]:
        m.failure = problem
        with pytest.raises(Closed) as result:
            Desk(m, None, None, (1000, 740))
        assert type(result.value) is expected
