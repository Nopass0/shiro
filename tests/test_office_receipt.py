from __future__ import annotations

import base64
import hashlib
import json
import struct

import cv2
import numpy as np
import pytest

from bench.office_receipt.client import statement
from integrations.office import receipt as wire
from integrations.office.receipt_paper import agree, money
from integrations.office.receipt_scan import (
    LABEL_KEYS,
    Reader,
    consensus,
    lexical,
    parse,
)
from integrations.office.receipt_words import LABELS


@pytest.fixture(scope="module")
def reader():
    return Reader()


def test_title_vocabulary():
    assert len(LABEL_KEYS) == len(LABELS) - 1 == 28
    assert all(lexical(x) and not any(c.isdigit() for c in x) for x in LABELS[1:])


@pytest.mark.parametrize(
    ("s", "amount", "unit"),
    [
        ("-750,51 ₽", -75051, "₽"),
        ("1,055.12 $", 105512, "$"),
        ("0,50 руб.", 50, "₽"),
        ("−1\u202f222,03 €", -122203, "€"),
        ("0,00", 0, ""),
        ("755.25 USD", 75525, "$"),
    ],
)
def test_units(s, amount, unit):
    assert parse(s) == (amount, unit)


@pytest.mark.parametrize(
    "s",
    [
        "10,2",
        "075,22",
        "0,00.00",
        "055.28",
        "10,.99",
        "9,999,99",
        "16 72.00",
        "01.00",
        "0.2",
        "-0.00",
        "90,00%",
        "750.51 руб. 11",
        "11,10 $€",
        "₪12,12",
        "12.34 13.45",
    ],
)
def test_invalid_numbers(s):
    assert parse(s) is None


def test_independent_votes():
    trial = [("12.09", 0.99)] * 4
    assert consensus(trial, trial) == (1209, "")
    for s in ["12,90", "-12,09", "12.09 ₽", "12", "12.09 €"]:
        assert consensus(trial, [(s, 0.99)] * 3) is None
    assert consensus([("12.09", 0.8)] * 4, trial) is None
    assert consensus([*trial, ("12.00", 0.62)], trial) is None


@pytest.mark.parametrize(
    "s",
    [
        "--750.00",
        "-750.00",
        "=750..00",
        "750.00%",
        "750.0",
        "=750.000",
        "+750,00",
        "7 50.00",
        "750.0 0",
        "750.00\n",
        "۷۵۰.۰۰",
    ],
)
def test_thermal_refusal(s):
    assert money(s) is None
    assert agree([(s, 1.0)] * 3, [("=750.00", 0.98)]) is None


def test_thermal_agreement():
    assert money("= 750.00") == 75000
    yes = [("=750.00", 0.99)] * 3
    assert agree(yes, [("=750.00", 1.0)]) == 75000
    assert agree(yes, [("-750.00", 0.96)]) is None
    assert agree(yes, [("=750.10", 0.98)]) is None
    assert agree([*yes, ("-750.00", 0.74)], yes) is None


def test_parts_of_a_single_thermal_number_must_share_a_baseline():
    from integrations.office.receipt_paper import single_field

    left, right = (122, 58, 165, 81), (168, 59, 201, 84)
    assert single_field([]) is None
    assert single_field([left]) == left
    assert single_field([left, right]) == (122, 58, 201, 84)
    assert single_field([right, left]) == (122, 58, 201, 84)
    assert single_field([left, (153, 56, 203, 82)]) == (122, 56, 203, 82)
    assert single_field([left, (168, 83, 201, 106)]) is None
    assert single_field([left, (188, 60, 215, 82)]) is None
    assert single_field([left, (130, 62, 156, 77)]) is None
    assert single_field([left, right, (203, 59, 225, 84)]) is None


def test_complete_adjacent_values_cannot_be_joined(monkeypatch):
    from integrations.office import receipt_paper as p

    # Два полноценных значения с промежутком всего три пикселя.
    monkeypatch.setattr(p, "confirm", lambda *args: ((8, 58, 68, 81), "read"))
    joined = [(118, 58, 177, 81), (180, 59, 241, 84)]
    assert p.single_field(joined) is not None

    class Fake:
        def __init__(self):
            self.thermal = self

        def read(self, frame, boxes, sizes=()):
            return (
                [[("1", 0.99)] for _ in boxes]
                if sizes
                else [("12.34", 0.95)] * len(boxes)
            )

        def paddle(self):
            return self

    pixels = np.full((160, 320, 3), 248, dtype=np.uint8)
    blocked, _ = p.read_fields(Fake(), pixels, pixels[:, :, 0], joined, [], None)
    assert blocked.reason == "several_numbers" and blocked.amount is None


@pytest.mark.parametrize(
    "rows, expected",
    [
        ([], False),
        ([(12, "12.34")], False),
        ([(12, "12.34"), (13, "12.34")], False),  # две рамки одной строки
        ([(12, "12.34"), (35, "14.56")], False),
        ([(12, "12.34"), (35, "12.34")], True),
        ([(12, "12.34"), (35, "12.34"), (108, "90.99")], False),
        ([(12, "12.34"), (35, "12.34"), (65, "90.99")], True),  # сам итог
    ],
)
def test_check_other_rows_can_veto_but_cannot_replace_the_reading(rows, expected):
    from integrations.office.receipt_paper import conflicting_repetition

    tags = dict(rows)

    class BlankSecondary:
        def read(self, frame, boxes):
            return [[] for box in boxes]

    class Sim:
        thermal = BlankSecondary()

        def read(self, frame, boxes):
            return [(tags[top], 0.96) for _, top, _, _ in boxes]

        def paddle(self):
            return self

    gray = np.zeros((144, 320), np.uint8)
    boxes = [(150, y, 215, y + 18) for y, _ in rows]
    assert (
        conflicting_repetition(Sim(), gray, gray, boxes, (150, 65, 215, 83), 9099)
        is expected
    )


def test_benchmark_checks_both_rejections_and_recall():
    from bench.office_receipt.paper import POSITIVE, TRIALS, accepted

    runs = {
        v: {
            "cases": 2,
            "correct": int(v in POSITIVE),
            "refused": 2 - int(v in POSITIVE),
        }
        for v in TRIALS
    }
    report = {"cases": 2, "runs": runs}
    assert accepted(report)
    runs["thin"] = {"cases": 2, "refused": 2}
    assert not accepted(report)
    runs["thin"] = {"cases": 2, "correct": 2}
    runs["discount"] = {"cases": 2, "wrong": 1, "refused": 1}
    assert not accepted(report)
    del runs["discount"]
    assert not accepted(report)


def test_detection_reuse_preserves_result(reader):
    from bench.office_receipt.paper import synthetic
    from integrations.office.receipt_paper import fields, read_fields, total

    for variant in ("clear", "duplicate"):
        image, _ = synthetic(98056174, variant, 75050)
        direct, _ = total(reader, image)
        reused, _ = read_fields(reader, *fields(reader, image))
        assert direct == reused


def test_lazy_models_for_explicit_sources():
    from bench.office_receipt.paper import synthetic
    from integrations.office.receipt_paper import total

    paper = Reader()
    image, _ = synthetic(98056174, "clear", 75050)
    result, _ = total(paper, image)
    assert result.amount == 75050
    assert {"panel", "numbers", "caption", "table"}.isdisjoint(vars(paper))
    ordinary = Reader()
    image = wire.decode(statement(98056174, "regular"))
    assert ordinary.scan(image, "Итого")[0].amount == 75050
    assert "panel" not in vars(ordinary)


def test_only_explicit_packets():
    op = {
        "image": base64.b64encode(b"opaque file").decode(),
        "mode": "image",
        "query": "Итого",
    }
    for extra in ("book", "target", "answer", "price", "path", "location"):
        assert wire.process(json.dumps({**op, extra: ""}).encode()) == {
            "error": "invalid"
        }
    for query in (
        "12 345,70",
        "Итого 120,00",
        "ИТОГО%",
        "К ОПЛАТЕ\n",
        "",
        None,
        "Я" * 49,
    ):
        with pytest.raises(ValueError):
            wire.verify(b"a", "image", query)
    for raw in [b"{}", b"bad", b"[]", b"null", b"[\x00]", b'{"a":2,"a":1}']:
        assert wire.process(raw) == {"error": "invalid"}


def test_pixels_are_bounded():
    jpg = statement(98056174, "monitor")
    png = statement(98056174, "regular")
    assert wire.shape(png) == (1280, 720)
    assert wire.shape(jpg) == (1920, 1080)
    for data in (
        b"",
        png[:17],
        png[:16] + struct.pack(">II", 8193, 1280) + png[24:],
        png[:16] + struct.pack(">II", 5000, 4000) + png[24:],
        b"\xff\xd8\xff\xd9" + b"0" * 36,
        b"\xff\xd8\xff\xe0\xff\x00" + b"a" * 25,
        b"\xff\xd8\xff\xc0\x00\x02" + b"\x03" * 31,
    ):
        with pytest.raises(ValueError):
            wire.shape(data)
    alpha = np.zeros((120, 180, 4), np.uint8)
    alpha[:, :, :3] = 255
    with pytest.raises(ValueError):
        wire.decode(cv2.imencode(".png", alpha)[1].tobytes())


@pytest.mark.parametrize(
    ("mode", "expected"),
    [("regular", 75050), ("changed", 75051), ("monitor", 75050), ("duplicate", None)],
)
def test_visible_examples(mode, expected, reader):
    raw = statement(98056174, mode)
    result = wire.verify(
        raw, "monitor" if mode == "monitor" else "image", "Итого", reader=reader
    )
    assert result["cents"] == expected
    assert result["source"] == hashlib.sha256(raw).hexdigest()
    assert result["query"] == hashlib.sha256("Итого".encode()).hexdigest()
    if expected is None:
        assert (
            result["status"] == "duplicate"
            and not result["crop"]
            and not result["unit"]
        )
    else:
        assert result["status"] == "read" and result["unit"] == "₽"
        crop = base64.b64decode(result["crop"], validate=True)
        assert crop.startswith(b"\x89PNG\r\n\x1a\n")
        w, h = struct.unpack(">II", crop[16:24])
        assert 30 <= w <= 900 and 12 <= h <= 120
        assert set(result) == {
            "mode",
            "status",
            "query",
            "source",
            "cents",
            "unit",
            "crop",
        }


def test_visible_ambiguity_and_no_value_hint(reader):
    raw = statement(98056174, "regular")
    other = wire.verify(raw, "image", "Итого без НДС", reader=reader)
    assert other["cents"] == 62542
    assert wire.verify(raw, "image", "Итог", reader=reader)["cents"] is None
    assert wire.verify(raw, "image", "Всего", reader=reader)["cents"] is None


def test_paper_has_no_automatic_currency(reader):
    # В кассовой строке присутствует только знак равенства.
    from bench.office_receipt.paper import synthetic

    pixels, _ = synthetic(98056174, "clear", value=75050)
    raw = cv2.imencode(".png", pixels)[1].tobytes()
    reply = wire.verify(raw, "receipt", "Итог чека", reader=reader)
    assert reply["cents"] == 75050 and reply["status"] == "read" and reply["unit"] == ""
    with pytest.raises(ValueError):
        wire.verify(raw, "receipt", "Скидка", reader=reader)


@pytest.mark.parametrize(
    "case", ["discount", "decimal", "missing", "duplicate", "wrong_label"]
)
def test_reject_broken_paper(case, reader):
    from bench.office_receipt.paper import synthetic

    pixels, _ = synthetic(98056174, case, value=75050)
    raw = cv2.imencode(".png", pixels)[1].tobytes()
    reply = wire.verify(raw, "receipt", "Итог чека", reader=reader)
    assert reply["status"] != "read" and reply["cents"] is None
    assert not reply["unit"] and not reply["crop"]


def test_no_unsafe_stand_in_for_other_terms(reader):
    from integrations.office.receipt_scan import decide_title

    probabilities = np.zeros(len(LABELS), np.float32)
    probabilities[1] = 1
    assert decide_title(probabilities, [("Итого НДС", 0.99)] * 2, "Итого") != "yes"
    assert decide_title(None, [("цена", 0.99)] * 2, "Цена за штуку") == "no"
    assert decide_title(None, [("цена за штуку", 0.99)] * 2, "Цена за штуку") == "yes"
    assert (
        decide_title(
            None, [("цена за штуку", 0.99), ("цена за упаковку", 0.99)], "Цена за штуку"
        )
        == "maybe"
    )


def test_disallow_publishing_a_reduced_or_multi_model_held_split(tmp_path):
    from bench.office_receipt.stream import run

    with pytest.raises(ValueError):
        run("test", compare=[tmp_path / "nonexistent"])
    with pytest.raises(ValueError):
        run("test", diagnose=True)
    with pytest.raises(ValueError):
        run("test", first=2)


def test_untrusted_or_duplicate_transport_keeps_empty_response():
    raw = b'{"image":"QUJD","mode":"image","mode":"monitor","query":"Total"}'
    assert wire.process(raw) == {"error": "invalid"}
    assert wire.process(
        b'{"image":"QUJD","mode":"image","query":"Ab","credential":"A"}'
    ) == {"error": "invalid"}
