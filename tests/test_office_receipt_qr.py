from __future__ import annotations

import base64
import json
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from bench.office_receipt import fiscal
from integrations.office import receipt
from integrations.office import receipt_qr as qr
from integrations.office.receipt_scan import Reader, Reading, lexical


def test_no_information_other_than_core_fields():
    stamp = fiscal.stamp(75050).encode()
    assert qr.payload(stamp) == 75050
    assert qr.payload(stamp.replace(b"2033", b"203309")) == 75050
    assert qr.payload(b"&".join(reversed(stamp.split(b"&")))) == 75050
    assert qr.payload(fiscal.stamp(0).encode()) == 0
    assert qr.payload(fiscal.stamp(505).encode()) == 505
    assert qr.payload(stamp.decode()) is None
    assert qr.payload(stamp * 5) is None


@pytest.mark.parametrize(
    "bad",
    (
        b"750.5",
        b"0750.50",
        b"750.500",
        b"750,50",
        b"+750.50",
        b"-750.50",
        b"750.50\n",
        b"750.5O",
        b"750.50 ",
        b"7e2",
        b"750%2e50",
        b"1234567890.12",
        b"750.50&s=750.50",
    ),
)
def test_amount_is_a_single_unsigned_decimal(bad):
    stamp = fiscal.stamp(75050).encode()
    assert qr.payload(stamp.replace(b"750.50", bad)) is None


@pytest.mark.parametrize(
    ("old", "new"),
    [
        (b"20260218", b"20260229"),
        (b"2033", b"2460"),
        (b"2033", b"2033009"),
        (b"T", b""),
        (b"fp", b"f"),
        (b"i=", b"n="),
        (b"n=1", b"n=2"),
        (b"n=1", b"n=1&k=0"),
        (b"n=1", b"n=1\x00"),
        (b"i=0", b"i="),
        (b"fp=0", b"fp=12345678901"),
        (b"fn=", b"fn=1"),
        (b"t=", b"https://invalid.example/?t="),
        (b"n=1", b"n=1\r\n"),
    ],
)
def test_malformed_codes_urls_and_returns(old, new):
    assert qr.payload(fiscal.stamp(15161).encode().replace(old, new)) is None


def test_two_ocr_votes_and_sign():
    first = [("=180.39", 0.93)]
    second = [("180.39", 0.86), ("=180.39", 0.92)]
    assert qr.one_amount(first, second) == 18039
    assert qr.one_amount(first, [("180.38", 0.71), *second]) is None
    assert qr.one_amount(first, [("-180.39", 0.99), *second]) is None
    assert qr.one_amount(first, [("−180.39", 0.99), *second]) is None
    for sep in ("..", ".,", ",,", ", ."):
        assert qr.one_amount([(f"180{sep}39", 0.94)], [("180.39", 0.99)] * 4) is None
        assert qr.one_amount(first, [(f"180{sep}39", 0.61), *second]) is None
    assert qr.one_amount([], []) is None
    assert qr.one_amount(first, []) is None
    assert qr.one_amount([], second) is None


def test_different_repetitions_are_not_a_proof(monkeypatch):
    boxes = [(199, 76, 307, 90), (197, 111, 305, 125)]
    docs = [(box, 7345, True, True) for box in boxes]
    monkeypatch.setattr(qr, "best_number", lambda *args: docs)
    pixels = np.zeros((164, 320), np.uint8)

    def check(hints):
        monkeypatch.setattr(qr, "hints", lambda *args: hints)
        return qr.corroborate(
            SimpleNamespace(), pixels, pixels, boxes, None, Reading("label")
        )

    assert check([set(), set()]).amount is None
    assert check([{lexical("Книги")}, {lexical("Журналы")}]).amount is None
    assert check([{lexical("Сдача")}, {lexical("Цена")}]).amount is None
    assert check([{lexical("Скидка")}, {lexical("НДС")}]).amount is None
    assert check([{lexical("Безналичными")}, set()]).amount == 7345
    docs[0] = (boxes[0], 7345, True, False)
    docs[1] = (boxes[1], 7346, True, True)
    assert check([{lexical("Безналичными")}, set()]).amount is None
    docs[0] = (boxes[0], 7345, False, True)
    assert check([{lexical("Безналичными")}, set()]).amount is None
    docs[0] = (boxes[0], 7345, True, True)
    docs[1] = (boxes[1], 7346, True, True)
    assert check([{lexical("Безналичными")}, {lexical("Наличными")}]).amount is None
    assert check([{lexical("Аванс")}, {lexical("Внесено")}]).amount is None


def test_bad_transport_and_missing_module(monkeypatch):
    import sys

    monkeypatch.setitem(sys.modules, "zxingcpp", None)
    assert qr.extract(np.zeros((35, 35, 3), np.uint8)).status == "code_unavailable"
    assert qr.match(None, None, qr.Check("code_missing"))[0].amount is None


def test_corrupt_decimal_blocks_payment_fallback():
    proof = Reading("number_format")
    assert qr.proposed(None, None, None, None, None, proof) == ([], False)


@pytest.mark.parametrize("seed", (88361081, 88361153))
def test_two_dots_are_not_one_even_when_the_ocr_disagrees(reader, seed):
    for kind in ("bad_decimal", "bad_decimal_paid"):
        img, _ = fiscal.draw(seed, kind)
        assert qr.inspect(reader, img)[0].amount is None


@pytest.fixture(scope="module")
def reader():
    pytest.importorskip("zxingcpp")
    return Reader()


@pytest.mark.parametrize(
    "case",
    (
        "duplicate_code",
        "double_stamp",
        "other_code",
        "broken_stamp",
        "no_code",
        "link",
        "op",
    ),
)
def test_not_exactly_one_code_does_not_call_ocr(reader, monkeypatch, case):
    img, _ = fiscal.draw(6417312, case)

    def refuse(*args):
        raise AssertionError("OCR не должен видеть неподдерживаемый кадр")

    monkeypatch.setattr(qr, "fields", refuse)
    result, _ = qr.inspect(reader, img)
    assert result.amount is None
    assert result.reason in ("code_missing", "code_many", "code_invalid")


def test_crop_uses_no_code_or_other_metadata(reader):
    for case in ("normal", "side", "payment", "code_off"):
        img, _ = fiscal.draw(295715, case, value=75050)
        raw = cv2.imencode(".png", img)[1].tobytes()
        result = receipt.verify(raw, "fiscal", "Итог чека", reader=reader)
        assert set(result) == {
            "source",
            "query",
            "mode",
            "cents",
            "unit",
            "status",
            "crop",
        }
        assert result["unit"] == ""
        if case == "code_off":
            assert result["status"] == "code_conflict"
            assert not result["crop"] and result["cents"] is None
        else:
            assert result["status"] == ("found" if case == "payment" else "read")
            assert result["cents"] == 75050
            crop = cv2.imdecode(
                np.frombuffer(base64.b64decode(result["crop"]), np.uint8),
                cv2.IMREAD_COLOR,
            )
            assert 30 <= crop.shape[1] <= 900 and 12 <= crop.shape[0] <= 120
            assert qr.extract(crop).status == "code_missing"
        assert "fn=" not in json.dumps(result)


def test_holdout_cannot_be_cherry_picked():
    from bench.office_receipt.code import run

    with pytest.raises(ValueError):
        run("test", count=1)
    with pytest.raises(ValueError):
        run("test", first=1)
    with pytest.raises(ValueError):
        run("test", letters_only=True)


def test_payment_role_head_is_independent_of_numbers():
    import hashlib
    from pathlib import Path

    path = Path("models/receipt_payment.onnx")
    report = json.loads(
        Path("reports/receipt_payment_train.json").read_text(encoding="utf8")
    )
    assert report["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    assert report["synthetic"] and report["parameters"] == 34411
    classifier = qr.Payment(path)
    pixels = np.full((80, 250), 255, dtype=np.uint8)
    assert classifier.read(pixels, []) == []
    scores = classifier.read(pixels, [(10, 10, 238, 60)])
    assert scores.shape == (1, 3) and tuple(scores[0]) == (1, 0, 0)
    with pytest.raises(ValueError):
        classifier.read(pixels, [(0, 0, 1, 1)] * 25)


def test_explicit_captions_and_amounts_win_over_guessed_roles():
    assert qr.payment_label("БЕЗНАЛИЧНЫМП", 0.76) in qr.PAYMENT
    assert qr.payment_label("БЕ3НАЛИЧНЫМП", 0.76) not in qr.PAYMENT
    row = qr.recognized_role("БЕЗНАЛПЧННМА", 0.61, (0.01, 0.01, 0.98))
    assert row in qr.PAYMENT
    for role in ((0.01, 0.97, 0.02), (0.01, 0.01, 0.98)):
        for caption in ("НДС", "ПОДЫТОГ", "ЦЕНА", "СДАЧА", "ИТОГО БЕЗ НДС"):
            assert qr.recognized_role(caption, 0.71, role) in qr.AVOID
        assert qr.recognized_role("Ромашка", 0.99, role) is None
        assert qr.recognized_role("15.75", 0.81, role) is None
        assert qr.recognized_role("ИТОГ", 0.75, role) in qr.NORMAL
        assert qr.recognized_role("КАРТОЙ", 0.76, role) in qr.PAYMENT


def test_control_requires_every_case_and_rejects_one_wrong_amount():
    records = {
        k: {"n": 2, "correct" if k in fiscal.GOOD else "refused": 2}
        for k in fiscal.TRIALS
    }
    report = {"cases": 2, "runs": records}
    assert fiscal.safe(report)
    records["prepayment"] = {"n": 2, "refused": 1, "wrong": 1}
    assert not fiscal.safe(report)
    del records["prepayment"]
    assert not fiscal.safe(report)
