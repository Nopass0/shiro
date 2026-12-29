"""Cross-check values under real Win32 headers without exposing other rows."""

from __future__ import annotations

import base64
from pathlib import Path

import cv2
import pytest

from shira.camera import Camera, Cancelled
from shira.watch import Watch, private
from shira.window_compare import ordered, request, separate_columns

ROOT = Path(__file__).resolve().parents[1]
GOAL = "Пакет 69341 | 13.08.2027 | 36 466,69"
OTHER = "Invoice 40997 | 2031-01-05 | 52 784,21 €"


def data(name="ru"):
    return cv2.imread(str(ROOT / "data/window-row" / f"compare-{name}.png"))


def packet(frame, goal, *, click=False):
    h, w = frame.shape[:2]
    p = {
        "op": "watch",
        "target": f"На форме сверка «{goal}»",
        "hint": True,
        "stream": 32,
        "height": h,
        "width": w,
        "rgb": base64.b64encode(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)).decode("ascii"),
    }
    if click:
        p["choose_row"] = True
    return p


def test_three_independent_fields_same_visible_line():
    frame = data()
    cam = Camera(None, ROOT / "models")
    p = packet(frame, GOAL)
    out = cam.inspect(p)
    assert out["found"] and out["label"] == GOAL
    assert out["source"] == "paper-compare"
    assert out["hint"] and not out["safe"] and not out["unique"]
    assert "action" not in out
    assert cam.reader is None
    for box, x in zip([out["bbox"], *out["fields"]], [53, 240, 388], strict=True):
        l, t, r, b = box
        assert l < x / frame.shape[1] < r and t < 93 / frame.shape[0] < b
    assert "69339" not in str(out)
    # Other visible rows have BOTH matching values. Alter one field of
    # the target only. Never borrow the amount from its neighbours.
    moved = frame.copy()
    moved[84:103, 340:460] = frame[124:143, 340:460]
    for key, changed, case in [
        (GOAL, moved, "amount"),
        (GOAL.replace("13.08", "12.08"), frame, "date"),
        (GOAL.replace("66,69", "66,68"), frame, "amount"),
        (GOAL.replace("66,69", "66,69 $"), frame, "amount"),
        (GOAL.replace("36 466", "-36 466"), frame, "amount"),
        (GOAL.replace("13.08", "12.08").replace("66,69", "66,68"), frame, "both"),
        (GOAL.replace("341", "340"), frame, "id"),
    ]:
        ans = cam.inspect(packet(changed, key))
        assert ans["discrepancy"] == case and not ans["found"]
        assert ans["label"] == "" and not ans["safe"] and "fields" not in ans
    assert cam.inspect(packet(frame, GOAL.replace("13.08.2027", "2027-08-13")))["found"]
    assert cam.inspect(packet(frame, GOAL.replace("36 466,69", "36466.69")))["found"]
    with pytest.raises(Cancelled):
        cam.inspect(p, lambda: True)


def test_ambiguity_and_missing_cells():
    frame = data()
    cam = Camera(None, ROOT / "models")
    for left, right in ((185, 320), (330, 480)):
        broken = frame.copy()
        broken[84:103, left:right] = 255
        assert not cam.inspect(packet(broken, GOAL))["found"]
    frame[144:163, :150] = frame[84:103, :150]
    result = cam.inspect(packet(frame, GOAL))
    assert not result["found"] and not result["safe"]


def test_date_and_amount_grammar():
    for bad in (
        "",
        "a 12 | 31.12.2000 | 45,00",
        "Пакет 341 | 11.31.2026 | 10,00",
        "Пакет 341 | 29.02.2100 | 10,00",
        "Пакет 341 | 2026-02-29 | 10.00",
        "Пакет 341 | 2024-02-29 | 11.9",
        GOAL + " | 2,25",
        GOAL + " € $",
        GOAL.replace("69341", "69341a"),
        GOAL.replace(" | ", "|"),
        GOAL.replace("466,69", "4669"),
    ):
        assert request(bad) is None, bad
    assert request("Lot 342 | 29.02.2024 | -1 482.44 $")
    assert request("Бюджет 342 | 2000-02-29 | +2 301,18 ₽")


def test_merged_table_pair_is_narrow_preview_exception_only():
    frame = data("columns")
    cam = Camera(None, ROOT / "models")
    p = packet(frame, OTHER)
    out = cam.inspect(p)
    assert out["found"] and not out["safe"] and out["source"] == "paper-compare"
    # Exact-label mode, row-only hint and explicit confirmation retain
    # the old privacy decision even for the same unchanged application.
    for extra in [
        {"hint": False, "target": "Invoice 40997"},
        {"hint": True, "target": "На форме строка «Invoice 40997»"},
        {"hint": True, "target": "На форме сумма «52 784,21 €»"},
        {"choose_row": True},
    ]:
        ans = cam.inspect({**p, **extra})
        assert ans["protected"] and not ans["found"] and not ans["safe"]
        assert cam.watcher.last is None and not cam.watcher.index.cache
    assert cam.reader is None


def test_table_splitter_needs_real_boundaries_headers_and_both_readers(monkeypatch):
    frame = data("columns")
    watcher = Watch(ROOT / "models", None)
    parts = watcher.index(frame, repeated=True)
    assert private(parts)
    rows, numbers = watcher._compare_readers()

    def valid(img=frame, items=parts):
        return separate_columns(img, items, rows, numbers, lambda: False)

    assert valid()
    assert not valid(items=[*parts, (0.01, 0.2, 0.36, 0.24, "password", 1.0)])
    bad = next(p for p in parts if private([p]))
    for s in (
        "карта 1234 5678 9012 3456",
        "1234567890123456",
        "password",
        "api key",
        "123456789012345x",
        "номер карты 1234567890123456",
    ):
        assert not valid(items=[*parts, (*bad[:4], s, 0.99)])
    assert not valid(
        items=[(*p[:4], "count" if p[4] == "date" else p[4], p[5]) for p in parts]
    )
    blank = frame.copy()
    blank[:40] = 255
    assert not valid(img=blank)
    # This frame has a joined amount and date in the third and fourth
    # columns. Erase an actual rule, join the digits, and swap the titles.
    for defect in ("rule", "tight", "labels", "decimal", "bar"):
        altered = frame.copy()
        if defect == "rule":
            altered[:40, 624:630] = 255
        if defect == "tight":
            altered[208:236, 624:634] = 30
        if defect == "bar":
            altered[210:234, 609:621] = 255
        if defect == "labels":
            altered[:30, 435:622] = frame[:30, 630:817]
            altered[:30, 630:817] = frame[:30, 435:622]
        if defect == "decimal":
            altered[207:235, 500:617] = 255
        assert not valid(img=altered), defect
    monkeypatch.setattr(
        numbers, "read", lambda *args, **kwargs: [[("00.00.0000", 1.0)] * 2] * 2
    )
    assert not valid()


def test_confirmation_cannot_reuse_preview_and_needs_ppocr(monkeypatch):
    frame = data()
    cam = Camera(None, ROOT / "models")
    assert cam.inspect(packet(frame, GOAL))["found"]
    called = []

    def reject(image, candidates, cancel):
        called.append(len(candidates))
        return []

    monkeypatch.setattr(cam.watcher, "accurate", reject)
    p = packet(frame, GOAL, click=True)
    refused = cam.inspect(p)
    assert called and not refused["safe"] and not refused["found"]
    assert not cam.inspect({**p, "target": "На форме сверка «Пакет 69341»"})["safe"]
    with pytest.raises(ValueError):
        cam.inspect({**p, "hint": False})
    with pytest.raises(ValueError):
        cam.inspect({**p, "target": "Пакет 69341"})
    with pytest.raises(ValueError):
        cam.inspect({k: v for k, v in p.items() if k != "rgb"})


def test_positive_with_real_full_reader():
    path = ROOT / ".local/models"
    if not (path / "rec.onnx").exists():
        pytest.skip("requires local PP-OCR")
    cam = Camera(path, ROOT / "models")
    good = cam.inspect(packet(data(), GOAL, click=True))
    assert good["safe"] and good["unique"] and good["source"] == "verified-row"
    assert good["label"] == "Пакет 69341" and good["reference"] == GOAL
    assert not good.get("hint") and len(good["fields"]) == 2
    wrong = cam.inspect(packet(data(), GOAL.replace("66,69", "66,68"), click=True))
    assert not wrong["safe"] and not wrong["found"] and "fields" not in wrong


def test_distant_cells_require_their_own_column_headings():
    camera = Camera(None, ROOT / "models")
    frame = data()
    assert camera.inspect(packet(frame, GOAL))["found"]
    for defect in ("blank", "erased", "swapped", "other title", "line"):
        altered = frame.copy()
        if defect == "erased":
            altered[:22, :] = 255
        elif defect == "blank":
            altered[:20, 192:343] = 255
        elif defect == "swapped":
            altered[:20, 192:343] = frame[:20, 347:498]
            altered[:20, 347:498] = frame[:20, 192:343]
        elif defect == "other title":
            altered[:20, 347:498] = frame[:20, 502:653]
        elif defect == "line":
            altered[:22, 343:347] = 255
        result = camera.inspect(packet(altered, GOAL))
        assert not result["found"] and not result["safe"], defect


def test_joined_digits_must_be_in_the_printed_order():
    pair = ["38 026,32 €", "13.02.2030"]
    assert ordered("380263213022030", pair)
    assert ordered("3802632613022030", pair)
    assert ordered("з80263213022030", pair)
    assert ordered("130220303802632", pair[::-1])
    for value in [
        "130220303802632",
        "380263313022030",
        "380263213022031",
        "38026320130220300",
        "3380263213022030",
        "1234567890123456",
    ]:
        assert not ordered(value, pair)
    assert not ordered("3802632613022030", ["38 026,32", "13.02.2030"])


def test_only_compare_may_check_twenty_four_rivals_and_every_one_is_read(monkeypatch):
    image = data()
    calls = []
    watcher = Watch(ROOT / "models", None)
    key = "Пакет 69341"

    def reject(frame, checks, cancel):
        calls.append(len(checks))
        return []

    monkeypatch.setattr(watcher, "accurate", reject)
    parts = [
        (0.02, 0.07 + 0.034 * i, 0.16, 0.101 + 0.034 * i, f"пакет {69341 + i}", 0.98)
        for i in range(25)
    ]
    for table, n in [(False, 16), (False, 17), (True, 17), (True, 24), (True, 25)]:
        result = watcher._exact(
            image, key, key.lower(), parts[:n], lambda: False, table=table
        )
        assert not result["found"] and not result["safe"]
    assert calls == [16, 17, 24]


def test_re_read_clipped_index_never_invents_text(monkeypatch):
    frame = data()
    target = packet(frame, GOAL)["target"]
    watcher = Watch(ROOT / "models", None)
    parts = watcher.index(frame)
    preview = watcher.form_hint(frame, target, lambda: False, parts)
    assert preview["found"]
    clipped = [(*p[:4], p[4].replace("69341", "6941"), p[5]) for p in parts]
    # Keep the full row-localization check unchanged in this subtest.
    monkeypatch.setattr(watcher, "form_hint", lambda *args: preview)
    monkeypatch.setattr(
        watcher,
        "_exact",
        lambda *args, **kwargs: pytest.fail("conflicting or weak compact crop"),
    )
    for bad, p in [("пакет 6941", 0.99), ("пакет 69341", 0.89), ("пакет 69347", 0.98)]:

        def read(gray, boxes, bad=bad, p=p):
            assert len(boxes) == 1
            return [(bad, p)]

        monkeypatch.setattr(watcher.index.reader, "read", read)
        verdict = watcher._choice(frame, target, clipped, lambda: False)
        assert not verdict["found"] and not verdict["safe"]
