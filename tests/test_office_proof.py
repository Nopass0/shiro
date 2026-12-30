"""Зрение в отдельном временном процессе, без окна, микрофона и данных пользователя."""

import base64
import struct
import threading
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pytest

from bench.office_proof import ambiguous, client, layouts
from integrations.office import proof as p
from integrations.office import statement_browser as browser
from integrations.office.package import REQUIRED, RUNTIME
from shira.deskwork.office import read_document


@pytest.mark.parametrize(
    "text",
    [
        "12.037,05",
        "12,037.05",
        "12 037,05",
        "12\u00a0037,05",
        "12\u202f037,05",
        "12037,05",
        "12037.05",
    ],
)
def test_fixed_point_separators(text):
    assert p.cents(text) == 1_203_705
    assert p.cents("−" + text) == -1_203_705
    assert p.cents("-" + text) == -1_203_705


def test_fixed_point_refuses_rounding_ambiguous_and_negative_zero():
    assert p.cents("9 999 999 999 999,99") == p.MAX_CENTS
    for raw in (
        "1,234,56",
        "1.340.90",
        "-0.00",
        "−0,00",
        "01,00",
        "− 2,53",
        "1,020,1",
        "3.0",
        "1 24,00",
        "1000 012,00",
        "1,00 kg",
        "100.00 ",
        "10000000000000,00",
        "+2.02",
        "230",
        "1e3",
        "1.000",
        "1,23\n",
        "",
        None,
    ):
        assert p.cents(raw) is None, raw


def test_conflicting_and_low_confidence_never_coalesce():
    assert (
        p.absolute([("12 343,11", 0.95), ("12343.11", 0.9), ("12343,11", 0.8)])
        == 1_234_311
    )
    for samples in [
        [("123,45", 0.99), ("123,46", 0.87), ("123,45", 0.94)],
        [("123,45", 0.68)] * 4,
        [("123,45", 0.98), ("123,45", 0.96), ("12,3,45", 0.98)],
        [("123,45", 0.95), ("123,45", 0.39)],
        [("-1,00", 0.99)] * 4,
    ]:
        assert p.absolute(samples) is None


def test_single_cent_disagreement_in_any_image_forces_a_stop():
    certain = p.cell(101)
    unclear = p.cell()
    blank = p.cell("blank")
    seen = [[certain, unclear, blank]]
    hints = [[{101}, {100}, {"blank"}]]
    retried = [[certain, p.cell(100), blank]]
    assert p.combine(seen, hints, retried, hints) == retried
    assert p.combine(seen, hints, retried, [[{100}, {101}, {0}]]) == [[unclear] * 3]
    with pytest.raises(p.Uncertain):
        p.combine(seen, hints, [], [])


def test_group_punctuation_never_replaces_missing_digits(monkeypatch):
    shape = "##,###.##"
    monkeypatch.setattr(p, "marks", lambda *_: shape)
    reads = [("32,011,37", 0.99), ("32,011.37", 0.95), ("32,011,37", 0.99)]
    assert p.group_check(None, None, reads) == 3_201_137
    for value in (
        "32,011.38",
        "32,011,38",
        "32.011,37",
        "32,01137",
        "32.011.3",
        "32 011,37",
        "32,010.37",
    ):
        assert p.group_check(None, None, [*reads, (value, 0.98)]) is None
    reads = [("32,011,37", 0.99)] * 3
    assert p.group_check(None, None, reads) is None
    shape = "##.###,##"
    assert p.group_check(None, None, [("32,011.37", 0.98)] * 3) is None


def test_visible_minus_distinguishes_blank_and_faint_marks():
    glyph = np.full((24, 64), 255, np.uint8)
    glyph[11:13, 3:15] = 0
    glyph[4:20, 18:22] = 0
    glyph[4:20, 25:30] = 0
    assert p.printed(glyph, (0, 0, 64, 24))[0] == -1
    glyph[11:13, 3:15] = 255
    assert p.printed(glyph, (0, 0, 64, 24))[0] == 1
    glyph[11:13, 3:15] = 180
    assert p.printed(glyph, (0, 0, 64, 24)) is None
    dash = np.full((8, 24), 255, np.uint8)
    dash[3:5, 3:21] = 0
    assert p.printed(dash, (0, 0, 24, 8)) == (0, None)


def test_connected_at_one_level_still_requires_minus_stroke_twice():
    glyph = np.full((24, 64), 255, np.uint8)
    glyph[11:13, 3:12] = 0
    glyph[4:20, 13:24] = 0
    glyph[12, 12] = 180
    rect = (0, 0, 64, 24)
    assert p.printed(glyph, rect) == (-1, (12, 0, 64, 24))
    glyph[12, 12] = 0
    assert p.printed(glyph, rect) != (-1, (12, 0, 64, 24))
    glyph[12, 12] = 180
    glyph[5:19, 8] = 180
    assert p.printed(glyph, rect) is None


def test_cropped_or_incomplete_grid_not_accepted():
    gray = np.full((710, 1024), 255, np.uint8)
    xs = [47, 355, 550, 746, 977]
    ys = [267, 315, 363, 411]
    gray[ys, xs[0] : xs[-1] + 1] = 218
    gray[ys[0] : ys[-1] + 1, xs] = 218
    assert p.grid(gray) == (xs, ys)
    for clipped in [gray[:, 120:], gray[:360, :], gray[:411, :], gray[:, :960]]:
        with pytest.raises(p.Uncertain):
            p.grid(clipped)
    gray[300:396, xs[1]] = 255
    with pytest.raises(p.Uncertain):
        p.grid(gray)


def test_pixel_vote_requires_exact_digits_and_evidence_from_both_models(monkeypatch):
    nums = [("47,970.20", 0.97)] * 4
    other = [("47,970,20", 0.99), ("47,97020", 0.95), ("47,970.20", 0.90)]
    marks = "##,###.##"
    monkeypatch.setattr(p, "marks", lambda *_, **kw: marks if kw.get("narrow") else "")
    assert p.verify_punctuation(None, None, nums, other) == 4_797_020
    for error in (
        "47,970.21",
        "47,97021",
        "47,970.2",
        "47,970.200",
        "4,7970.20",
        "4a7,970.20",
        "−47,970.20",
        "+47,970.20",
        "47,970..20",
    ):
        assert (
            p.verify_punctuation(None, None, nums, [(error, 0.95), *other[1:]]) is None
        )
        assert (
            p.verify_punctuation(None, None, [*nums[:3], (error, 0.95)], other) is None
        )
    assert p.verify_punctuation(None, None, nums, [other[0]] * 3) is None
    assert (
        p.verify_punctuation(None, None, [nums[0], *[(nums[0][0], 0.65)] * 3], other)
        is None
    )
    marks = "##.###,##"
    assert p.verify_punctuation(None, None, nums, other) is None


def test_punctuation_spacing_and_em_dash_with_digits():
    def draw(offsets):
        gray = np.full((24, 96), 255, np.uint8)
        for x, s in offsets:
            gray[4 if s else 17 : 20, x : x + (9 if s else 3)] = 0
        return gray

    box = (0, 0, 96, 24)
    pair = [(4, 1), (17, 1)]
    assert p.punctuation_space(draw([*pair, (29, 0), (35, 1), (48, 1)]), box)
    for illegal in [
        [(29, 0), (34, 0), (39, 1), (52, 1)],
        [(29, 0), (42, 1), (55, 1)],
        [(38, 0), (43, 1), (56, 1)],
    ]:
        assert not p.punctuation_space(draw([*pair, *illegal]), box)
    long = draw([(31, 1), (45, 1)])
    long[11:13, 3:23] = 0
    assert p.printed(long, box) is None


def test_broken_amount_lab_rejects_a_guessed_sum_and_always_checks_controls():
    doc, answers = ambiguous.samples(552286)
    _, tables = read_document(doc)
    rows = tables[0][1:]
    assert len(answers) == len(rows) == 40
    assert all(p.cents(row[1]) is None for row in rows)
    assert all(
        tuple(map(p.cents, row[2:])) == pair
        for row, pair in zip(rows, answers, strict=True)
    )
    cells = [[p.cell(), p.cell(left), p.cell(right)] for left, right in answers]
    cells[4][0] = p.cell(answers[4][0])
    cells[2][2] = p.cell(answers[2][1] + 1)
    cells[9][1] = p.cell()
    result = ambiguous.evaluate(cells, answers)
    assert result["accepted_rows"] == [4]
    assert result["wrong_controls"] == [[2, 2]]
    assert result["unclear_controls"] == 1
    with pytest.raises(ValueError):
        ambiguous.evaluate([], answers)


def test_too_large_untrusted_input_and_cancel_do_not_reach_network(monkeypatch):
    def fail(*_, **__):
        raise AssertionError("Запрещено после отмены")

    monkeypatch.setattr(p, "Reader", fail)
    assert p.inspect("x", lambda: True, retake=fail) == ([], 1)
    for width, height in [(5000, 3000), (2660, 8400), (400, 390), (820, 18)]:
        raw = (
            b"\x89PNG\r\n\x1a\n"
            + b"\0\0\0\rIHDR"
            + struct.pack(">II", width, height)
            + b"x"
        )
        assert p.inspect(base64.b64encode(raw).decode()) == ([], 1)


def test_browser_rejects_hidden_proof_capture_paths_and_non_boolean_flags(monkeypatch):
    raw = base64.b64encode(client.artifacts(client.source())[1]).decode()
    request = {"body": raw, "proof": True, "capture": False, "visible": True}

    def fail(*_, **__):
        raise AssertionError("Окно не должно открыться")

    monkeypatch.setattr(browser, "view", fail)
    for overrides in (
        {"visible": False},
        {"capture": True},
        {"proof": 1},
        {"rows": []},
        {"path": "other"},
    ):
        with pytest.raises(ValueError):
            browser.serve({**request, **overrides}, threading.Event())


def test_proof_uses_only_own_surface_does_not_return_image(monkeypatch):
    raw = base64.b64encode(client.artifacts(client.source())[1]).decode()
    calls = []

    class Page:
        version = "Test"

        def call(self, method, params=None):
            calls.append(method)
            if method == "Page.getLayoutMetrics":
                return {"cssContentSize": {"width": 1000, "height": 2178}}
            if method == "Page.captureScreenshot":
                assert (
                    params["captureBeyondViewport"] and params["clip"]["height"] == 2178
                )
                return {"data": "frame"}
            assert method == "Page.bringToFront"

        def check_window(self):
            calls.append("window")

        def check(self):
            calls.append("check")

    @contextmanager
    def only(docx, *, capture, visible):
        assert capture and visible and not isinstance(docx, (str, Path))
        yield Page()

    def vision(data, cancel, *, retake):
        assert data == "frame" and not cancel()
        return [[p.cell(35), p.cell(), p.cell("blank")]], 1

    monkeypatch.setattr(browser, "view", only)
    monkeypatch.setattr(p, "inspect", vision)
    answer = browser.serve(
        {"body": raw, "proof": True, "capture": False, "visible": True},
        threading.Event(),
    )
    assert set(answer) == {"sha256", "visible", "version", "cells", "attempts"}
    assert calls.count("window") == 2 and "Page.captureScreenshot" in calls
    assert "frame" not in str(answer) and "Доход" not in str(answer)


def test_stress_changes_exactly_one_number_and_prevents_false_success():
    report, prior, posted, i = layouts.sample(796237, 2)
    assert len(posted) == layouts.LAYOUTS[2][2]
    assert posted[i][1] == prior[i][1] + 1
    stored = read_document(report)[1][0][1:]
    for row, want in zip(stored, posted, strict=True):
        assert [p.cents(v) for v in row[1:]] == want

    def seen(values):
        return [[p.cell("blank" if v is None else v) for v in row] for row in values]

    good = layouts.analyse(seen(posted), posted, prior, i)
    assert (
        good["change"] == "noticed"
        and good["read"] == len(stored) * 3
        and not good["wrong_accept"]
    )
    wrong = layouts.analyse(seen(prior), posted, prior, i)
    assert wrong["wrong_accept"] and wrong["wrong"] == 1 and wrong["change"] == "wrong"


def test_proof_deps_present_in_both_office_bundles():
    assert {
        "models/window_numbers.onnx",
        "models/window_caption.onnx",
        "shira/window_numbers.py",
        "shira/window_units.py",
    } <= set(REQUIRED)
    assert "integrations/office/proof.py" in RUNTIME
