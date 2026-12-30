"""Цифры по изображению. Нет чтения пользовательских документов."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from bench.office_pair_apps import EXTRA, TITLES, generated
from integrations.office.pair_pixels import (
    Judgment,
    Uncertain,
    WindowTable,
    alternate,
    consensus,
    extract,
    joined,
    locate,
    recovered,
    signed,
)


def sample(line, *, red=False):
    pixels = np.full((34, 182, 3), 255, np.uint8)
    for i, ch in enumerate(line):
        color = (0, 0, 255) if red else (82, 64, 37)
        cv2.putText(
            pixels,
            ch,
            (8 + i * 16, 23),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.58,
            color,
            1,
            cv2.LINE_AA,
        )
    return pixels


def sample_run(line, kind="Calc", red=False):
    return extract(sample(line, red=red), (0, 0, 182, 34), kind)


def test_data_generated_with_unseen_names_zeros_missing_and_negative():
    assert not set(TITLES).intersection(EXTRA)
    cases = [
        generated(528159478 + i, 2 + i % 4, transfer=True, missing=i % 5 == 0)
        for i in range(18)
    ]
    targets = [v for _, rs in cases for r in rs for v in r[1:]]
    assert targets.count(None) == 8
    assert 0 in targets and -1 in targets and 1 in targets


def test_conflicts_and_missed_signs_are_rejections():
    assert consensus([("3,00", 0.9), ("3.00", 0.9)]) == 300
    assert consensus([("3.00", 0.94), ("3.00", 0.99), ("3.01", 0.74)]) is None
    assert recovered([("3.00", 0.95)] * 6 + [("3.01", 0.9)], 300, 1.0) is None
    assert recovered([("3.00", 0.95)] * 3, 300, 0.98) is None
    assert recovered([("3.00", 0.95)] * 3, 301, 1.0) is None
    assert Judgment(25, -25, 0.999).confirmed() is None
    assert Judgment(876, 876, 0.898).confirmed() is None
    assert Judgment(0, "blank", 1.0).confirmed() is None
    assert Judgment("blank", "blank", 1.0).confirmed() == "blank"
    assert Judgment(-56, -56, 0.975).confirmed() == -56


def test_blank_spot_clipped_bracket_and_wrong_document_are_not_amounts():
    assert sample_run("", "Calc").sign == 0
    assert sample_run("", "Writer") is None
    assert sample_run("0.32)", red=True) is None
    assert sample_run("(0.32", red=True) is None
    assert sample_run("0.32", red=True) is None
    assert sample_run("(0.32)", kind="Writer", red=True) is None
    assert sample_run("0..32") is None
    assert sample_run("0.32#") is None
    assert sample_run(".32") is None
    assert sample_run("0.3") is None
    for kind in ("Writer", "Calc", "Other"):
        with pytest.raises(Uncertain):
            locate(np.zeros((580, 810, 3), np.uint8), kind)


def test_sign_applied_to_exact_two_digit_fraction_only():
    result = sample_run("(0.32)", red=True)
    assert result is not None and result.sign == -1
    assert signed(result, 32) == -32
    assert signed(result, 0) is None
    assert signed(result, -32) is None
    assert signed(result, 4232) is None


@pytest.mark.parametrize("inc", [48, 70, 97, 128, 150, 180])
def test_writer_light_minus_must_never_turn_into_a_positive_amount(inc):
    image = sample(" 9.57")
    box = (0, 0, 182, 34)
    assert extract(image, box, "Writer").sign == 1
    image[16:18, 11:19] = 255 - inc
    mark = extract(image, box, "Writer")
    assert mark is None or mark.sign == -1


def test_weights_match_saved_report():
    reader = WindowTable()
    provenance = json.loads(Path("reports/office-native-pair-fit.json").read_bytes())
    assert (
        sum(x.size for x in reader.weights.values()) == provenance["parameters"] == 7306
    )
    assert (
        hashlib.sha256(Path("models/office_pair_digits.npz").read_bytes()).hexdigest()
        == provenance["sha256"]
    )
    assert not set(provenance["training"]["indices"]).intersection(
        provenance["validation"]["indices"]
    )
    supplement = json.loads(
        Path("reports/office-native-pair-font-fit.json").read_bytes()
    )
    assert supplement["best"]["validation"]["confident_errors"] == 0
    assert (
        supplement["sha256"]
        == hashlib.sha256(Path("models/office_pair_fonts.npz").read_bytes()).hexdigest()
    )
    assert sum(v.size for v in reader.fallback.values()) == supplement["parameters"]


def test_supplement_keeps_confident_values(monkeypatch):
    run = sample_run("3.00")
    assert run is not None
    monkeypatch.setattr(
        "integrations.office.pair_pixels.digits",
        lambda runs, weights: [(102, 0.967), (103, 0.976)],
    )
    out = alternate([run] * 3, [(301, 0.90), (302, 0.89), (303, 0.87)], None)
    assert out == [(301, 0.90), (302, 0.89), (103, 0.976)]
    assert Judgment(303, *out[2]).confirmed() is None


def test_wide_selected_name_does_not_hide_first_row():
    from integrations.office.pair_pixels import calc

    # Цвет выделения перекрывает почти треть первой строки сетки. Считать
    # границы по всему листу нельзя, поскольку будут пропущены обе строки.
    gray = np.full((600, 980), 255, np.uint8)
    boundaries = (36, 243, 334, 445, 556, 667, 745)
    for x in boundaries[1:]:
        gray[190:520, x] = 200
    for y in range(215, 520, 25):
        gray[y, boundaries[0] : boundaries[-1]] = 200
    gray[215, 36:245] = 81
    for y in (201, 226):
        gray[y : y + 8, 387:411] = 48
    found = calc(gray, (36, 157, 747, 190))
    assert len(found.rows) == 2
    assert found.rows[0][1][1] < 201 < found.rows[0][1][-1]


def test_connected_digit_and_separator_must_have_disjoint_ink():
    from integrations.office.pair_pixels import segments

    ink = np.zeros((25, 40), np.uint8)
    ink[5:13, 22:26] = 255
    ink[15:18, 26:28] = 255
    assert segments(ink, 95) == [(22, 5, 26, 13), (26, 15, 28, 18)]
    ink[13:15, 25] = 255
    assert segments(ink, 95) == [(22, 5, 28, 18)]


def test_red_missing_bracket_cannot_be_compensated_with_extra_ocr():
    assert sample_run("0.32)", red=True) is None
    assert recovered([("0.32", 0.97)] * 11 + [("0.33", 0.94)], 32, 0.999) is None


def test_touching_horizontal_strokes_split_at_the_seam_without_eating_the_minus():
    from integrations.office.pair_pixels import segments

    ink = np.zeros((16, 42), np.uint8)
    # Две широкие цифры касаются перекладинами в одной строке.
    for start in (10, 17):
        ink[3:12, start + 1 : start + 6] = 230
        ink[9, start : start + 7] = 205
    assert joined(ink, segments(ink, 108), 108) == [(10, 3, 17, 12), (17, 3, 24, 12)]
    # Вплотную слева от цифры сохранился самостоятельный минус.
    ink[:, 17:] = 0
    ink[8, 4:10] = 255
    assert joined(ink, segments(ink, 108), 108) == [(4, 8, 10, 9), (10, 3, 17, 12)]
    # Перечёркнутую сумму или плотную кляксу делить нельзя.
    ink[6:10, 4:17] = 255
    with pytest.raises(Uncertain):
        joined(ink, segments(ink, 108), 108)
