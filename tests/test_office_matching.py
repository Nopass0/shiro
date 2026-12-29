"""Двухэтапный подбор по обеим таблицам без записи файлов или запуска Office."""

import hashlib
import json
import subprocess
import sys

import pytest

from bench.office_match_verify import SHA, inputs, request
from integrations.office.matching import (
    NFEATURES,
    WEIGHTS,
    WIDTH,
    candidates,
    profile,
    read_weights,
    suggest,
)
from integrations.office.reconcile import Export, Invalid
from shira.deskwork.office import workbook


def pair():
    a = Export(
        "",
        [],
        0,
        "",
        ["Строка", "Принято", "Наклейка"],
        [[str(i + 1), str(105 + i * 37), f"Ф-{i:03d}"] for i in range(18)],
        None,
    )
    b = Export(
        "",
        [],
        0,
        "",
        ["Знак", "Строка", "В описи"],
        [
            [f"Ф-{17 - i:03d}", str(i + 1), str(105 + (17 - i) * 37 if i != 14 else 9)]
            for i in range(18)
        ],
        None,
    )
    return a, b


def test_model_loaded_with_no_external_runtime():
    assert hashlib.sha256(WEIGHTS.read_bytes()).hexdigest() == SHA
    assert WEIGHTS.stat().st_size < 25000
    assert (NFEATURES, WIDTH) == (44, 12)
    run = subprocess.run(
        [
            sys.executable,
            "-I",
            "-B",
            "-S",
            "-c",
            "import sys;sys.path.insert(0,'.');from integrations.office.matching import read_weights;read_weights();assert not ({'torch','numpy'}&sys.modules.keys())",
        ],
        capture_output=True,
        check=True,
        timeout=15,
    )
    assert not run.stderr


def test_input_headers_alone_do_not_select_hidden_fields():
    csv, book = inputs("reordered")
    result = request(csv, workbook(book))
    assert result["comparison"] is None
    assert result["suggestion"] == [[1, 2], [1, 0]]
    assert all(
        row["suggest_key"] is None and row["suggest_value"] is None
        for row in result["files"]
    )


def test_ambiguous_does_not_propose_or_write():
    csv, book = inputs("ambiguous")
    result = request(csv, workbook(book))
    assert not result["ok"] and "однозначно" in result["error"]
    assert set(result) == {"ok", "error"}


def test_reject_corrupted_weights(tmp_path):
    failed = read_weights()
    failed["keys"]["w"][0] = 1010000
    bad = tmp_path / "invalid.json"
    bad.write_text(json.dumps(failed))
    with pytest.raises(Invalid):
        read_weights(bad)
    bad.write_bytes(b" " * 65537)
    with pytest.raises(Invalid):
        read_weights(bad)


def test_order_serial_and_swapped_files():
    left, right = pair()
    assert suggest(left, right) == [[2, 1], [0, 2]]
    assert suggest(right, left) == [[0, 2], [2, 1]]
    fields1 = dict(candidates(left, right, profile(left), profile(right)))
    fields2 = dict(candidates(right, left, profile(right), profile(left)))
    assert fields1 == {key[::-1]: value for key, value in fields2.items()}


def test_same_values_two_headers_require_manual_choice():
    left, right = pair()
    for table, col in ((left, 1), (right, 2)):
        table.headers.append("Контроль")
        for row in table.rows:
            row.append(row[col])
    assert suggest(left, right) is None


def test_conflicting_units_and_no_common_records():
    left, right = pair()
    left.headers[1] += ", ₽"
    right.headers[2] += ", €"
    assert suggest(left, right) is None
    left, right = pair()
    for row in left.rows:
        row[2] = "Не совпадает " + row[2]
    assert suggest(left, right) is None
