"""Совпадение каждого отдельного счётчика с обычным пересечением."""

import random
from decimal import Decimal

import pytest

from bench.office_overlap import adaptive, naive, packed
from bench.office_overlap_pipeline import (
    amount,
    compare,
    fast,
    inputs,
    selective,
)
from integrations.office.matching import read_weights, suggest
from integrations.office.reconcile import quantity
from integrations.office.totals import Invalid


@pytest.mark.parametrize(
    "n", [0, 1, 2, 3, 4, 7, 8, 15, 16, 31, 32, 63, 64, 127, 128, 255, 256, 4094]
)
def test_no_carry_when_all_columns_match(n):
    data = {str(i): i for i in range(n)}
    left = [data, data.copy()]
    right = [data] * 40
    assert packed(left, right) == [[n] * 40] * 2


@pytest.mark.parametrize(
    "a,b",
    [(0, 0), (0, 2), (2, 0), (1, 40), (40, 1), (10, 35), (30, 9), (8, 40), (40, 40)],
)
def test_different_shapes_and_multiplicities(a, b):
    rng = random.Random(550831 + 31 * a + b)

    def inputs(n):
        return [
            dict.fromkeys(rng.sample(range(800), rng.randint(0, 400))) for _ in range(n)
        ]

    left, right = inputs(a), inputs(b)
    expected = naive(left, right)
    assert packed(left, right) == expected
    assert adaptive(left, right) == expected
    if left and right:
        assert [
            list(row) for row in zip(*adaptive(right, left), strict=True)
        ] == expected


def test_text_equality_is_literal():
    left = [dict.fromkeys(["0001", "1", " 1", "Текст", "12.3", "12,3"])]
    right = [
        dict.fromkeys(["00001", "1", "текст", "12.30"]),
        dict.fromkeys(["12,3", "12.3"]),
    ]
    assert packed(left, right) == [[1, 2]]


@pytest.mark.parametrize("shape", ["random", "copies", "none", "dates"])
def test_full_vectors_and_suggestions(shape):
    model = read_weights()
    a, b = [t for t, _ in inputs(120, 9, shape, 918_200)]
    for left, right in ((a, b), (b, a)):
        key_count, value_count = compare(left, right, model)
        assert key_count and value_count
        baseline = suggest(left, right, model)
        assert baseline == [[0, 1], [0, 1]]
        assert fast(left, right, model) == selective(left, right, model) == baseline


@pytest.mark.parametrize("case", ["conflict", "empty", "mixed"])
def test_no_invented_amount(case):
    model = read_weights()
    a, b = [t for t, _ in inputs(120, 9, "dates", 55)]
    if case == "conflict":
        b.headers[1] = "Сумма, €"
    elif case == "mixed":
        for table in (a, b):
            for row in table.rows:
                v = int(row[1])
                row[1] = f"−{v},20 ₽" if v % 2 else f"({v},99 ₽)"
    else:
        for row in a.rows:
            row[0] = None
            row[1] = None
    for left, right in ((a, b), (b, a)):
        counts = compare(left, right, model)
        answer = suggest(left, right, model)
        if case == "mixed":
            assert counts[1] > 0 and answer == [[0, 1], [0, 1]]
        else:
            assert counts[1] == 0 and answer is None
        assert fast(left, right, model) == selective(left, right, model) == answer


@pytest.mark.parametrize(
    "value",
    [
        "",
        "0",
        "0001",
        "0000000000000",
        "00000000000001",
        "9999999999999",
        "10000000000000",
        "-2",
        "−2,01",
        "+40",
        " ( 12 900,49 ) ",
        "160 ₽",
        "16 шт.",
        "0001–0005",
        "31.01.2008",
        "４",
        "٣",
        "²",
        "½",
        None,
        Decimal("-1.25"),
        -4,
        15,
    ],
)
def test_amount_path_matches_original(value):
    try:
        reference = quantity(value)[0]
    except Invalid:
        reference = None
    assert amount(value) == reference
