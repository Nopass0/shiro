"""Проверка отдельного опыта без изменения маршрута клиента."""

import itertools
import random
from datetime import date, timedelta

import pytest

from bench.office_calendar_policy import agreement, calendar, profile, suggest
from integrations.office.reconcile import Export


def table(days, values):
    rows = [[d, str(v)] for d, v in zip(days, values, strict=True)]
    return Export("", [], 0, "", ["Дата", "Замер"], rows, None)


def readings(n=93):
    dates = [(date(2019, 11, 25) + timedelta(days=i)).isoformat() for i in range(n)]
    rng = random.Random(7610561)
    values = [rng.randint(-900, 1300) for _ in dates]
    return dates, values


@pytest.mark.parametrize("first", ["2024-02-29", "29.2.2024", "2024/02/29"])
def test_real_day(first):
    data = table([first, "2024-10-01"], [1, 2])
    assert calendar(profile(data)[0], 2)


@pytest.mark.parametrize(
    "first", ["2023-02-29", "31.04.2024", "2023-11/14", "14-07-22", "1.10.2024", ""]
)
def test_invalid_or_repeated_day(first):
    data = table([first, "2024-10-01"], [1, 2])
    assert not calendar(profile(data)[0], 2)


def test_shorter_period_has_to_be_present_in_full():
    dates, values = readings()
    long = table(dates, values)
    short = table(dates[-20:], values[-20:])
    expected = [[0, 1], [0, 1]]
    assert suggest(long, short) is None
    assert suggest(long, short, periods=True, adjusted=True) == expected
    assert suggest(short, long, periods=True, adjusted=True) == expected
    short.rows[10][0] = "2025-12-31"
    assert suggest(short, long, periods=True, adjusted=True) is None


def test_adjusted_agreement_penalizes_frequent_zeros():
    x = [0] * 50 + [1] * 5 + [2] * 5
    y = [2] * 5 + [1] * 5 + [0] * 50
    assert sum(a == b for a, b in zip(x, y, strict=True)) / 60 > 0.6
    assert agreement(x, y) < 0
    assert agreement(x, x) == 1
    assert agreement([0] * 10, [0] * 10) == 0


def test_expected_adjusted_agreement_over_all_permutations_is_zero():
    x = [1, 1, 0, 0, 0, 3]
    y = [1, 2, 3, 1, 0, 0]
    total = sum(agreement(x, order) for order in itertools.permutations(y))
    assert total == pytest.approx(0, abs=1e-10)


def test_equal_values_are_not_a_reason_to_choose_between_two_dates():
    dates, values = readings()
    first = table(dates, values)
    second = table(dates[::-1], values[::-1])
    for item in (first, second):
        item.headers.append("Выписано")
        for row in item.rows:
            row.append((date.fromisoformat(row[0]) + timedelta(days=500)).isoformat())
    assert suggest(first, second, periods=True, adjusted=True) is None


def test_period_with_no_time_variation_does_not_explain_a_pair():
    dates, _ = readings()
    first = table(dates, [0] * len(dates))
    assert suggest(first, first, periods=True, adjusted=True) is None


def test_histogram_upper_bound_is_exact():
    from collections import Counter

    x = [0, 1, 3, 2, 2, 3]
    y = [4, 3, 2, 1, 5, 4]
    upper = sum((Counter(x) & Counter(y)).values())
    best = max(
        sum(a == b for a, b in zip(x, order, strict=True))
        for order in itertools.permutations(y)
    )
    assert upper == best == 3


def test_ceiling_for_sparse_columns():
    same_prefix = list(range(1, 15))
    x = same_prefix + [0] * 150
    y = same_prefix + [0] * 126 + [5] * 24
    assert agreement(x, y) < 0.6
    assert agreement(x, y, ceiling=True) == 1
    assert agreement(y, x, ceiling=True) == 1
    assert agreement([0] * 50, [1] * 40 + [0] * 10, ceiling=True) == 0
    assert agreement([0] * 50 + [1], [0] * 50 + [1], ceiling=True) == 0
