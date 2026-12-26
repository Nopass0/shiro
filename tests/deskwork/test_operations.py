from __future__ import annotations

from dataclasses import replace
from datetime import date

import pytest

from shira.deskwork import operations as op
from shira.deskwork.records import (
    CLOSED,
    DRAFT,
    FINAL,
    PENDING,
    RETURN,
    SALE,
    SIGNED,
    VOID,
    Change,
    Offer,
    Trade,
)

TRADE = Trade(
    "T-1",
    1,
    date(2024, 2, 28),
    date(2024, 3, 1),
    "Тест",
    "Север",
    "TEST",
    13,
    8,
    10,
    SALE,
    CLOSED,
    120000,
    "",
)
TERMS = op.Terms("", {}, date(2024, 2, 28), date(2024, 3, 1), 4, 100)
OFFER = Offer(
    "TEST", "Комплект", "А", "1,25 $", "USD", 13, 1, 55, True, "a.html#p1", 125, "USD"
)


@pytest.mark.parametrize(
    "rule,required",
    [("day", 39), ("night", 26), ("unit", 13), ("stock", 5), ("pack", 2), ("block", 4)],
)
def test_unit_choice_changes_the_actual_bill(rule, required):
    assert op.quantities([TRADE], TERMS, rule) == [(TRADE, required)]
    if rule in ("stock", "pack"):
        assert op.quantities([replace(TRADE, balance=20)], TERMS, rule)[0][1] == 0


def test_real_currency_rounding_line_discount_and_return_sign():
    # $1.25 at 80.02 is 100.025 RUB, exactly half a kopeck.
    rates = op.convert([OFFER], {"USD": 8002})
    assert rates["TEST"][0][1] == 10003
    sales, refund = op.amounts(
        op.pair([(TRADE, 13), (replace(TRADE, event=RETURN), 13)], rates, "cheap"),
        "once",
    )
    assert (sales.total, sales.fee, sales.delta) == (117090, 55, 2910)
    assert (refund.total, refund.fee, refund.delta) == (-117035, 0, -2965)
    zero = op.amounts([(TRADE, 0, OFFER, 10003)], "once")[0]
    assert zero.total == zero.fee == 0
    half = op.amounts([(replace(TRADE, discount=50), 1, OFFER, 101)], "none")[0]
    assert half.total == 51


def test_only_valid_offers_and_stock_and_tie_breaks_are_used():
    cheap = replace(OFFER, vendor="Б", days=4, minor=124)
    large = replace(OFFER, vendor="В", days=6, stock=200, minor=140)
    wrong = [
        replace(OFFER, minor=None),
        replace(OFFER, stock=12, minor=1),
        replace(OFFER, enabled=False, minor=1),
        replace(OFFER, sku="OTHER", minor=1),
    ]
    entries = op.convert([*wrong, OFFER, large, cheap], {"USD": 8002})
    assert op.pair([(TRADE, 13)], entries, "cheap")[0][2] == cheap
    assert op.pair([(TRADE, 13)], entries, "reserve")[0][2] == large
    assert op.pair([(TRADE, 13)], entries, "fast")[0][2] == OFFER
    insufficient = op.pair([(TRADE, 201)], entries, "fast")
    result = op.amounts(insufficient, "once")
    assert result[0].total is None and result[0].delta is None
    assert op.summarize(result, "vendor") == [("Без цены", 1, 1, 0, 0, 0)]
    assert op.flag(result, 99999, "short") == {"T-1"}
    tied = op.convert([replace(OFFER, vendor="Я"), OFFER], {"USD": 8002})
    assert op.pair([(TRADE, 10)], tied, "cheap")[0][2] == OFFER


def test_deduplication_amendments_and_signed_thresholds():
    latest = replace(TRADE, revision=2, quantity=7)
    mixed = [latest, TRADE, TRADE, latest]
    assert op.collapse(mixed, "first") == [TRADE]
    assert op.collapse(mixed[::-1], "last") == [latest]
    changes = [
        Change("T-1", 1, "Количество", 30, FINAL),
        Change("T-1", 2, "Скидка", 20, FINAL),
        Change("T-1", 2, "Количество", 17, SIGNED),
        Change("T-1", 2, "Статус", VOID, DRAFT),
    ]
    original, count = op.correct([latest], changes, "approved")
    assert count == 2 and original == [replace(latest, discount=20, quantity=17)]
    final, count = op.correct([latest], changes, "final")
    assert count == 1 and final == [replace(latest, discount=20)]
    entries = op.amounts([(TRADE, 13, OFFER, 10003)], "once")
    for delta in (-100, 0, 100):
        assert not op.flag([replace(entries[0], delta=delta)], 100, "any")
    assert op.flag([replace(entries[0], delta=-101)], 100, "short") == {"T-1"}
    assert not op.flag([replace(entries[0], delta=-101)], 100, "excess")
    assert op.flag([replace(entries[0], delta=101)], 100, "excess") == {"T-1"}


def test_filtering_happens_after_correction_and_dates_are_inclusive():
    pending = replace(TRADE, number="T-2", start=TERMS.end, status=PENDING)
    invalid = replace(TRADE, number="T-3", status=VOID)
    excluded = replace(TRADE, number="T-4", start=date(2024, 2, 27))
    entries = [TRADE, pending, invalid, excluded]
    assert op.filter_period(entries, TERMS, "both") == [TRADE, pending]
    corrected, _ = op.correct(
        entries, [Change("T-2", 1, "Статус", CLOSED, FINAL)], "final"
    )
    assert len(op.filter_period(corrected, TERMS, "closed")) == 2
