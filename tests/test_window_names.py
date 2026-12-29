"""Private list search and its rejection gates without OS input."""

from __future__ import annotations

import json
from hashlib import sha256
from types import SimpleNamespace

import numpy as np
import pytest

from bench.window_names import ROOT, SCENARIOS, WEIGHT, failures, paired, tasks
from bench.window_names_read import SYMBOLS, Names, decode, script_consensus
from bench.window_names_search import Index, Search, Stats, mode, parse, read_names
from shira.camera import Cancelled
from shira.window_list import Unclear


def test_small_reader_ctc_export_and_script_restriction():
    log = json.loads((ROOT / "reports/window-names-training.json").read_bytes())
    assert log["parameters"] == 96975 and log["symbols"] == SYMBOLS
    assert log["sha256"] == sha256(WEIGHT.read_bytes()).hexdigest()
    assert log["max_export_error"] < 0.001
    assert (
        log["best_step"]
        == max(log["validation"][1:], key=lambda x: x["exact"] - 2 * x["min070_wrong"])[
            "step"
        ]
    )
    logits = np.full((1, 6, len(SYMBOLS) + 1), -10, np.float32)
    for step, c in enumerate("ee eё#"):
        logits[0, step, 0 if c == " " else 1 + SYMBOLS.index(c)] = 9
    logits[0, :2, SYMBOLS.index("е") + 1] = 8
    logits[0, 3, SYMBOLS.index("е") + 1] = 8
    [(s, p)] = decode(logits)
    assert s == "eeё#" and 0.72 < p < 0.74
    assert script_consensus(logits, 1)[0][0] == "ееё#"
    assert decode(logits)[0][0] == s
    net = Names(WEIGHT)
    empty = np.full((22, 150), 255, np.uint8)
    reads = net.read(empty, [(1, 1, 149, 21)])
    assert len(reads) == 1 and len(reads[0]) == 3
    assert all(not text for text, _ in reads[0])
    with pytest.raises(ValueError):
        net.read(empty, [])


def test_keep_supplied_spelling_numbers_and_folder():
    assert parse("РуБлЁВ 0014 | 008") == ("рублёв", "0014", "008")
    for s in (
        "Invoice 12",
        "Order 018|1234",
        "Item １２３４",
        "Раcket 12345",
        "ёжик 1234 | 123 | 77",
        None,
    ):
        with pytest.raises(Unclear):
            parse(s)
    assert not mode([("ab", 0.98), ("ad", 0.98), ("", 0)])
    assert mode([("ab", 0.98), ("ab", 0.97), ("ad", 0.98)]) == "ab"


def test_reader_may_resolve_yo_but_never_change_digits_or_arbitrary_spelling():
    raw = [("актер", 0.99)]
    extra = [[("актёр", 0.96)] * 3]

    def label():
        old = SimpleNamespace(_read=lambda *a, **k: raw)
        new = SimpleNamespace(read=lambda *a, **k: extra)
        return next(
            read_names(
                np.zeros((22, 140), np.uint8),
                [(0, 0, 140, 22)],
                old,
                new,
                1,
                lambda: False,
            )
        )

    assert label() == "актёр"
    extra[0] = [("актер", 0.96)] * 3
    assert label() == "актер"
    extra[0] = [("актёрр", 0.99)] * 3
    assert label() == ""
    raw[0] = ("актер2", 0.97)
    assert label() == ""


def test_digit_votes_need_distinct_rows_with_no_contradictory_mark():
    layout = SimpleNamespace(length=5, box=lambda row, col: (0, 0, 80, 20))
    labels = ["11112"]
    reader = SimpleNamespace(read_all=lambda *a: [(labels[0], 0.98)])
    numbers = SimpleNamespace(read=lambda *a: [[(labels[0], 0.96)]])
    cache = Index(reader, numbers, layout, Stats(), lambda: False)
    glyphs = tuple("aaaab")
    cache.add(None, [(0, glyphs)])
    assert cache.lookup(glyphs) == "?????"
    cache.add(None, [(1, glyphs)])
    assert cache.lookup(glyphs) == "11112"
    labels[0] = "21112"
    with pytest.raises(Unclear, match="conflicting digits"):
        cache.add(None, [(2, tuple("aaaac"))])


def test_controls_cover_both_spelling_orders_and_no_false_target_is_permitted():
    cases = list(tasks("test"))
    assert len(cases) == 24 * len(SCENARIOS) + 2
    assert [n for _, n, _ in cases[-2:]] == [1024, 1024]
    for i in range(24):
        assert sorted(k for j, _, k in cases if i == j) == list(range(len(SCENARIOS)))
    report = {
        "positive": {"n": 48, "correct": 24, "acks": {"clicked": 24}},
        "negative": {"proposals": 0},
        "long": {"n": 2, "correct": 1, "acks": {"clicked": 1}},
        "repaint": {"proposals": 1, "acks": {"stale": 1}},
    }
    assert not failures(report)
    report["negative"]["proposals"] = 1
    assert failures(report)


def test_input_rejection_and_early_cancellation_before_wheel():
    reader = Search(token_model=WEIGHT)
    blank = np.full((360, 650, 3), 255, np.uint8)

    def move(_):
        pytest.fail("no list evidence")

    for query in ("", "bad", "Строка 11111"):
        assert reader.locate(blank, query, move) is None
    with pytest.raises(Cancelled):
        reader.locate(blank, "Store 55324", move, lambda: True)


def test_number_cannot_be_confirmed_by_a_majority_against_a_conflict():
    from bench.window_names_search import confirm_number

    box = (1, 1, 140, 20)
    image = np.full((21, 141), 255, np.uint8)
    first = SimpleNamespace(_read=lambda *_, height: [("51846", 0.93)])
    readings = {
        19: ("51846", 0.59),
        22: ("51846", 0.96),
        25: ("51846", 0.66),
        18: ("51846", 0.91),
        26: ("51846", 0.95),
    }
    second = SimpleNamespace(
        read=lambda _image, _boxes, _cancel, scales: [[readings[h] for h in scales]]
    )

    def check():
        confirm_number(image, box, "51846", first, second, lambda: False)

    check()
    readings[18] = ("51846", 0.44)
    readings[26] = ("51846", 0.49)
    with pytest.raises(Unclear, match="review"):
        check()
    readings[19] = ("51846", 0.94)
    readings[22] = ("51846", 0.99)
    readings[25] = ("51845", 0.54)
    with pytest.raises(Unclear, match="conflict"):
        check()


def test_pairs_count_an_unverified_click_and_a_lost_match_separately():
    pair = {
        "task": 2,
        "case": "folder",
        "rows": 173,
        "rows_expected": 173,
        "highlight": True,
    }
    a = {**pair, "method": "caption", "ack": "clicked"}
    b = {**pair, "method": "dual", "ack": "skip", "highlight": False}
    assert paired([b, a]) == {"folder": {"verified -> skip": 1}}
    with pytest.raises(ValueError):
        paired([a, {**b, "task": 3}])
