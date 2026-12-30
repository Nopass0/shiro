"""Small public fixtures for one-word entries. No audio or GPU required."""

import hashlib
import itertools
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from bench.one_rank import DICT, PIN
from bench.one_test import WEIGHT
from bench.slot_one import field_words, items
from shira import one_value as n
from shira.duplex import Decoder
from shira.race_ear import ctc
from shira.race_ear import edits as textbook

WEIGHTS = Path("models/one_value.npz")
TABLE = Path("models/slot_words.tsv")


def test_frozen_inputs_and_weights():
    found = set()
    for part, pin in PIN.items():
        questions = items(part)
        assert hashlib.sha256(repr(questions).encode()).hexdigest() == pin
        current = {n.fold(word.lower()) for row in field_words(part) for word in row}
        assert not found.intersection(current)
        found.update(current)
    assert hashlib.sha256(WEIGHTS.read_bytes()).hexdigest() == WEIGHT
    assert hashlib.sha256(TABLE.read_bytes()).hexdigest() == DICT


def test_counters_are_exclusive():
    info = json.loads(Path("reports/one_value.json").read_text(encoding="utf8"))
    assert info["weight"] == WEIGHT and info["dictionary"] == DICT
    for split, row in info["sets"].items():
        st = row["by_mode"]["all"]["learned"]
        assert (
            len(row["predictions"]) == len(items(split)) == st["valid"] + st["control"]
        )
        assert st["correct"] + st["error"] + st["miss"] == st["valid"]
        assert st["correct"] == sum(d[-1] for d in row["predictions"])
        assert st["correct"] + st["error"] + st["false"] == sum(
            d[-2] for d in row["predictions"]
        )


def test_myers_matches_column_dp():
    words = [
        "".join(row) for i in range(6) for row in itertools.product("ая", repeat=i)
    ]
    for left in words + ["а" * 34 + "ь", "а" * 34, "виктория", "петропавловск"]:
        for right in words + ["виктор", "а" * 30 + "и", "а" * 36]:
            assert n.edits(left, right) == textbook(left, right)


def test_trie_matches_log_sum_with_repeated_characters():
    rng = np.random.default_rng(617)
    words = (
        "а",
        "ан",
        "анн",
        "анна",
        "ан нат",
        "наташа",
        "город тула",
        "туу",
        "т",
        "н",
    )
    for length in (2, 13, 53, 101):
        z = rng.standard_normal((length, 35)).astype("f")
        z -= np.log(np.exp(z).sum(axis=1, keepdims=True))
        shift = z.max(1).sum(dtype=np.float64)
        actual = n.score_ctc(z, words)
        np.testing.assert_allclose(actual, n.stable_ctc(z, words), atol=1e-9)
        np.testing.assert_allclose(actual + shift, ctc(z, words), rtol=1e-5, atol=2e-4)


def blocks(text):
    codes = [k for c in text for k in (n.IDS[c], n.BLANK)]
    codes.extend([n.BLANK] * (-len(codes) % 10))
    x = np.full((len(codes), 35), -50.0, dtype=np.float32)
    x[np.arange(len(codes)), codes] = 0.0
    return list(x.reshape(-1, 10, 35))


@pytest.fixture(scope="module")
def head():
    return n.OneValue(WEIGHTS, TABLE)


def test_isolated_empty_field(head):
    raw = "имя антон"
    features = blocks(raw)
    opt = n.candidates(raw, "имя", np.concatenate(features), head.book["имя"])
    assert opt and "антон" in opt.words and opt.evidence.shape[1] == 38
    assert len(opt.words) <= 70
    assert head.suggest(raw, ["имя", "город"], features) is None
    assert head.suggest(raw, ["столица"], features) is None
    assert head.suggest(raw, ["имя"], features * 18) is None
    assert head.suggest(raw, ["имя"], [np.ones((10, 35))]) is None
    assert head.suggest(raw, ["имя"], blocks("город тверь")) is None
    for bad in (
        "не надо",
        "стоп",
        "введи пароль",
        "открой браузер",
        "или город",
        "ошибка",
        "нет алёна",
        "имя 3",
    ):
        scores = blocks(bad) if "3" not in bad else features
        assert not head.suggest(bad, ["имя"], scores)


def test_malformed_table(tmp_path):
    for content in ("", "0\t1\tабв\n", "0\t7\tмосква", "0\t0\tединый номер", "4\t0\tа"):
        path = tmp_path / "table.tsv"
        path.write_text(content, encoding="utf8")
        with pytest.raises(ValueError):
            n.read_lexicon(path)


def test_decoder_owns_only_one_private_turn():
    class Listener:
        def reset(self):
            self.frames = 0
            self.quiet = 24
            self.turn_scores = None
            self.buffer = ""

        def recognize(self, x):
            self.frames += 1
            self.buffer = "город владимир"
            return self.buffer

    results = []
    ok = {"single": True, "values": ["Владимир"], "repaired": False}
    head = SimpleNamespace(
        suggest=lambda raw, labels, score: ok if labels == ("город",) else None
    )
    for active in (head, None):
        dec = Decoder(Listener(), results.append, one_value=active)
        dec.consume(("start", 15, ("single", 123, ("город",))))
        dec.consume(("part", 15, None))
        dec.consume(("finish", 15, (0, False)))
        assert not dec.form and dec.net.turn_scores is None
    expected = {"event": "dictated", "nonce": 123, "id": 15}
    assert results == [{**expected, **ok}, expected]
