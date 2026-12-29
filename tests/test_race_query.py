import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from shira.race_ear import ALPHABET, BLANK, PHRASES, RaceEar, evidence
from shira.race_gate import verify
from shira.race_query import QUESTION, RIVALS, QueryHead, signature

PATH = Path("models/race_query.npz")


def peaks(text):
    lp = np.full((2 * len(text) + 7, 35), -25, np.float32)
    lp[:, BLANK] = -0.05
    for i, c in enumerate(text):
        k = 3 + 2 * i
        lp[k, BLANK] = -24
        lp[k, ALPHABET.index(c)] = -0.05
    return lp


def test_query_gate_is_read_only():
    assert not set(QUESTION).intersection(RIVALS)

    class Spy:
        def accept(self, target, *args):
            assert target in QUESTION
            return 99.0

    active = RaceEar("models/race_ear.npz", queries=Spy())
    base = RaceEar("models/race_ear.npz")
    for group in PHRASES[4:]:
        for target in group:
            lp = peaks(target)
            assert verify(active, target, lp) == verify(base, target, lp)
            raw = target[:-1]
            assert active.suggest(raw, lp) == base.suggest(raw, lp)
            assert verify(active, "не " + target, lp) is None
    assert active.suggest("сколько пэшков", peaks("сколько прыжков"))["class"] == 2


def test_query_limits_and_malformed_arrays(tmp_path):
    net = QueryHead(PATH)
    with np.load(PATH, allow_pickle=False) as d:
        clean = dict(d)
    for k, v in (
        ("gap_limit", np.array([24.1], np.float32)),
        ("threshold", np.array([np.nan], np.float32)),
        ("read", np.zeros(13, np.float32)),
        ("scale", np.zeros_like(clean["scale"])),
    ):
        np.savez(tmp_path / "bad.npz", **{**clean, k: v})
        with pytest.raises(ValueError):
            QueryHead(tmp_path / "bad.npz")
    for text, raw in (
        ("какие города", "какие города"),
        ("сколько пушков", "сколько пушков"),
        ("как успехи у антона", "как успехи у антона"),
    ):
        lp = peaks(text)
        index, word, z = evidence(raw, lp)
        if index < 4:
            assert net.accept(word, z, lp) is None
    assert signature("смени цвет", np.ones(16), peaks("смени цвет")) is None


def test_query_report_matches_weight_and_classes():
    log = json.loads(Path("reports/race_query.json").read_text(encoding="utf8"))
    assert log["sha256"] == hashlib.sha256(PATH.read_bytes()).hexdigest()
    for group in log["sets"]:
        for name, part in group["counts"].items():
            prev = group["previous"][name]
            assert part["wrong_move_after"] == prev["wrong_move_after"]
            if name == "order":
                assert prev == part
