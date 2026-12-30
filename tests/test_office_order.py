"""Проверка источников, воспроизводимости и независимых контролей без Torch."""

import hashlib
import json
import math
import struct
from pathlib import Path

from bench.office_order_cases import MODES, review
from bench.office_word_order import SEED, UD_HASHES, synthetic


def report(key):
    return json.loads(Path(f"reports/office-{key}.json").read_bytes())


def test_declension_compact_reader_and_header():
    checked = report("declension")
    parity = report("declension-parity")
    m = Path("models/office-declension.bin").read_bytes()
    digest = hashlib.sha256(m).hexdigest()
    assert checked["sha256"] == parity["sha256"] == digest
    assert digest in Path("models/licenses/Office-Inflect-CC-BY-SA-3.0.txt").read_text(
        "utf8"
    )
    assert len(m) == checked["bytes"] == 942633 < checked["without_prefix_coding"]
    assert struct.unpack_from("<4sHHIII", m) == (b"SOD1", 726, 16, 107222, 130901, 9299)
    assert parity["source_sha256"] == checked["source_sha256"]
    assert parity["pairs"] == 2 * checked["associations"] == 261802
    assert parity["different"] == 0 and parity["sets"]["same"]["related"] == 130901
    assert all(x > 0 for x in [checked["max_classes"], checked["entries"]])


def test_training_order_not_shared_and_weight_metadata():
    train = report("order")
    assert train["seed"] == SEED and train["UD_source"] == UD_HASHES
    source = Path("bench/office_word_order.py").read_bytes().replace(b"\r\n", b"\n")
    assert hashlib.sha256(source).hexdigest() == train["synthetic_source"]
    own = synthetic("train")
    assert (
        train["joint"]["train_rows"] - 17566
        == train["control"]["train_rows"]
        == len(own)
    )
    assert (
        train["joint"]["steps_per_epoch"] == train["control"]["steps_per_epoch"] == 84
    )
    seen = set()
    for split in UD_HASHES:
        cases = synthetic(split)
        tokens = {s for a, b, _k in cases for s in [a, b]}
        assert not seen & tokens
        seen.update(tokens)
    for key, path in [
        ("joint", "models/office-order.bin"),
        ("control", "tests/deskwork/fixtures/office-order-control.bin"),
    ]:
        meta = train[key]
        b = Path(path).read_bytes()
        digest = hashlib.sha256(b).hexdigest()
        assert len(b) == meta["bytes"] == 18532
        assert digest == meta["sha256"] == report("order-parity")[key]["sha256"]
        assert meta["epochs"] == 32 and meta["epoch"] in range(1, 33)
        assert (
            meta["gate"] == 0.97
            and meta["history"][-1]["loss"] < meta["history"][0]["loss"]
        )
        if key == "joint":
            assert digest in Path(
                "models/licenses/Office-Order-CC-BY-SA-4.0.txt"
            ).read_text("utf8")
        header = struct.unpack_from("<4sHBBBBHf", b)
        assert header[:-1] == (b"SOY1", 2048, 8, 4, 24, 5, 0) and 0 < header[-1] < 1
        assert all(
            math.isfinite(x) and abs(x) < 100
            for x in struct.unpack_from("<533f", b, 16)
        )
        assert 128 not in b[16 + 533 * 4 :]


def test_rule_controls_and_parity():
    checked = report("order-parity")
    n = 0
    for split, case in checked["joint"]["splits"].items():
        n += case["rust_checked"]
        assert (
            case["rust_checked"]
            == case["initial"]["positive"] + case["initial"]["skip"]
        )
        for mode in ["strict", "suffix"]:
            assert checked["control"]["splits"][split][mode] == case[mode]
        for mode in ["initial", "strict", "suffix", "confirmed"]:
            profile = case[mode]
            assert profile["correct"] + profile["abstained"] <= profile["positive"]
            assert (
                profile["positive"] - profile["correct"] - profile["abstained"]
                <= profile["wrong"]
            )
        if split.endswith("_test"):
            yes = case["confirmed"]
            assert (
                yes["correct"]
                > checked["control"]["splits"][split]["confirmed"]["correct"]
            )
            assert yes["wrong"] <= case["strict"]["wrong"]
    assert n == 19738
    u = checked["joint"]["splits"]["UD_test"]
    assert u["confirmed"]["wrong"] == 12 < u["suffix"]["wrong"] == 20


def test_control_commands_and_validation_subsets():
    rows = review()
    assert len(rows) == len(set(rows)) == 1408
    results = report("order-cases")
    assert tuple(results) == tuple(MODES)
    assert [group["matched"] for group in results.values()] == [
        0,
        0,
        0,
        192,
        256,
        248,
        256,
    ]
    for case in results.values():
        assert case["positive"] == 256 and case["refused_correctly"] == 1152
        assert case["wrong_choice"] == 0
    for letter, modes in report("order-repeats").items():
        src = (
            Path(f"data/office-intent-{letter}.tsv")
            .read_bytes()
            .replace(b"\r\n", b"\n")
        )
        assert modes["full"]["dataset_sha256_lf"] == hashlib.sha256(src).hexdigest()
        assert modes["full"]["matched"] == 7 and modes["full"]["refused_correctly"] == 3
    regression = report("order-regression")["full"]
    assert regression["matched"] == 120 and regression["refused_correctly"] == 400


def test_first_new_requests_preserve_all_answers_and_release_hashes():
    sample = report("intent-d-first")
    digest = "4265a420eda8a24d2c0e87410b61b4ab80ab27b5f0d81ba73116729d2a7c9d1a"
    raw = Path("data/office-intent-d.tsv").read_bytes()
    assert hashlib.sha256(raw).hexdigest() == sample["expected_sha256"] == digest
    assert sample["commit"] == "6ae36130a30aae8188c8ae95f61dad2a014492bc"
    target = [row.split("\t")[2] for row in raw.decode().splitlines()]
    assert len(target) == 20 and target.count("-") == 5
    actual = sample["details"]
    assert [d["id"] for d in actual] == list(range(1, 21))
    assert [d["target"] for d in actual] == target
    assert [d["id"] for d in actual if d["answer"] != "-"] == [5, 13, 15]
    assert all(d["answer"] in (d["target"], "-") for d in actual)
    assert sample["wrong_choice"] == 0 and sample["abstained_on_positive"] == 12


def test_short_roots_and_direction_checks():
    from bench.office_direction_cases import cases
    from bench.office_short_roots import SHA

    current = report("short-roots")
    m = Path("models/office-short-roots.bin").read_bytes()
    assert len(m) == current["bytes"] == 2042
    assert current["sha256"] == hashlib.sha256(m).hexdigest()
    assert current["sha256"] in Path(
        "models/licenses/Office-Inflect-CC-BY-SA-3.0.txt"
    ).read_text("utf8")
    assert current["source_sha256"] == SHA
    assert current["records"] == 104 and current["roots"] == 101
    comparisons = report("directions")
    unique = list(dict.fromkeys(cases()))
    before, after = (comparisons["direction"][mode] for mode in ("ordered", "full"))
    assert before["cases"] == after["cases"] == len(unique) == 1440
    assert sum(x[2] == "-" for x in unique) == 960
    assert (before["matched"], before["wrong_choice"]) == (160, 80)
    for name, pos, neg in [
        ("direction", 480, 960),
        ("regression", 120, 400),
        ("order", 256, 1152),
    ]:
        block = comparisons[name]["full"]
        assert block["positive"] == block["matched"] == pos
        assert block["needed_refusal"] == block["refused_correctly"] == neg
        assert block["wrong_choice"] == 0
    for letter in "abcd":
        metrics = comparisons["direction"][letter]
        assert (
            metrics["dataset_sha256_lf"]
            == hashlib.sha256(
                Path(f"data/office-intent-{letter}.tsv").read_bytes()
            ).hexdigest()
        )
        assert all(x["answer"] == x["target"] for x in metrics["details"])


def test_first_after_reordering_keeps_e_answers():
    metrics = report("intent-e-first")
    sha = "465ceecf6a9ae8ab9746df367217aa862c66f1b5df98678dbd91175dd45c10bd"
    raw = Path("data/office-intent-e.tsv").read_bytes()
    assert metrics["expected_sha256"] == hashlib.sha256(raw).hexdigest() == sha
    assert metrics["commit"] == "642c27399914a642d86a5e276e3a6d2d193ace76"
    assert (
        metrics["binary"]
        == "bdfceccaed3eeccbf2a29e980ca393279fe53b8273a75420dd8b99a92633a2d0"
    )
    target = [row.split("\t")[2] for row in raw.decode().splitlines()]
    recorded = metrics["details"]
    assert [row["target"] for row in recorded] == target
    assert [row["id"] for row in recorded] == list(range(1, 31))
    assert all(row["answer"] in ("-", row["target"]) for row in recorded)
    assert [row["id"] for row in recorded if row["answer"] != row["target"]] == [
        4,
        5,
        16,
        17,
    ]
    assert (metrics["matched"], metrics["refused_correctly"]) == (18, 8)
    assert metrics["wrong_choice"] == 0
