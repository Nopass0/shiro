"""Подтвердить происхождение, размер и измерения новой сети склонений."""

import hashlib
import json
import math
import struct
from pathlib import Path


def record(suffix=""):
    return json.loads(Path(f"reports/office-inflect{suffix}.json").read_bytes())


def test_training_inputs_and_control_separation():
    source = record("-source")
    assert source["revision"] == 417150 and source["dict"] == "2.4.417150.4580142"
    assert source["entries"] == 38400
    first, trained = record("-first"), record()
    assert first["source_sha256"] == trained["source_sha256"] == source["sha256"]
    assert (
        first["stems"]
        == trained["stems"]
        == {"train": 30720, "dev": 3840, "test": 3840}
    )
    assert not first["targeted_train"] and trained["targeted_train"]
    assert (
        first["splits"]["train"]["q8"]["examples"]
        < trained["splits"]["train"]["q8"]["examples"]
    )
    a, b = (r["splits"]["test"]["q8"] for r in [first, trained])
    assert a["examples"] == b["examples"] == 23018
    assert b["right"] > a["right"] and b["false_real"] == 0
    assert b["false"] < 12
    assert trained["history"][0]["loss"] > trained["history"][-1]["loss"] > 0


def test_q8_inflection_table_and_rust_parity():
    data = Path("models/office-inflect.bin").read_bytes()
    report, parity = record(), record("-parity")
    digest = hashlib.sha256(data).hexdigest()
    assert len(data) == report["bytes"] == 196724
    assert report["sha256"] == parity["model_sha256"] == digest
    assert digest in Path("models/licenses/Office-Inflect-CC-BY-SA-3.0.txt").read_text(
        "utf8"
    )
    magic, width, hidden, ids, scale = struct.unpack_from("<4sIHHf", data)
    assert (magic, width, hidden, ids) == (b"SOI1", 16384, 12, 12)
    assert 0.0 < scale <= 1.0
    assert all(
        math.isfinite(v) and abs(v) <= 100 for v in struct.unpack_from("<25f", data, 16)
    )
    assert 128 not in data[116:]
    assert parity["changed"] == 0 and parity["symmetric"]
    assert (
        parity["examples"] == 7668
        and parity["max_absolute"] < parity["tolerance"] == 2e-5
    )


def test_external_commands_precede_new_model():
    control = Path("data/office-intent-a.tsv").read_bytes()
    baseline = json.loads(Path("reports/office-intent-a-first.json").read_bytes())
    assert hashlib.sha256(control).hexdigest() == baseline["dataset_sha256_lf"]
    assert baseline["cases"] == 10 and baseline["positive"] == 7
    assert baseline["matched"] == 0 and baseline["wrong_choice"] == 0


def test_first_transfer_before_reading_holdout_b():
    a, b, c = (
        json.loads(Path("reports/office-intent-" + suffix + ".json").read_bytes())
        for suffix in ("a-repeat", "b-first", "c-first")
    )
    for name, sample in [("a", a), ("b", b), ("c", c)]:
        source = Path("data/office-intent-" + name + ".tsv").read_bytes()
        truth = [r.split("\t")[2] for r in source.decode().splitlines()]
        for row in sample.values():
            assert row["cases"] == len(truth) == 10
            assert row["dataset_sha256_lf"] == hashlib.sha256(source).hexdigest()
            assert row["wrong_choice"] == 0 and row["refused_correctly"] == 3
            assert [r["target"] for r in row["details"]] == truth
            assert row["matched"] == sum(
                d["target"] == d["answer"] != "-" for d in row["details"]
            )
    assert [r["matched"] for r in a.values()] == [2, 4, 7]
    assert [r["matched"] for r in b.values()] == [3, 3, 3]
    assert [r["matched"] for r in c.values()] == [1, 1, 1]


def test_development_control_at_all_orders():
    from bench.office_intent_cases import rows_for_review

    rows = rows_for_review()
    report = json.loads(Path("reports/office-intent-cases.json").read_bytes())
    assert len(rows) == len({tuple(r) for r in rows}) == 520
    assert [r[2] for r in rows].count("-") == 400
    for values in report.values():
        assert not values["wrong_choice"] and values["refused_correctly"] == 400
    assert [r["matched"] for r in report.values()] == [100, 108, 120]


def test_strict_frequent_endings_require_training_support_and_fresh_parity():
    raw = Path("models/office-endings.bin").read_bytes()
    result = json.loads(Path("reports/office-endings.json").read_bytes())
    assert result["bytes"] == len(raw) == 39712 == 16 * result["records"]
    assert max(raw) == 32 and min(raw) == 0
    assert result["source_sha256"] == record()["source_sha256"]
    assert result["model_sha256"] == record()["sha256"]
    digest = hashlib.sha256(raw).hexdigest()
    assert result["sha256"] == digest
    assert digest in Path("models/licenses/Office-Inflect-CC-BY-SA-3.0.txt").read_text(
        "utf8"
    )
    assert result["train_stems"] == 30720 and result["support"] == 30
    assert result["weak"] == 6.5
    for k, improved in [("dev", 373), ("test", 348)]:
        rows = result[k]
        base = rows["baseline"]
        y = rows["accepted"]
        assert (
            rows["examples"]
            == rows["rust_checked"]
            == record()["splits"][k]["q8"]["examples"]
        )
        assert y["right"] == base["right"] + improved
        assert y["false_real"] == base["false_real"] == 0
        assert y["false_mismatch"] == base["false_mismatch"]
    experiment = record("-agreement")["splits"]["test"]["q8"]
    assert experiment["right"] > result["test"]["accepted"]["right"]
    assert experiment["false_real"] > result["test"]["accepted"]["false_real"]
