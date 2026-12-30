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
