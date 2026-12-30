"""Проверка автономного пакета классификатора роли поля и независимости названий."""

import hashlib
import json
import math
import struct
from pathlib import Path


def test_office_fields_payload_and_training_trace():
    report = json.loads(Path("reports/office-fields.json").read_bytes())
    raw = Path("models/office-fields.bin").read_bytes()
    check = json.loads(Path("reports/office-fields-parity.json").read_bytes())
    expected = hashlib.sha256(raw).hexdigest()
    assert report["model_sha256"] == check["sha256"] == expected
    magic, width, classes, keys, pad, scale = struct.unpack_from("<4sHHHHf", raw)
    assert (magic, width, classes, keys, pad) == (b"SOF1", 8192, 65, 35, 0)
    assert 0 < scale <= 1 and math.isfinite(scale)
    assert 16 + width * classes == len(raw) == report["bytes"] < 550_000
    assert 128 not in raw[16:]
    assert check["changed"] == 0
    assert check["max_abs_score"] < check["tolerance"] <= 1e-5
    labels = Path("data/office_fields.tsv").read_bytes()
    assert report["data_sha256"] == hashlib.sha256(labels).hexdigest()
    groups = [s.split("\t") for s in labels.decode("utf-8").splitlines()]
    assert len(groups) == classes
    assert len({row[0] for row in groups}) == len(groups)
    assert all(len(row) > 8 for row in groups)
    count = sum(len(row) - 1 for row in groups)
    assert count == check["titles"]
    assert all(
        row[0].startswith("k." if k < keys else "v.") for k, row in enumerate(groups)
    )
    assert report["train_titles"] == report["sets"]["train"]["s8"]["n"]
    assert count == sum(part["s8"]["n"] for part in report["sets"].values())
    assert sum(part["changed"] for part in report["sets"].values()) == 0
    assert report["sets"]["test"]["s8"]["right"] >= 100
    assert report["history"][0]["loss"] > report["history"][-1]["loss"] > 0


def test_office_pair_original_external_set_remains_frozen():
    first = json.loads(Path("reports/office-pair-memory-first.json").read_bytes())
    frozen = Path("data/office-pair-aliases.tsv").read_bytes()
    assert first["external_sha256"] == hashlib.sha256(frozen).hexdigest()
    assert first["by_mode"]["внешняя пара"]["online"]["miss"] == 12
    assert first["by_mode"]["перестановка"]["online"]["exact"] == 11
    assert first["score"]["online"]["wrong"] == 0


def test_missing_unit_really_removes_a_preexisting_unit():
    from random import Random

    from bench.office_pair_memory import table_parts
    from integrations.office.reconcile import explicit_unit

    names = [
        "Код",
        "Выдано, ч",
        "Номер",
        "Проведено занятий, ч",
        "Запас",
        "Исправления",
    ]
    for side in [0, 1]:
        pairs = table_parts(
            Random(19), names, ("ч", "часов"), "единица отсутствует", side
        )
        assert explicit_unit(dict(pairs[side])[1]) == ""
        assert explicit_unit(dict(pairs[1 - side])[1]) == "ч"
        assert not dict(pairs[1 - side])[1].endswith("ч ч")
