"""Воспроизводимость и целостность локальной подсказки для файла."""

from __future__ import annotations

import hashlib
import json
from base64 import b64decode, b64encode
from itertools import pairwise
from pathlib import Path

import numpy as np
import pytest

from bench.office_repair_data import DEV, ROLES, TEST, TRAIN, cases
from bench.office_repair_fit import WIDTH, Row, accepted, train, training_digest
from bench.office_repair_runtime import NAME, prepare, products, recording, sources
from integrations.office.totals import inspect


def test_held_speakers_and_titles_are_disjoint():
    assert not (set(ROLES["fit"] + ROLES["dev"]) & set(ROLES["test"]))
    assert not (set(TRAIN + DEV) & set(TEST))
    train_set = {q["control"] for k in ("fit", "dev") for q in cases(k)}
    hold = {q["control"] for q in cases("test")}
    assert len(hold) == 161 and not train_set & hold


def test_actual_provenance_and_workbook(tmp_path):
    record = recording()
    assert record["transcript"] == ["письмо база свель оплату и сумму"]
    assert record["expected"]["confirmed"] is False
    root = tmp_path / "exercise"
    prepare(root)
    with pytest.raises(FileExistsError):
        prepare(root)
    request = {
        "kind": "eml",
        "data": b64encode(sources()[NAME]).decode(),
        "sheet": 0,
        "encoding": "auto",
        "selected": [1, 3],
        "audit": True,
        "differences": False,
    }
    dest = root / "Материалы" / "Сверка Shiro 01"
    dest.mkdir()
    book = dest / "Сверка.xlsx"
    book.write_bytes(b64decode(inspect(request)["output"]))
    answer = products(root)
    assert [q[-1] for q in answer["columns"]] == ["0,00", "−110,00"]
    book.write_bytes(b64decode(inspect(request | {"selected": [1, 2]})["output"]))
    with pytest.raises(ValueError, match="Неверная сверка"):
        products(root)


def test_convex_fit_and_seen_gate():
    values = np.zeros((2, WIDTH), np.float32)
    values[:, 0] = 1
    values[:, 1] = [1, -1]
    target = ("Книга.csv", "Сверь доход")
    examples = [
        Row(
            key=0,
            voice="a",
            kind="valid",
            source="asr",
            target=target,
            parsed=None,
            extra=[(target, "свель", "сверь", 1, values[0])],
        ),
        Row(
            key=1,
            voice="b",
            kind="other",
            source="asr",
            target=None,
            parsed=None,
            extra=[(target, "смель", "сверь", 1, values[1])],
        ),
    ]
    w, result = train(examples)
    losses = result["regularized_loss_per_candidate"]
    assert losses[-1] < losses[0] and all(b <= a for a, b in pairwise(losses))
    assert accepted(examples[0], "seen", w, 0.5, set()) is None
    assert accepted(examples[0], "seen", w, 0.5, {("свель", "сверь")}) == target
    assert accepted(examples[1], "fit", w, 0.5) is None


def test_committed_selection_and_holdout():
    path = Path("reports/office-repair-fit.json")
    fit = json.loads(path.read_bytes())
    hold = json.loads(Path("reports/office-repair-holdout.json").read_bytes())
    assert fit["training"]["positive"] + fit["training"]["negative"] == 184
    canonical = path.read_bytes().replace(b"\r\n", b"\n")
    assert hold["training_sha256"] == hashlib.sha256(canonical).hexdigest()
    assert training_digest(canonical.replace(b"\n", b"\r\n")) == hold["training_sha256"]
    assert training_digest(canonical + b" ") != hold["training_sha256"]
    assert hold["samples"]["rows"] == 322 and hold["rust_parity"] == 644
    for speaker in ROLES["test"]:
        data = hold["results"][speaker]["seen"]
        assert data["repair_wrong"] == data["extra_on_reject"] == 0
        assert data["direct"] + data["repair"] + data["miss"] == 105
        assert data["rejected"] == 56
