"""Две разные пары на тех же данных. Перекрёстная замена меняет отбор."""

import json
import random

import pytest

from bench import office_pair_intent as task
from bench import office_subset_workflow as route
from integrations.office.reconcile import process
from tests.test_office_reconcile import item, request
from tests.test_office_subset import filtered, rule


@pytest.mark.parametrize("forms", [False, True])
def test_unselected_columns_have_different_rows_for_the_same_condition(forms):
    create, _, _ = task.variant(forms)
    for seed in random.Random(20261230).sample(range(1_000_000, 990_000_000), 20):
        a, b = create(seed)
        files = [item(a), item(b)]
        for table in files:
            facts = process(request(table))
            assert facts["ok"]
            assert facts["files"][0]["suggest_key"] == 1
            assert facts["files"][0]["suggest_value"] is None
        proposed = process(request(*files, mapping="suggest"))
        assert proposed == {"ok": False, "error": task.MISSING}
        for i, (x, y) in enumerate(task.PAIR.values()):
            result, rows = filtered(
                *files, rule("abs_gt", 10000, "₽"), mapping=[[1, x], [1, y]]
            )
            assert result["counts"][:2] == [10, 6] and result["totals"][2] == 0
            assert len(rows) == 2 * i and bool(result["audit"]) == bool(i)
        for j in [0, 2]:
            _, wrong = filtered(
                *files, rule("abs_gt", 10000, "₽"), mapping=[[1, j], [1, j]]
            )
            assert len(wrong) > 2


@pytest.mark.parametrize("forms", [False, True])
def test_external_fixture_must_not_be_substituted(tmp_path, forms):
    pytest.importorskip("openpyxl")
    root = tmp_path / "demo"
    table, marker, _ = task.variant(forms)
    route.prepare(root, 555005551, table=table, marker=marker)
    assert task.contrast(root, forms=forms)[0] == 555005551
    with pytest.raises(ValueError, match="Источник данных"):
        task.contrast(root, forms=not forms)
    path = root / "source.json"
    doc = json.loads(path.read_bytes())
    doc["seed"] += 1
    path.write_text(json.dumps(doc), encoding="utf-8")
    with pytest.raises(ValueError, match="Подмена исходных"):
        task.contrast(root, forms=forms)
