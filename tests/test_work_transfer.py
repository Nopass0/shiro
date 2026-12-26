"""Tests for the optional contextual office ranker and its release artifact."""

from pathlib import Path

import numpy as np
import pytest

from bench.deskwork import trajectory
from bench.deskwork.transfer import EXTRA, TERMS, examples
from bench.work_meaning import BASE, MODEL, WEIGHTS, cases, evaluate
from bench.work_transfer import READER
from shira.work_policy import BIND, WorkPolicy
from shira.work_transfer import (
    LABELS,
    TOPICS,
    WIDTH,
    WorkTransfer,
    arithmetic,
    numbers,
    passages,
    read_passages,
)


@pytest.mark.parametrize(
    ("stage", "text", "expected"),
    [
        ("revision", "Редакции 4 и 9, для повторного номера используй 9.", "last"),
        ("revision", "Редакции 9 и 4, для повторного номера используй 4.", "first"),
        ("returns", "Возвратов три на пятнадцать продаж, останется двенадцать.", "net"),
        ("returns", "Если продали 56 и вернули 8, засчитай 8.", "refunds"),
        ("returns", "Если продали 56 и вернули 8, засчитай 56.", "sales"),
        ("returns", "Если продали 56 и вернули 28, засчитай 28.", None),
        ("status", "Проверяются 16, провели 20, останется 36.", "both"),
        ("status", "Проверяются 16, провели 20, останется 16.", "pending"),
        ("status", "Проверяются 16, провели 20, останется 20.", "closed"),
        (
            "fx",
            "На день счёта 81,70, на день договора 79,20, переведи по 81,70.",
            "billing",
        ),
        (
            "fx",
            "На день счёта 81,70, на день договора 79,20, переведи по 79,20.",
            "contract",
        ),
        ("fee", "Сумма 1500,25, перевозка 100, итог 1600,25.", "once"),
        ("fee", "Стоимость отгрузки 480, доставка 18, итог 480.", "none"),
        ("basis", "Аренда с 4 по 10, оплатить 6 суток.", "night"),
        ("basis", "Аренда с 4 по 10, оплатить 7 суток.", "day"),
        ("basis", "В заявке 16 единиц, на складе 9, оплатить 7.", "stock"),
        ("basis", "В заявке 16 единиц, на складе 9, оплатить 16.", "unit"),
        ("trigger", "Для споров при расчёте 220, в счёте 380.", "excess"),
        ("trigger", "Для споров при расчёте 380, в счёте 220.", "short"),
        (
            "trigger",
            "Для споров 190 в счёте и 200 в расчёте, а также 200 против 190.",
            "any",
        ),
        ("fee", "Пусть будет 7 писем, три вложения и 10 заказов.", None),
    ],
)
def test_arithmetic_direction(stage, text, expected):
    assert arithmetic(stage, text.casefold().replace("ё", "е")) == expected


def test_numeric_guards_and_clause_context():
    assert numbers("02.01.2025 и 10.01.2025") == []
    assert numbers("по 42,15 за штуку") == [42.15]
    assert len(passages("Определяем курс. Действует ставка при подписании.")) == 3
    assert not any(merged for _, merged in passages("Правила задачи.\nТема письма."))
    assert len(passages("Выбери цену.\n" * 300)) <= 56


def test_training_data_has_only_supported_targets():
    assert set(EXTRA) == set(TERMS) == set(LABELS)
    unique = {}
    for label, text, family in examples():
        assert text not in unique or unique[text] == label
        unique[text] = label
        assert label in LABELS or label is None and family == "background"
    assert len(unique) > 1500


def test_deployment_graph_is_self_contained_and_attributed():
    onnx = pytest.importorskip("onnx")
    model = onnx.load(READER, load_external_data=False)
    onnx.checker.check_model(model)
    assert model.opset_import[0].version == 17
    assert not any(value.external_data for value in model.graph.initializer)
    meta = {item.key: item.value for item in model.metadata_props}
    assert meta["storage"] == "fp16"
    assert meta["shiro_reader"] == "1"
    for name in [
        "MIT License",
        "sergeyzh",
        "cointegrated",
        "RuBERT",
        "93769a3b",
        "e8ed3b0c",
    ]:
        assert name in meta["legal"]


@pytest.fixture(scope="module")
def predictor():
    if not (MODEL / "semantic.onnx").exists():
        pytest.skip("optional pretrained Russian encoder")
    return WorkTransfer(WorkPolicy(BASE), READER, MODEL)


def test_context_reader_supports_dynamic_batches(predictor):
    sentences = [
        "Три оплаты.",
        "Сравните две версии с исходной записью.",
        ("накладная " * 105) + "добавь доставку",
    ]
    q = predictor
    raw = read_passages(q.model, q.reader, sentences)
    assert raw.shape == (len(sentences), WIDTH) and np.isfinite(raw).all()
    reverse = read_passages(q.model, q.reader, sentences[::-1])[::-1]
    np.testing.assert_allclose(raw, reverse, atol=1e-4)
    assert q.reader.get_providers()[0] == "CPUExecutionProvider"
    assert len(TOPICS) == 11 and len(LABELS) == 34


def test_reader_abstains_when_sources_are_unavailable_or_conflict(predictor):
    p = predictor
    p.reset()
    assert p._score("basis", None) is None
    assert p._score("status", "Операция " * 1200) is None
    assert (
        p._score("revision", "Версии 5 и 7, берём 7.\nВерсии 4 и 8, берём 4.") is None
    )
    assert (
        p._score("revision", "Возьми максимальную версию.\nОставь минимальную версию.")
        is None
    )
    assert p._score("fx", "Сегодня отличная погода.") is None
    assert p.suggest({"status": "paused", "ok": True}) is None


def test_no_private_files_and_cache_is_discarded(predictor, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    p = predictor
    p.reset()
    p._score("trigger", "Обрати внимание на заявленные суммы сверх расчёта.")
    assert p._passages and all(isinstance(k, int) for k in p._passages)
    assert all(
        v.dtype == np.float32 and v.shape == (WIDTH,) for v in p._passages.values()
    )
    p.reset()
    assert not p._last and not p._passages
    assert not list(Path.cwd().iterdir())


def test_incompatible_graph_rejected(predictor):
    with pytest.raises(ValueError):
        WorkTransfer(
            WorkPolicy(BASE), MODEL / "semantic.onnx", predictor.model, priors=WEIGHTS
        )


def test_reference_selection_and_untampered_actions(predictor):
    q = predictor
    q.reset()
    for state, gold in trajectory(2, 7420, wording=3):
        if gold.split(".")[1] not in BIND:
            continue
        baseline = q.policy.suggest(state)
        assert q.suggest(state) == baseline
        bound = [
            {**c, "title": "Материал не указан в поручении"}
            for c in state["candidates"]
            if c["id"].split(".")[1] == gold.split(".")[1]
        ]
        assert q.suggest({**state, "candidates": bound}) is None


def test_declared_variants_on_fresh_seeds(predictor):
    for w in range(4):
        result = evaluate(predictor, cases(w, 6, "dev"))
        assert result["accepted_traces"] == 6
        assert result["correct"] == 174
        assert not result["stage_switch_errors"] and not result["accepted_wrong"]
