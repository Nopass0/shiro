"""Document-level limits and pure model behavior, independent of any GGUF."""

from pathlib import Path

import numpy as np
import pytest

from bench.field_fit import samples
from shira.field_reader import (
    FILE,
    KEYS,
    Fields,
    Proposal,
    ambiguous,
    collect,
    extended,
    proposals,
    question,
    read,
    select,
)
from shira.record_scope import project
from shira.span_reader import Evidence


def test_training_includes_both_roles_without_development_templates():
    rows = samples()
    assert len(rows) >= 600
    for role in [True, False]:
        assert {k for _, role_, k in rows if role_ == role} == set(range(len(KEYS)))
    assert question("Кто отвечает за проект «Луна»?") == question("Кто отвечает?")
    assert len({(s, r) for s, r, k in rows}) == len(rows)


def test_numeric_groups_and_word_extender_are_exact_substrings():
    doc = "Бюджет — 3\u00a0274,15 ₽. Начало в 10:49. Поставка 03.10.2027. Потрачено 12 руб."
    assert [(p.kind, p.value(doc)) for p in collect(doc)] == [
        ("money", "3\u00a0274,15 ₽"),
        ("time", "10:49"),
        ("date", "03.10.2027"),
        ("money", "12 руб."),
    ]
    text = "Место — зал Рассвет"
    assert text[8 : extended(text, 8, 11)] == "зал Рассвет"
    assert extended("зал и чай", 0, 3) == 3


@pytest.mark.parametrize(
    "s",
    [
        "Номер заказа 812/4.",
        "Номер заказа 451-А.",
        "Коробок 12–15.",
        "Привезли 3 из 9 коробок.",
        "Оплатили 15 500 рублей и 17 000 рублей.",
        "Встречаемся в 14:00 или 14:30.",
        "Номер заказа А-902.",
        "Количество коробок 1 233.",
    ],
)
def test_numeric_fields_never_reduce_compounds_to_one_component(s):
    assert not collect(s)


@pytest.mark.parametrize(
    "s",
    [
        "Бюджет — 55 000 рублей. Отменён.",
        "Планировали 5 000 рублей. Уточнение, на деле 6 000 рублей.",
        "Бюджет был 21 000 рублей. Теперь 1000 рублей.",
        "Траты за ноябрь 10 рублей. За декабрь 7 рублей.",
        "Руководитель Алексей Иванов. Проект Графит. Бюджет 50 рублей.",
    ],
)
def test_revisions_do_not_override_previous_numbers(s):
    assert ambiguous(s)


def test_unnamed_entity_and_bad_scope_are_not_sent_to_network():
    for doc in (
        "Бюджет 22 000 рублей.",
        "Смета «Другой» 12 000 рублей.",
        "Проект «Луна». Смета 42 000 рублей.",
    ):
        assert project("Бюджет «Марс»?", doc) is None
        assert read(None, None, "Бюджет «Марс»?", doc) is None
    assert read(None, None, "Как?", "План есть.", lambda: True) is None
    assert read(None, None, "Д" * 321, "Проект") is None


def test_duplicate_competing_values_require_disambiguation():
    ev = Evidence(9, 12, 10.0, 4.0)
    a = Proposal(ev, "units", "number", (6.0, 10.0, 10.0, 5.0, 1.0, 1.0))
    b = Proposal(ev, "units", "number", (5.0, 2.0, 1.0, 1.0, 1.0, 1.0))
    assert select([a, b]) is None
    assert select([a]).begin == 9
    assert select([]) is None
    assert not proposals(None, "Сколько осталось?", "В смете 300 рублей.")
    assert not proposals(None, "Сравни суммы", "Записано 900 рублей.")


def test_missing_field_definitions_and_nonfinite_weights_rejected(tmp_path):
    np.savez(tmp_path / FILE, keys=np.array(["q"]))
    with pytest.raises(ValueError):
        Fields(tmp_path, None)
    p = Path("models") / FILE
    if p.exists():
        with np.load(p, allow_pickle=False) as state:
            arrays = dict(state)
        arrays["v"].flat[0] = np.nan
        np.savez(tmp_path / FILE, **arrays)
        with pytest.raises(ValueError):
            Fields(tmp_path, None)


@pytest.fixture(scope="module")
def expert():
    from shira.semantic import Meaning
    from shira.span_reader import Reader

    base = Path(".local/models")
    models = Path("models")
    if not (base / "semantic.onnx").exists() or not (models / FILE).exists():
        pytest.skip("no installed encoder")
    return Fields(models, Meaning(base)), Reader(
        base, models, filename="reader_records.onnx"
    )


def test_scoped_actual_weights(expert):
    doc = "Проект «Марс». Бюджет 17 000 рублей. Проект «Март». Бюджет 3 000 рублей. Потрачено 770 рублей."
    hit = read(*expert, "Сколько потратили на проект «Март»?", doc)
    assert hit and hit.quote(doc) == "770 рублей" and hit.begin == doc.index("770")
    assert not read(*expert, "Сколько потратили на проект «Марс»?", doc)
    assert not read(*expert, "Сколько потратили на проект «Маяк»?", doc)
    assert not read(*expert, "Какой бюджет?", doc)
    assert not read(*expert, "Сколько осталось у «Март»?", doc)
    assert not read(
        *expert, "Сколько потратили?", "Потрачено 4500 рублей и 15 400 рублей."
    )
    assert not read(*expert, "Номер заказа?", "Номер заказа 451-А.")
