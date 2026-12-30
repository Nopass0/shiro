"""Boundary, coordinate and evaluation behavior independent of downloaded models."""

import pytest

from bench.span_data import Example
from bench.span_eval import Prediction, measure, tune
from bench.span_events import make
from bench.span_office import generate
from bench.span_scoped import crop
from shira.record_scope import project, scoped
from shira.span_reader import Evidence

DOC = "Проект «Восток». Выделили 48 000 рублей. Старт в 16:35.\nПроект «Восток 2». Факт 47 229 рублей. Старт в 18:00."


def test_quoted_headers_distinguish_prefixes_and_preserve_exact_offsets():
    class Pick:
        def predict(self, question, context, cancel):
            assert "Восток" not in question
            assert context == "Факт 47 229 рублей. Старт в 18:00."
            return Evidence(5, 18, 5.0, 2.0)

    p = scoped(Pick(), "Сколько ушло на «Восток 2»?", DOC)
    assert p.quote(DOC) == "47 229 рублей"
    assert p.begin == DOC.index("47 229")
    assert p.score == 5 and p.margin == 2
    assert scoped(Pick(), "Сколько ушло на «Восток 2»?", DOC, lambda: True) is None


def test_absent_ambiguous_or_empty_regions_never_dispatch():
    for prompt, doc in [
        ("Когда старт? ", DOC),
        ("А у «Востока»?", DOC),
        ("Кто ведет «Восток 3»?", DOC),
        ("Кто ведет «Восток» и «Восток 2»?", DOC),
        ("Где «Восток»?", DOC + "\nПроект «Восток». Комментарий."),
        ("Где «Восток»?", "Проект «Восток».\nПроект «Юг». В Москве."),
        ("Где «Восток»?", "Проект «Восток». Вчера. Считаем по «Залив». У моря."),
        ("«Восток»", DOC),
        ("Текст?", "Я" * 1537),
    ]:
        assert scoped(None, prompt, doc) is None


def test_lone_title_or_unquoted_complete_name():
    assert project("Когда начало?", "Начало в десять.").explicit is False
    assert project("Когда старт у Восток?", DOC).slice(DOC).endswith("16:35.")
    assert project("Когда старт у Восток?", DOC).key == "восток"
    # A simple unquoted prefix must not select from two plausible matches.
    assert project("Когда старт у Восток 2?", DOC) is None
    assert project("Когда у «ВОСТОК  2»?", DOC).key == "восток 2"
    assert (
        project("Сколько у Восток-24?", "Проект «Юг». Смета.\nПроект «Запад». График.")
        is None
    )


def test_crop_preserves_all_positive_spans_across_splits():
    for split in ("train", "dev", "transfer"):
        for base in generate(split, 100):
            isolated = crop(base)
            if base.answers:
                assert isolated is not None and isolated.expected() == base.expected()
            if isolated:
                assert not isolated.answers or all(
                    0 <= a < b <= len(isolated.context) for a, b in isolated.answers
                )
    with pytest.raises(ValueError):
        crop(Example("k", "d", "Дата для «Восток 2»?", DOC, ((0, 3),)))


def test_corrupted_model_output_cannot_quote_an_adjacent_record():
    class Out:
        def predict(self, *_):
            return Evidence(-19, 5, 33, 44)

    assert scoped(Out(), "Кто у «Восток 2»?", DOC) is None


def test_training_notes_and_absence_metrics():
    train = make(90)
    assert train == make(90)
    dev = make(90, dev=True)
    assert not {r.document for r in dev} & {r.document for r in train}
    assert sum(bool(r.answers) for r in train) == 60
    p = Prediction(True, True, 1, 1, 10, 3, 1, 100)
    n = Prediction(False, True, 0, 0, 2, 3, 1, 100)
    missing = Prediction(True, False, 0, 0, -100, -100, 1, 100)
    assert tune([p] * 30 + [n] * 20, 0.8, 0.03)
    assert tune([p] + [n] * 20, 0.8, 0.03) is None
    m = measure([p, n, missing], 3)
    assert (
        m["precision_exact"] == 1 and m["positive_coverage"] == 0.5 and m["exact"] == 1
    )
