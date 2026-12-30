from pathlib import Path

import numpy as np
import pytest

from bench.memo_fit import supported
from shira.doc_reader import PROSE, DocumentReader
from shira.memo_context import echo, split
from shira.memo_reader import (
    CHECK,
    MEMO,
    REVIEW,
    MemoCheck,
    Notes,
    acceptable,
    factors,
    usable,
)
from shira.memo_scope import anchored, attach, complete, initial, local_fact, narrative
from shira.span_reader import Evidence


def candidate(s, v):
    a = s.index(v)
    return Evidence(a, a + len(v), 6, 4, 2, -0.17)


def test_calibration_annotations_are_separate_from_both_tests():
    rows = list(supported())
    assert len(rows) == 108 and len({e.context for e in rows}) == 36
    assert sum(bool(e.answers) for e in rows) == 72
    assert all(not r.answers or r.context.count(r.expected()[0]) == 1 for r in rows)


@pytest.mark.parametrize(
    "q,c",
    [
        (
            "Сколько денег потратили на проект Маяк?",
            "Сводка проекта. Всего потрачено триста тысяч рублей.",
        ),
        ("Кто отвечает за «Весну»?", "В отчёте на вчера было такое же название."),
        (
            "Когда можно получить заказ 125?",
            "Заказ 1256 приедет к нам только на следующей неделе.",
        ),
        (
            "Когда получать коробку?",
            "Срок выдачи отменён. Прежде писали про первое мая.",
        ),
        (
            "Когда забирать документы?",
            "Дата выдачи: 18 мая. Окно будет открыто до шести.",
        ),
        ("Когда будет показ?", "Проект «Смена». Сдача состоится завтра после обеда."),
        (
            "Кто такой физик?",
            "Научная степень физика определяется соответствующей комиссией.",
        ),
        ("Куда зайти?", "На месте встречи (дом напротив фонтана) уже никого."),
        (
            "Кто пришёл во второй корпус?",
            "В первый корпус пришла экскурсия из соседнего сада.",
        ),
        ("Сколько выйдет в сумме?", "Ещё купила два пакета овощей и три банки воды."),
    ],
)
def test_avoid_weakening_a_record_or_calculation(q, c):
    assert not (initial(q, c) and acceptable(q, c) and narrative(q, c))


@pytest.mark.parametrize(
    "q,c,value",
    [
        (
            "Где искать паспорта?",
            "Мы больше не держим паспорта в кладовке.",
            "в кладовке",
        ),
        (
            "В какой день приедут гости?",
            "Мы хотели в четверг. Потом договорились на выходные.",
            "в четверг",
        ),
        (
            "Сколько мест осталось в зале?",
            "Там остались красные кресла без подставок.",
            "красные",
        ),
        (
            "Кто теперь ведёт занятия?",
            "На имя Ирина поступила заявка из бассейна.",
            "Ирина",
        ),
        (
            "Какой номер телефона?",
            "Номер больницы висит рядом с расписанием.",
            "рядом с расписанием",
        ),
        (
            "Когда идёт поезд в выходные?",
            "По будням поезд уходит в полночь. В выходные своё расписание.",
            "в полночь",
        ),
        ("Когда начало в пятницу?", "Вчера в 7:15. На пятницу другие планы.", "7:15"),
        (
            "Что взять с собой?",
            "В начале просят вымыть руки, а потом пройти в зал.",
            "вымыть руки",
        ),
        ("Во сколько теперь начало?", "Старт перенесли с 15:00 на 17:00.", "15:00"),
        (
            "Когда открываются двери?",
            "График с 9:00 по 17:00 остаётся прежним.",
            "9:00 по 17:00",
        ),
        (
            "Сколько яблок купили?",
            "За фрукты заплатили 35 рублей и поехали домой.",
            "35 рублей",
        ),
    ],
)
def test_candidate_must_fit_the_field_and_source(q, c, value):
    e = candidate(c, value)
    assert not (usable(q, c, e) and anchored(q, c, e) and local_fact(q, c, e))


def test_units_and_prepositions_use_only_document_offsets():
    c = "В зале удалось продать 425 экземпляров. Пришли из-за дождя."
    e = candidate(c, "425")
    assert complete("Какой тираж?", c, e).quote(c) == "425 экземпляров"
    e = candidate(c, "дождя")
    assert attach("Из-за чего пришли?", c, e).quote(c) == "из-за дождя"
    assert attach("Когда?", c, e) == e
    c = "Включи верхний свет, а я почитаю."
    e = candidate(c, "верхний")
    assert complete("Какой свет включить?", c, e).quote(c) == "верхний свет"
    assert complete("Какой выбрать?", c, e) == e


def test_notes_weights_and_local_vectors(tmp_path):
    q = "Где мой журнал?"
    c = "На столе газета, а журнал в коридоре. Стемнело."
    e = candidate(c, "в коридоре")
    n, pieces = split(c, e)
    assert len(pieces) == 3 and n == 1

    class Stub:
        def encode(self, seq):
            assert (
                seq[0] == q
                and seq[1].endswith("коридоре.")
                and "коридоре" not in seq[2]
            )
            assert len(seq) == 6
            return np.ones((len(seq), 312), np.float32)

    extra = echo(q, c, e, e, Stub())
    assert extra.shape == (59,) and factors(q, c, e, e).shape == (81,)
    assert echo(q, c, e, e, None, lambda: True) is None
    for beta, cut in [
        (np.zeros(82), 1.0),
        (np.zeros(141), np.inf),
        (np.full(141, np.nan), 0.5),
    ]:
        np.savez(tmp_path / CHECK, beta=beta, cut=cut)
        with pytest.raises(ValueError):
            MemoCheck(tmp_path)
    np.savez(tmp_path / CHECK, beta=np.r_[np.zeros(140), 1.25], cut=0.5)
    check = MemoCheck(tmp_path)
    assert check.score(q, c, e, e, extra) == 1.25
    extra[3] = np.nan
    assert check.score(q, c, e, e, extra) == -np.inf


def test_primary_not_recomputed_and_cancellation_does_not_cache_user_input(tmp_path):
    q = "Что принесли в четверг?"
    c = "Пока гости собирались во дворе перед домом, дети принесли газеты и булочки, а затем долго рассматривали картинки."
    e = candidate(c, "газеты")
    for model in (MEMO, CHECK, REVIEW, PROSE):
        (tmp_path / model).touch()

    class Stub:
        def __init__(self):
            self.calls = 0

        def predict(self, *_):
            self.calls += 1
            return e

        def score(self, *_):
            return -3

        cut = 1.5

    class Check:
        def predict(self, q, c, plain, cancel):
            assert plain() == plain() == e
            return e

    r = DocumentReader(tmp_path, tmp_path, None)
    r.gate = r.prose = Stub()
    r.notes = Check()
    assert r.predict(q, c).path == "memo"
    assert r.predict(q, c).quote(c) == "газеты"
    assert r.prose.calls == 2
    assert r.predict(q, c, lambda: True) is None and r.prose.calls == 2


def test_active_note_route_requires_all_artifacts_and_can_abort():
    base = Path(".local/models")
    root = Path("models")
    if not (base / "semantic.onnx").is_file() or not (root / MEMO).is_file():
        pytest.skip("install optional note reader")
    from shira.semantic import Meaning

    obj = Notes(base, root, Meaning(base))
    assert obj.other is None
    assert (
        obj.predict(
            "Где лежит фонарь?",
            "В шкафу лежит фонарь, забери его завтра.",
            None,
            lambda: True,
        )
        is None
    )
    assert obj.other is None
