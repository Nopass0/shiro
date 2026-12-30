"""Reading tests run with neither downloaded weights nor source passages."""

import numpy as np
import pytest
from tokenizers import Tokenizer, models, pre_tokenizers

from bench.span_data import Example, overlap, training
from bench.span_office import generate
from shira.span_reader import QUERY, WINDOW, Reader, Window, arrays, rank, windows


def tok():
    obj = Tokenizer(
        models.WordLevel(
            {"[PAD]": 0, "[CLS]": 1, "[SEP]": 2, "[UNK]": 3}, unk_token="[UNK]"
        )
    )
    obj.pre_tokenizer = pre_tokenizers.Whitespace()
    return obj


def test_many_windows_keep_original_offset_and_variable_width_logits():
    source = "Папка №45. " + ("данные " * 158) + "Принято 52 коробки. Проверено."
    rows = windows(tok(), "Сколько коробок приняли?", source)
    assert len(rows) == 1
    source = "Папка №45. " + ("данные " * 192) + "Принято 52 коробки. Проверено."
    a, b = source.index("52"), source.index("коробки") + len("коробки")
    rows = windows(tok(), "Сколько коробок приняли?", source)
    assert len(rows) == 2 and len(rows[0].ids) == WINDOW and len(rows[1].ids) < 100
    logs = []
    for w in rows:
        z = np.zeros((len(w.ids), 2), dtype=np.float32)
        for first, last in w.targets([(a, b)]):
            z[first, 0] = 7.0
            z[last, 1] = 8.0
        logs.append(z)
    hit = rank(source, rows, logs)
    assert hit.quote(source) == "52 коробки" and hit.score == 15
    ids, seg = arrays(rows)
    assert ids.shape == seg.shape == (2, WINDOW)
    assert (seg[0, : rows[0].start] == 0).all()
    assert int(seg.sum()) == sum(len(r.offsets) for r in rows)
    assert rows[0].offsets[-48:] == rows[1].offsets[:48]
    logs[1][0, 1] = np.nan
    assert rank(source, rows, logs) is None


def test_no_answer_for_oversized_question_hidden_text_or_incomplete_reader():
    assert not windows(tok(), "", "значение")
    assert not windows(tok(), "Как?", "")
    assert not windows(tok(), "что " * (QUERY + 1), "здесь")
    assert not windows(tok(), "Как?", "текст " * 4000)
    r = Reader.__new__(Reader)
    r.tok = tok()
    assert r.predict("где", "а" * 1537) is None
    assert r.predict("где", "данные", cancel=lambda: True) is None
    assert r.predict("б" * 321, "тут") is None
    with pytest.raises(ValueError):
        rank("A", [Window([1, 3, 2], 1, [(0, 1)])], [np.zeros((2, 2))])


def test_align_question_to_literal_subwords_and_noanswer():
    text = "Классный проект"
    w = Window([1, 2, 3, 4, 5, 2], 2, [(0, 5), (5, 8), (9, 15)])
    z = np.zeros((6, 2), np.float32)
    z[3] = 20
    assert rank(text, [w], [z]).quote(text) == "Классный"
    assert w.targets([(1, 8), (1, 8)]) == [(2, 3)]
    assert w.targets([(8, 17)]) == []
    z[0] = 26
    assert rank(text, [w], [z]).score < 0
    missing = Example("a", "b", "Кого наградили?", text, ())
    assert training([missing], tok())[0][1] == (0, 0)


def test_test_collections_have_no_shared_projects_or_people():
    data = [generate(k, 80) for k in ("train", "dev", "transfer")]
    assert data[1] == generate("dev", 80)
    assert len({s.document for rows in data for s in rows}) == 240
    for rows in data:
        assert len(rows) == 80
        assert sum(bool(s.answers) for s in rows) == 32
        assert all(v in s.context for s in rows for v in s.expected())
        assert all(len(s.context) <= 1536 for s in rows)
    assert overlap("Год 2025.", ["2025", "Год 2025"]) == (1, 1.0)
    assert overlap("первый проект", ["второй проект"]) == (0, 0.5)
    assert overlap("пройдёт", ["пройдет"]) == (1, 1.0)
