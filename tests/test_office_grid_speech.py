"""Сравнение с прямыми путями CTC, в том числе при общих префиксах."""

import numpy as np
import pytest

from bench.office_receipt.grid_challenge import VOICES, fresh
from bench.office_receipt.grid_speech import SPEAKERS, templates
from shira.row_speech import (
    ALPHABET,
    BLANK,
    NEVER,
    agreement,
    compressed,
    eligible,
    graph,
    suggest,
    trim_outer_spaces,
)

PHRASE = "номер ноль ноль три два девять один столбец итого"
DAMAGE = PHRASE.replace("ноль", "нол", 1)


def trace(text, cost=25):
    scores = np.full((2 * len(text) + 1, BLANK + 1), -cost, np.float32)
    scores[::2, BLANK] = 0
    for t, ch in enumerate(text):
        scores[2 * t + 1, ALPHABET.index(ch)] = 0
    return scores


def direct(scores, forbidden):
    g = graph()
    arcs = g.previous
    indices = np.asarray([v for row in arcs for v in row], dtype=np.intp)
    starts = np.r_[0, np.cumsum([len(row) for row in arcs[:-1]])]
    cost = np.full(len(g.tokens), NEVER, dtype=np.float32)
    cost[0] = 0
    bad = [t for t, (k, i) in g.tags.items() if forbidden(k, i)]
    for row in trim_outer_spaces(scores):
        cost = np.maximum.reduceat(cost[indices], starts) + row[g.tokens]
        cost[bad] = NEVER
    return float(cost[g.ends].max())


def test_compressed_step_preserves_unequal_branch_counts():
    arcs = [[0], [1, 0], [2, 3, 4, 1, 0], [4, 3], [4, 1, 0]]
    step = compressed(arcs)
    rng = np.random.default_rng(9563)
    for _ in range(20):
        x = rng.standard_normal(len(arcs)).astype(np.float32)
        expected = np.asarray([x[states].max() for states in arcs])
        assert np.array_equal(expected, step(x))


@pytest.mark.parametrize(
    "text,code",
    [
        (PHRASE, "003291"),
        ("колонка к оплате строка один один два два два", "11222"),
        ("заявка три три три три колонка итог", "3333"),
        ("столбец долг номер два семь восемь девять ноль три пять", "2789035"),
    ],
)
def test_shorter_longer_and_repeated_slots_are_compared(text, code):
    # Искусственные неоднородные конкуренты для всех позиций.
    rng = np.random.default_rng(6408)
    x = trace(text)
    x = x * rng.uniform(0.1, 1, x.shape).astype(np.float32)
    g = graph()
    path = g.read(x)
    assert path["words"] == text and path["code"] == code
    best = direct(x, lambda k, i: False)
    # Исключаем текущую цифру из каждой позиции отдельно. Добавление
    # цифры проверяем через тест запрета позиции в оптимуме и метки.
    assert -0.01 < best <= 0.01
    alternatives = [
        direct(x, lambda k, i, j=j, c=c: k == j and i == int(c))
        for j, c in enumerate(code, 1)
    ]
    # Независимый расчёт по удалению всех завершений в каждой длине
    # для случая, когда альтернативой является дописанная справа цифра.
    candidates = [v for v, (k, i) in g.tags.items() if k > len(code)]
    # В двух слоях для состояния храним, была ли посещена длинная позиция.
    hit = np.zeros(len(g.tokens), bool)
    hit[candidates] = True
    a = np.full((2, len(g.tokens)), NEVER, np.float32)
    a[0, 0] = 0
    for row in trim_outer_spaces(x):
        a = np.stack([g.into(z) for z in a]) + row[g.tokens]
        a[1, hit] = a[:, hit].max(axis=0)
        a[0, hit] = NEVER
    alternatives.append(a[1, g.ends].max())
    assert path["gap"] == pytest.approx(best - max(alternatives), abs=0.001)
    from shira.row_speech import COLUMNS

    other = direct(x, lambda k, i: k == 0 and COLUMNS[i] == path["label"])
    assert path["title_gap"] == pytest.approx(best - other, abs=0.001)


@pytest.mark.parametrize(
    "bad",
    [
        None,
        [],
        np.nan,
        np.array(1.0),
        np.zeros((10, 35)),
        np.zeros((271, 35)),
        np.zeros((60, 13)),
        np.full((110, 35), np.nan),
        np.full((100, 35), np.inf),
        np.ones((160, 35)),
        np.zeros((250, 35), np.int64),
    ],
)
def test_invalid_evidence_yields_no_candidate(bad):
    assert suggest(DAMAGE, bad) is None


def test_no_other_digit_title_correction_or_word_insertion():
    x = trace(PHRASE)
    for heard in [
        PHRASE,
        "не " + DAMAGE,
        DAMAGE + " удали",
        DAMAGE + " стоп",
        PHRASE.replace("ноль", "семь", 1),
        PHRASE.replace("ноль", "но", 1),
        PHRASE.replace("ноль", "нол"),
        PHRASE.replace("итого", "итоги"),
        PHRASE.replace("итого", "итог"),
        PHRASE.replace("ноль", "нуль", 1),
        "",
        "что теперь делать",
        "x" * 10000,
    ]:
        assert suggest(heard, x) is None
    # Даже идеальный путь с другой цифрой не исправляет исходное слово.
    assert suggest(DAMAGE, trace(PHRASE.replace("ноль", "один", 1))) is None


def test_no_guessing_without_both_acoustic_margins():
    p = graph().read(trace(PHRASE))
    assert eligible(DAMAGE) == PHRASE
    for field, too_weak in (("gap", 6.999), ("title_gap", 6.999), ("loss", 5.501)):
        assert agreement(DAMAGE, {**p, field: too_weak}) is None
    assert agreement(DAMAGE, p) == PHRASE
    assert suggest(DAMAGE, trace(PHRASE, cost=0.05)) is None
    assert suggest(DAMAGE, trace(PHRASE)) is None
    x = trace(PHRASE)
    pos = 2 * PHRASE.index("ь") + 1
    x[pos, BLANK] = 0.0
    x[pos, ALPHABET.index("ь")] = -1.5
    assert suggest(DAMAGE, x) == PHRASE
    x[pos, ALPHABET.index("ь")] = -6
    assert suggest(DAMAGE, x) is None


def test_holdout_has_different_commands_and_ids():
    known = {r["text"] for who in SPEAKERS for r in templates(5923017, who)}
    for who in VOICES:
        rows = list(fresh(7100591, who))
        assert [r["id"] for r in rows] == list(range(48))
        assert sum(x["target"] is not None for x in rows) == 24
        assert all(x["text"] not in known for x in rows if x["target"])


def test_row_vote_treats_neighboring_speech_as_refusal_not_an_edit():
    from shira.row_speech import private_vote

    raw = PHRASE.replace("итого", "цена")
    x = trace(raw)
    assert private_vote(raw, x) is None
    assert private_vote(raw, None) is False
    # Добавляем вероятность «с» непосредственно до «цена». Жадный
    # путь всё ещё читает «цена», но теперь рядом слово «сцена».
    x[raw.index("цена") * 2, ALPHABET.index("с")] = -2
    assert private_vote(raw, x) is False
    assert private_vote(raw.replace("цена", "сцена"), x) is False


def test_row_mode_only_applies_to_the_first_turn_without_overriding_other_modes():
    import queue
    import threading

    from shira.audio_worker import Audio
    from shira.continuation import ChatPause

    worker = Audio.__new__(Audio)
    worker.pause_lock = threading.RLock()
    worker.pause = ChatPause()
    worker.race = 0
    worker.support = worker.row = False
    worker.listen_id = 5
    worker.asr = queue.Queue(10)

    def arm(**kwargs):
        worker.request({"cmd": "support", "generation": 5, "row": True, **kwargs})

    def begin(index):
        worker.queue_asr(("start", index, None))
        return worker.asr.get_nowait()[2]

    arm(generation=4)
    assert begin(1) is None
    arm()
    assert begin(2) == "row" and begin(3) is None
    arm()
    arm(row=False)
    assert begin(4) is None
    arm(chat=True)
    assert begin(5) == "chat"
    arm(chat=True, document=True)
    assert begin(6) == "document"
    arm()
    worker.request({"cmd": "race", "generation": 5, "serial": 192})
    assert begin(7) == 192 and not worker.row


def test_decoder_does_not_change_transcript_and_releases_private_scores():
    from shira.duplex import Decoder

    class Ear:
        def reset(self):
            self.turn_scores = None
            self.quiet = self.frames = 0
            self.buffer = ""

        def recognize(self, frame):
            self.quiet = 22
            self.frames = 12
            return self.buffer

    x = trace(PHRASE)
    pos = 2 * PHRASE.index("ь") + 1
    x[pos, BLANK] = 0.0
    x[pos, ALPHABET.index("ь")] = -1.5
    heard = []
    e = Ear()
    decoder = Decoder(e, heard.append)
    decoder.consume(("start", 4, "row"))
    assert e.turn_scores == [] and e.score_limit == 27
    e.turn_scores = [x]
    e.buffer = DAMAGE
    decoder.consume(("finish", 4, (0, False)))
    assert heard[-1]["text"] == DAMAGE and heard[-1]["row_vote"] == PHRASE
    assert e.turn_scores is None and not decoder.in_row
    decoder.consume(("start", 5, None))
    e.buffer = "как дела"
    decoder.consume(("finish", 5, (0, False)))
    assert heard[-1]["text"] == "как дела" and "row_vote" not in heard[-1]
    decoder.consume(("start", 6, "row"))
    e.turn_scores = [x]
    e.buffer = "стоп"
    decoder.consume(("finish", 6, (1, False)))
    assert [x["event"] for x in heard[-2:]] == ["stop", "ended"]
    assert not decoder.in_row and e.turn_scores is None
    decoder.consume(("start", 7, "row"))
    e.turn_scores = [x]
    decoder.consume(("reset", 8, None))
    decoder.consume(("finish", 7, (0, False)))
    assert heard[-1]["id"] == 6 and not decoder.in_row
