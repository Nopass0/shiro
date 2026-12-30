"""A support vote is bounded evidence. It is never a transcript or an action."""

import itertools
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from shira.answer_bank import AnswerBank
from shira.duplex import Decoder
from shira.hearing import Listener
from shira.help_acoustic import (
    ALPHABET,
    DIM,
    FILE,
    TABLE,
    Acoustic,
    Lexicon,
    accepted,
    keyword_viterbi,
    supports,
)
from shira.windows_help import Help, read

QUERY = "как посмотреть историю в эфер обмена"


def brute(rows, word):
    best = -np.inf
    for a in range(len(rows)):
        for b in range(a + 1, len(rows) + 1):
            for seq in itertools.product([0, 1, 34], repeat=b - a):
                hyp = "".join(ALPHABET[c] for c, _ in itertools.groupby(seq) if c != 34)
                if hyp == word:
                    best = max(
                        best, sum(float(rows[a + i, j]) for i, j in enumerate(seq))
                    )
    return best


def test_free_start_repeat_blank_and_chain_boundaries():
    rng = np.random.default_rng(613)
    words = ("а", "б", "аа", "аб", "ба", "бба", "аба", "ааааа")
    for n in (1, 2, 3, 4, 5):
        rows = np.full((n, 35), -np.inf, np.float32)
        block = rng.standard_normal((n, 3)).astype(np.float32)
        rows[:, [0, 1, 34]] = block - block.max(1, keepdims=True)
        expected = [brute(rows, w) for w in words]
        np.testing.assert_allclose(keyword_viterbi(rows, words), expected, atol=1e-5)


def near(text):
    indices = [idx for w in text for idx in (ALPHABET.index(w), 34)]
    p = np.full((len(indices), 35), -17, np.float32)
    p[np.arange(len(indices)), indices] = 0
    return p


def test_exact_sound_scores_are_bounded_and_inputs_unchanged():
    lex = Lexicon(TABLE)
    rows = near("как посмотреть историю буфера обмена")
    before = rows.copy()
    top = lex.candidates(QUERY, rows)
    assert top and top[0][0] == "history"
    assert all(len(x) == DIM and np.isfinite(x).all() for _, x in top)
    np.testing.assert_array_equal(before, rows)
    for bad in (
        rows[:6],
        rows[:, :34],
        None,
        np.zeros((181, 35)),
        np.full(rows.shape, np.inf),
    ):
        assert not lex.candidates(QUERY, bad)
    assert not lex.candidates(QUERY, np.full_like(rows, -30.0) + np.eye(35)[34] * 30)


@pytest.mark.parametrize(
    "text",
    [
        "стоп",
        "отмена",
        "как не переключать рабочий стол",
        "открой историю буфера обмена",
        "где сбросить пароль",
        "как посмотреть историю буфера на айфоне",
        "как заблокировать компьютер по расписанию",
        "как включить таймер буфера обмена",
        "как найти письма без вложений в почте гугла",
        "как посмотреть историю буфера и запомни имя",
        "как войти в почту введи пароль",
        "просто послушай речь о компьютере",
    ],
)
def test_no_hint_for_commands_negation_or_settings(text):
    assert not accepted(text)


def test_hint_must_be_an_existing_read_only_card_with_evidence():
    bank = AnswerBank.__new__(AnswerBank)
    bank.guide = Help(Path("models"))
    card = next(c for c in read(TABLE) if c.key == "history")
    assert supports(card, QUERY)
    hit = bank.voice_guide(QUERY, "history")
    assert (
        hit
        and hit.key == "help.history"
        and hit.text == card.reply
        and hit.source == "guide"
    )
    for key in (
        "capture",
        "lesson",
        "open",
        "help.history",
        "нет",
        False,
        {},
        None,
        "a" * 256,
    ):
        assert bank.voice_guide(QUERY, key) is None
    assert bank.voice_guide("как увидеть историю в ворде", "history") is None
    assert not bank.voice_guide("нажми и открой историю буфера", "history")


def test_published_head_cannot_load_a_different_dictionary(tmp_path):
    head = Path("models") / FILE
    if not head.is_file():
        pytest.skip("optional support model")
    model = Acoustic(head)
    assert (
        model.choose(QUERY, near("как посмотреть историю буфера обмена")) == "history"
    )
    assert not model.choose(QUERY, None)
    with np.load(head, allow_pickle=False) as z:
        payload = dict(z)
    for field, bad in [
        ("digest", "unrelated"),
        ("cut", np.nan),
        ("w1", np.zeros(DIM, "f")),
        ("w2", np.ones(3)),
    ]:
        np.savez(tmp_path / FILE, **{**payload, field: bad})
        with pytest.raises(ValueError):
            Acoustic(tmp_path / FILE)


def test_retained_frames_are_bounded_even_on_silence():
    listener = Listener.__new__(Listener)
    result = np.zeros((1, 10, 35), np.float32)
    result[:, :, 34] = 1
    listener.asr = SimpleNamespace(run=lambda *_: (result, None))
    listener.reset()
    listener.score_limit = 18
    listener.turn_scores = []
    frame = np.zeros(4800, np.int16)
    for _ in range(18):
        listener.recognize(frame)
    assert sum(q.nbytes for q in listener.turn_scores) == 25200
    listener.recognize(frame)
    assert listener.turn_scores is None
    listener.reset()
    assert listener.score_limit == 12 and listener.turn_scores is None


def test_hint_on_final_only_and_never_on_race_or_stale_packets():
    class Fake:
        def reset(self):
            self.frames = 0
            self.quiet = 50
            self.buffer = ""
            self.turn_scores = None

        def recognize(self, pcm):
            if self.turn_scores is not None:
                self.turn_scores.append(np.zeros((10, 35), "f"))
            self.frames += 1
            self.buffer = QUERY
            return self.buffer

    events = []
    votes = []
    act = SimpleNamespace(
        choose=lambda raw, p: votes.append((raw, p.shape)) or "history"
    )
    d = Decoder(Fake(), events.append, support=act)
    for i, mode, code, long in [
        (1, None, 0, False),
        (2, "chat", 0, False),
        (3, 4, 0, False),
        (4, "chat", 0, True),
        (5, "chat", 1, False),
    ]:
        d.consume(("start", i, mode))
        d.consume(("part", i - 1, None))
        d.consume(("part", i, None))
        d.consume(("finish", i, (code, long)))
        assert d.net.turn_scores is None
    voted = [e for e in events if "help_vote" in e]
    assert len(voted) == 1 and votes == [(QUERY, (40, 35))]
    assert voted[0] == {
        "event": "heard",
        "id": 2,
        "text": QUERY,
        "code": 0,
        "help_vote": "history",
    }
    assert any(e["event"] == "stop" for e in events)


def test_chat_vote_can_only_supply_help_and_is_discarded_on_context_change(tmp_path):
    from collections import deque

    from shira.memory import Memory
    from shira.reply_match import WIDTH
    from shira.worker import Local

    class Vectors:
        def encode(self, texts):
            return np.zeros((len(texts), WIDTH), np.float32)

    mem = Memory(tmp_path)
    try:
        bot = object.__new__(Local)
        bot.answers = AnswerBank(Path("models"), Vectors(), mem)
        bot.faq = []
        bot.lookup = {}
        bot.history = deque(maxlen=8)
        bot.gguf = tmp_path
        bot.generator = None
        bot.watch = None
        bot.inputs = {"mic"}
        bot.watching = False
        bot.observation = lambda q: None
        reset = SimpleNamespace(reset=lambda: None)
        bot.search = bot.boards = reset
        actions = []
        bot.actions = SimpleNamespace(
            task=None,
            cancel=lambda: None,
            begin=lambda q, *args, **kw: actions.append(q) or {"route": "fallback"},
        )

        def ask(vote="history", **kw):
            return bot.ask({"text": QUERY, "help_vote": vote, **kw}, lambda: False)

        r = ask()
        assert r["route"] == "chat" and "suggested_guide" in r
        bot.talk(1, QUERY, r, {}, lambda: False)
        assert (
            not actions and r.get("acoustic_help") and r["evidence"] == "help.history"
        )
        assert (
            "Win+V" in r["text"] and "Виндоус" in r["voice_text"] and "action" not in r
        )
        assert not bot.history and "suggested_guide" not in r
        for kwargs in ({"vote": "launch"}, {"demo": True}, {"screen": {"width": 10}}):
            assert "suggested_guide" not in ask(**kwargs)
        bot.actions.task = object()
        assert "suggested_guide" not in ask()
        bot.actions.task = None
        bot.watching = True
        assert "suggested_guide" not in ask()
        bot.watching = False
        bot.inputs.clear()
        assert "suggested_guide" not in ask()
    finally:
        mem.close()


@pytest.mark.parametrize(
    ("topic", "text"),
    [
        ("layout", "как убрать второй язык с клавиатуры"),
        ("zoom", "как уменьшить размер файла"),
        ("link", "как в ворде вставить ссылку на сноску"),
        ("url", "чем поделиться адресом сайта с другим человеком"),
        ("desktop", "как перевернуть изображение на рабочем столе"),
        ("preview", "как в папке посмотреть сортировку файлов по имени"),
        ("mailarchive", "как выгрузить почту джимил в архив на флешку"),
        ("bold", "можно ли выделить текст жирно в блокноте"),
        ("mailsubject", "что лучше написать в заголовке письма"),
    ],
)
def test_first_voice_panel_errors_have_no_support(topic, text):
    card = next(c for c in read(TABLE) if c.key == topic)
    assert not supports(card, text)
