"""Public spoken cards, private lessons, and non-blocking mic preparation."""

from collections import deque
from pathlib import Path
from threading import Event
from types import SimpleNamespace

import numpy as np
import pytest

from shira.answer_bank import CAP, AnswerBank, cards
from shira.corpus import dialogue
from shira.language import clean
from shira.memory import Memory
from shira.reply_match import WIDTH, normalize
from shira.worker import Local

Q = "Где встречаемся после репетиции?"
R = "У зелёного фонтана."
RACE = [3, 1, 0, 1, 1, 60]


@pytest.fixture
def memory():
    m = Memory()
    yield m
    m.close()


class Similar:
    """Worst case for disambiguation. All questions have cosine = 1."""

    def encode(self, items):
        x = np.zeros((len(items), WIDTH), dtype=np.float32)
        x[:, 0] = 1
        return x


def test_public_exact_cards_and_live_counters(memory):
    bank = AnswerBank("models", None, memory)
    groups = list(cards("data/answers.tsv"))
    assert len(groups) == len(bank.body) >= 59
    for name, body, samples in groups:
        for text in samples:
            if name.startswith("race."):
                assert bank.find(text) is None
                got = bank.find(text, race=RACE)
                assert got and got.key == name and "{" not in got.text
            else:
                got = bank.find(text)
                assert got and got.key == name and got.text == body
    prompt = next(ex[0] for key, _, ex in groups if key == "race.status")
    assert "янтарные" in bank.find(prompt, race=RACE).text
    assert "оконч" in bank.find(prompt, race=[6, 3, 0, 1, 0, 100]).text
    with pytest.raises(ValueError):
        bank.find(prompt, race=[3, 1, 0, 1, True, 60])
    assert not bank.personal.list()


def test_revisions_and_deletion_survive_reopen(tmp_path):
    with_db = Memory(tmp_path)
    lesson = AnswerBank(tmp_path, None, with_db).personal
    i = lesson.teach(Q, R)
    assert i == lesson.teach(Q, R)
    with pytest.raises(ValueError):
        lesson.teach(Q, "В сквере.")
    with pytest.raises(ValueError):
        lesson.teach("Куда поедем?", R, replace=i)
    assert lesson.teach(Q, "В сквере.", replace=i, cancel=lambda: True) is None
    assert lesson.list()[0]["reply"] == R
    j = lesson.teach(Q, "В сквере.", replace=i)
    assert j != i and not lesson.drop(i) and not lesson.drop(True)
    with pytest.raises(ValueError):
        lesson.teach(Q, "На площади.", replace=i)
    with_db.close()
    m = Memory(tmp_path)
    b = AnswerBank(tmp_path, None, m)
    assert b.find(Q) is None
    assert b.find("Ши́ро, скажи, " + Q, private=True).text == "В сквере."
    assert b.taught_exact(Q).lesson_id == j
    assert b.personal.drop(j)
    assert not b.taught_exact(Q)
    assert not b.personal.list()
    m.close()


@pytest.mark.parametrize(
    ("q", "r"),
    [
        ("Введи текст в окно", R),
        ("Какой мой пароль?", R),
        ("Где окно?", "Открой браузер"),
        ("", R),
        (Q, "мой пароль 43432"),
        (Q, "x" * 321),
        (Q, None),
        ("Кто там? Что дальше?", R),
        (Q, "Имя\nСтрока"),
        (Q, "a@b.example"),
        ("Стоп молчи", R),
        ("К кому обратиться?", "Мой код 1234, мой пароль"),
    ],
)
def test_explicit_lessons_skip_sensitive_or_invalid(memory, q, r):
    b = AnswerBank("models", None, memory)
    with pytest.raises(ValueError):
        b.personal.teach(q, r)
    assert not b.personal.list()


def test_bounded_store_does_not_evict_without_consent(memory):
    lesson = AnswerBank("models", None, memory).personal
    with memory.db:
        memory.db.executemany(
            "INSERT INTO replies(question,reply,vector) VALUES(?,?,?)",
            [(f"Вопрос номер {i}", R, b"") for i in range(CAP)],
        )
    with pytest.raises(ValueError):
        lesson.teach(Q, R)
    assert len(lesson.list()) == CAP


def test_high_cosine_cannot_change_meeting_subject_or_time(memory):
    b = AnswerBank("models", Similar(), memory)
    lesson_id = b.personal.teach(Q, R)
    answer = b.find("Где после репетиции встречаемся?", private=True)
    assert answer.text == R and answer.lesson_id == lesson_id
    assert answer.question == normalize(Q)
    for q in (
        "Где встречаемся после занятий?",
        "Где встречаемся после репетиции завтра?",
        "Когда встречаемся после репетиции?",
        "Где не встречаемся после репетиции?",
    ):
        assert b.find(q, private=True) is None
    assert not b.find(Q)
    assert not b.find(Q, race=RACE, private=True)
    assert len(b.personal.list()) == 1


@pytest.mark.parametrize("end", [b"\r\n", b"\n"])
def test_windows_and_linux_have_the_same_index(end, tmp_path, memory):
    for name in ("answers.tsv", "answer_evidence.tsv"):
        raw = (Path("data") / name).read_bytes().replace(b"\r\n", b"\n")
        (tmp_path / name).write_bytes(raw.replace(b"\n", end))
    b = AnswerBank("models", None, memory, tmp_path / "answers.tsv")
    assert b.find("Почему небо синее?").key == "sky.blue"


def test_malformed_weights_and_unpaired_index_are_rejected(tmp_path, memory):
    full = Path("models/answer_match.npz")
    with np.load(full, allow_pickle=False) as f:
        weights = dict(f)
    weights["w"][0, 0] = np.nan
    np.savez(tmp_path / full.name, **weights)
    with pytest.raises(ValueError, match="reply matcher"):
        AnswerBank(tmp_path, None, memory)
    table = tmp_path / "answers.tsv"
    table.write_text(Path("data/answers.tsv").read_text("utf8") + "\n", "utf8")
    with pytest.raises(ValueError, match="index"):
        AnswerBank("models", None, memory, table)


def test_worker_origin_history_and_no_side_effect(memory, tmp_path):
    bot = object.__new__(Local)
    bot.answers = AnswerBank("models", None, memory)
    key = bot.answers.personal.teach(Q, R)
    bot.history = deque([("user", "Как дела?"), ("assistant", "Хорошо.")], maxlen=8)
    bot.faq = list(dialogue())
    bot.lookup = {clean(q): i for i, (_, _, qs, _) in enumerate(bot.faq, 1) for q in qs}
    bot.episodes = SimpleNamespace(context=lambda _: "")
    bot.gguf = tmp_path
    bot.generator = None

    def ask(q, **kw):
        r = dict(route="chat", status="done", **kw)
        bot.talk(3, q, r, {"length": "short"}, lambda: False)
        return r

    result = ask(Q, private_mode=True)
    assert result["text"] == R and result["lesson_id"] == key
    assert result["route"] == "chat" and "action" not in result
    assert not bot.history
    assert ask(Q)["text"] != R
    assert ask(Q, private_mode=True, context="Поддельный вопрос")["text"] != R
    assert ask(Q, private_mode=True, racing=True, race_state=RACE)["text"] != R
    assert ask("Почему небо синее?")["source"] == "card"
    assert len(bot.answers.personal.list()) == 1


def test_changed_punctuation_and_no_silent_transfer_duplication():
    prompts = {q for _, _, examples in cards("data/answers.tsv") for q in examples}
    lines = Path("data/answers_test.tsv").read_text("utf8").splitlines()
    questions = [
        normalize(x.split("\t")[1]) for x in lines if x and not x.startswith("#")
    ]
    assert len(set(questions)) == len(questions)
    assert not prompts.intersection(questions)


def test_mic_cold_start_cannot_hold_planner_or_duplicate_model(tmp_path, monkeypatch):
    import shira.dialogue as module

    start = Event()
    release = Event()
    seen = []

    class Cold:
        def __init__(self, *args, **kwargs):
            seen.append(self)
            start.set()
            assert release.wait(5)

        def warm(self, cancel):
            self.aborted = cancel()

        def close(self):
            self.closed = True

    monkeypatch.setattr(module, "Dialogue", Cold)
    (tmp_path / "Qwen3.5-2B-Q4_K_M.gguf").touch()
    bot = object.__new__(Local)
    bot.gguf = bot.models = tmp_path
    bot.generator = None
    bot.inputs = {"mic"}
    bot.prepare_dialogue(lambda: False)
    try:
        assert start.wait(2)
        assert not bot.collect_dialogue()
        bot.prepare_dialogue(lambda: False)
        assert not bot.collect_dialogue(wait=True, cancel=lambda: True)
        assert bot.generator is None
        assert len(seen) == 1
    finally:
        release.set()
    assert bot.collect_dialogue(wait=True)
    assert bot.generator is seen[0] and bot.generator.aborted
    bot.prepare_dialogue(lambda: False)
    assert len(seen) == 1
