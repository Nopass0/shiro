import pytest

from shira.early_input import Hearing
from shira.worker import dialogue_policy

START = "почему на улице вечером холодно"
ASK = {"cmd": "ask", "speech_turn": 87, "speech_generation": 33}


class Sink:
    def __init__(self):
        self.text = None
        self.calls = 0
        self.before = lambda: None

    def discard_heard(self):
        self.text = None

    def hear(self, text, abort):
        self.calls += 1
        self.before()
        if abort():
            return 0
        self.text = text
        return 7


def pending():
    q = Hearing()
    assert q.offer(33, 87, START)
    return q


@pytest.mark.parametrize("turn", [False, None, 0, -1, 2**64, 0.7, "33"])
def test_identifiers_are_bounded(turn):
    assert not Hearing().offer(turn, 87, START)
    assert not Hearing().offer(33, turn, START)


@pytest.mark.parametrize(
    "text", [False, None, "", "найди строку", "а" * 188, START + "!", START + "123"]
)
def test_no_arbitrary_input(text):
    assert not Hearing().offer(33, 87, text)


@pytest.mark.parametrize(
    "other",
    [
        {},
        {"demo": True},
        {"screen": {}},
        {"cmd": "notes"},
        {"cmd": "excerpt"},
        {"speech_turn": 88},
        {"speech_generation": 34},
    ],
)
def test_permitted_only_for_one_turn(other):
    q = pending()
    engine = Sink()
    q.run(engine, lambda: False)
    assert engine.text == START
    q.begin(engine, {**ASK, **other})
    assert engine.text == (None if other else START)
    q.begin(engine, ASK)
    assert engine.text is None


def test_cancel_before_during_after_or_timeout(monkeypatch):
    engine = Sink()
    q = pending()
    q.invalidate()
    q.run(engine, lambda: False)
    assert engine.calls == 0
    q = pending()
    engine.before = q.invalidate
    q.run(engine, lambda: False)
    assert engine.calls == 1 and engine.text is None
    engine.before = lambda: None
    q = pending()
    q.run(engine, lambda: False)
    q.invalidate()
    q.drop_old(engine)
    assert engine.text is None
    t = 30
    monkeypatch.setattr("shira.early_input.time.monotonic", lambda: t)
    q = pending()
    q.run(engine, lambda: False)
    assert engine.text == START
    t += 5
    q.drop_old(engine)
    assert engine.text is None


def test_newer_jobs_always_take_precedence():
    q = pending()
    engine = Sink()
    q.run(engine, lambda: True)
    assert not engine.calls
    q = pending()
    assert q.offer(33, 88, "почему на улице вечером тепло")
    q.run(engine, lambda: False)
    assert engine.calls == 1 and engine.text.endswith("тепло")
    q.begin(engine, ASK)
    assert engine.text is None


def test_policy_only_accepts_fixed_lab_modes(monkeypatch):
    monkeypatch.delenv("SHIRO_TEXT", raising=False)
    assert dialogue_policy() is None
    for key, value in [
        ("draft", True),
        ("single", False),
        ("..", None),
        ("model", None),
    ]:
        monkeypatch.setenv("SHIRO_TEXT", key)
        assert dialogue_policy() is value
