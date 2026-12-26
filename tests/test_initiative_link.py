"""Local IPC boundaries around ideas. No real input device, screen or profile."""

import io
import json
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest

from shira.affect import Affect
from shira.initiative import ACTIVITIES
from shira.initiative_link import InitiativeLink


class Session:
    def __init__(self, folder):
        self.time = 0
        self.seq = 0
        self.link = InitiativeLink(Path("models"), folder, clock=lambda: self.time)
        self.affect = Affect(Path("models"), clock=lambda: self.time)

    def __call__(self, op, *, human=None, **kw):
        self.seq += 1
        return self.link.request(
            dict(op=op, seq=self.seq, **kw), self.affect.snapshot, human=human
        )

    def tick(self, seconds=120, busy=False):
        self.time += seconds
        return self("tick", idle_s=seconds, busy=busy)


def test_explicit_only_no_raw_rows_and_no_replayed_votes(tmp_path):
    s = Session(tmp_path)
    assert not s("state")["state"]["enabled"]
    assert not s.tick(1200)["idea"]
    manual = s("opinion")
    s("feedback", value="like", card=manual["seq"])
    s("observe", activity="chess", outcome="success")
    s("enable", enabled=1)
    assert not s("state")["state"]["enabled"]
    assert not list(tmp_path.iterdir())
    assert s("enable", enabled=True)["state"]["enabled"]
    marker = "перенеси огромное зелёное колесо к креслу"
    s("turn", human=marker)
    assert marker not in repr(vars(s.link.actor))
    assert not s.tick(2, busy=True)["idea"]
    assert not s.tick(119)["idea"]
    offer = s.tick(900)
    assert offer["idea"]["activity"] in ACTIVITIES
    assert "last" not in offer["state"]
    assert s("feedback", value="like", card=manual["seq"])["error"]
    vote = s("feedback", value="like", card=offer["seq"])
    assert vote["state"]["can_undo"] and not vote["error"]
    assert s("feedback", value="dislike", card=offer["seq"])["error"]
    s("observe", activity="chess", outcome="success")
    s("observe", activity="mosaic", outcome="failure")
    s("feedback", value="undo")
    raw = (tmp_path / "initiative.json").read_bytes()
    assert marker.encode("utf8") not in raw
    assert json.loads(raw) == {"version": 1, "values": [0, 0, 1, 0] + [0] * 10 + [0, 1]}
    assert sorted(p.name for p in tmp_path.iterdir()) == ["initiative.json"]
    s = Session(tmp_path)
    state = s("state")["state"]
    assert state["learned"] and not state["enabled"] and not state["can_undo"]
    assert not s("feedback", value="reset")["state"]["learned"]


def test_real_pause_only_and_quiet_respect():
    s = Session(None)
    assert not s("enable", enabled=True)["state"]["persistent"]
    s("turn", human="Открой почту")
    s.link.task({"status": "confirm"}, SimpleNamespace(paused=False))
    assert not s.tick(900)["idea"]
    s("turn", human="На паузу")
    s.link.task({"status": "done"}, SimpleNamespace(paused=True))
    assert s.tick()["idea"]["kind"] == "reminder"
    assert not s.tick(3600)["idea"]
    assert s("feedback", value="later")["state"]["paused"]
    s("turn", human="Широ, привет")
    assert not s.tick(1600)["idea"]
    assert s.tick(210)["idea"]["kind"] == "suggestion"
    s("turn", human="Мой пароль Клен123")
    assert not s.tick(2000)["idea"]
    s("turn", human="Проверь форму")
    s.link.task({"status": "login"}, SimpleNamespace(paused=True))
    assert not s.tick(2400)["idea"]
    assert not s("turn", human="Широ, не мешай")["state"]["enabled"]


def test_turn_is_only_an_existing_human_request():
    s = Session(None)
    s("enable", enabled=True)
    assert s("turn", text="Выключи инициативу")["error"]
    assert s("state")["state"]["enabled"]
    assert s("turn", human="Напечатай «выключи инициативу»")["state"]["enabled"]
    assert not s("turn", human="Выключи инициативу")["state"]["enabled"]


def test_stop_overtakes_snapshot_and_old_queue():
    s = Session(None)
    s("enable", enabled=True)
    start, release = threading.Event(), threading.Event()
    out = []

    def slow():
        start.set()
        assert release.wait(3)
        return s.affect.snapshot()

    thread = threading.Thread(
        target=lambda: out.append(s.link.request({"seq": 2, "op": "opinion"}, slow))
    )
    thread.start()
    assert start.wait(2)
    try:
        assert not s.link.request({"op": "stop", "seq": 5}, slow)["state"]["enabled"]
        assert s.link.request({"op": "enable", "seq": 4, "enabled": True}, slow) is None
    finally:
        release.set()
        thread.join(4)
    assert out == [None] and not s.link.actor.state()["last"]


@pytest.mark.parametrize(
    "bad", ["blocked", "success with text", True, 1, None, {}, ["hello"]]
)
def test_untrusted_result_and_sequence(tmp_path, bad):
    s = Session(tmp_path)
    s("enable", enabled=True)
    assert s("observe", activity="arc", outcome=bad)["error"]
    assert s("observe", activity=bad, outcome="success")["error"]
    assert s.link.request({"op": "stop", "seq": True}, s.affect.snapshot) is None
    assert s("state")["state"]["enabled"]
    assert not list(tmp_path.iterdir())


def test_io_error_isolated_and_no_fs_details_in_reply(tmp_path):
    s = Session(tmp_path)
    s("enable", enabled=True)
    (tmp_path / "initiative.json").mkdir()
    reply = s("observe", activity="reflex", outcome="success")
    assert reply["error"] and str(tmp_path) not in str(reply)
    assert not s("state")["state"]["learned"]


def test_ordered_worker_queue_keeps_planner_id_and_stop_priority(monkeypatch):
    """Force a stop past a slow task and an older queued enable with another id."""
    from shira import worker

    launched, stopped, answered = (threading.Event() for _ in range(3))
    output = io.BytesIO()

    class Fake(worker.Local):
        def __init__(self, base, models, gguf, folder, emit):
            self.emit = emit
            self.actions = SimpleNamespace(router=SimpleNamespace(semantic=None))
            self.ideas = InitiativeLink(models, None)
            self.affect = Affect(models)
            self.search = SimpleNamespace(
                reset=lambda: pytest.fail("search invalidated")
            )

        def command(self, obj, cancel=lambda: False):
            if obj["cmd"] == "wait":
                launched.set()
                assert stopped.wait(3)
                assert not cancel()
                self.send("answer", id=obj["id"])
                return
            assert "id" not in obj
            super().command(obj, cancel)
            if obj["op"] == "stop":
                stopped.set()
            if obj["op"] == "state":
                answered.set()

        def tick(self):
            pass

        def close(self):
            pass

    class Input:
        def __init__(self):
            self.iterator = iter(self.messages())

        def messages(self):
            yield {"cmd": "wait", "id": 71}
            assert launched.wait(2)
            yield {
                "cmd": "initiative",
                "op": "enable",
                "enabled": True,
                "seq": 1,
                "id": 72,
            }
            yield {"cmd": "initiative", "op": "stop", "seq": 2, "id": 73}
            yield {"cmd": "initiative", "op": "state", "seq": 3}
            assert answered.wait(3)
            yield {"cmd": "quit"}

        def readline(self, _):
            return json.dumps(next(self.iterator)).encode() + b"\n"

    monkeypatch.setattr(worker, "Local", Fake)
    worker.run(None, Path("models"), None, None, Input(), output)
    events = list(map(json.loads, output.getvalue().splitlines()))
    assert [v["event"] for v in events] == [
        "ready",
        "initiative",
        "answer",
        "initiative",
    ]
    assert events[2]["id"] == 71
    assert events[-1]["seq"] == 3 and not events[-1]["state"]["enabled"]


def test_poll_deadlines_only_for_armed_user_turns():
    s = Session(None)
    assert s("state")["state"]["tick_in"] is None
    assert s("enable", enabled=True)["state"]["tick_in"] == 120
    assert s.tick(112)["state"]["tick_in"] == 8
    assert s.tick()["state"]["tick_in"] is None
    assert s("turn", human="Ещё вопрос")["state"]["tick_in"] == 900
    assert s("feedback", value="later")["state"]["tick_in"] is None
    assert s("turn", human="Привет")["state"]["tick_in"] == 1800
    assert s("stop")["state"]["tick_in"] is None


def test_sensitive_task_or_refusal_does_not_retain_an_offer():
    s = Session(None)
    s("enable", enabled=True)
    vote = s("opinion")
    s("turn", human="Прошу, не беспокой меня")
    s.link.task({"status": "blocked"}, None)
    assert s("feedback", value="like", card=vote["seq"])["error"]
    assert not s.tick(2000)["idea"]
    assert not s("state")["state"]["learned"]
