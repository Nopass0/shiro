"""A separate, inert event stream for the local suggestion policy.

Only stop can bypass the worker's ordered queue. A higher sequence number
invalidates queued commands and late replies without touching the planner id.
"""

from __future__ import annotations

import threading
import time
from pathlib import Path

from .initiative import ACTIVITIES, Initiative

BUSY = "Идеи временно недоступны. Попробуй ещё раз."
ERROR = "Не удалось сохранить оценку или результат. Проверь локальную память."


class InitiativeLink:
    def __init__(self, models: Path, folder: Path | None, *, clock=time.monotonic):
        path = folder / "initiative.json" if folder else None
        if path and (
            not path.is_absolute()
            or str(path).startswith(("//", "\\\\"))
            or folder.is_symlink()
            or path.is_symlink()
        ):
            path = None
        self.actor = Initiative(models, path=path, clock=clock)
        self._gate = threading.Lock()
        self._seq = 0
        self._issued = None

    def task(self, result, task):
        """Only the planner knows if there is a real unfinished local step."""
        if not self.actor.state()["enabled"]:
            return
        state = result.get("status")
        if state in {"confirm", "choose"} or result.get("forget"):
            self.actor.observe(outcome="pending")
        elif state in {"blocked", "login", "error", "unverified"}:
            self.actor.observe(outcome="blocked")
        elif state == "stopped":
            self.actor.observe(outcome="cancelled")
        else:
            self.actor.observe(unfinished=bool(task and task.paused))

    def _reply(self, seq, idea=None, error=None):
        state = self.actor.state()
        # The last card must never reappear on refresh or after a cancellation.
        state.pop("last")
        state["persistent"] = self.actor.path is not None
        state["tick_in"] = self.actor.next_tick()
        return {"seq": seq, "state": state, "idea": idea, "error": error}

    def request(self, obj, get_mood, *, human=None):
        """human is the existing live ask argument. It cannot come from this IPC command."""
        seq, op = obj.get("seq"), obj.get("op")
        if type(seq) is not int or not 0 < seq <= 2**64 - 1:
            return None
        with self._gate:
            if seq <= self._seq:
                return None
            self._seq = seq
            if op == "stop":
                self._issued = None
                self.actor.stop()
                return self._reply(seq)
            if op == "enable":
                if obj.get("enabled") is not True:
                    return self._reply(seq, error=BUSY)
                self.actor.enable(True)
                return self._reply(seq)
            if op == "state":
                return self._reply(seq)
            issued = self._issued
        # Never hold the sequence lock across affect inference or file I/O.
        idea = None
        try:
            enabled = self.actor.state()["enabled"]
            if op == "opinion":
                idea = self.actor.opinion(get_mood())
            elif op == "feedback" and obj.get("value") == "reset":
                if self.actor.state()["learned"]:
                    self.actor.feedback("reset")
            elif not enabled:
                pass
            elif op == "turn" and isinstance(human, str):
                self.actor.observe(human)
            elif op == "tick":
                idea = self.actor.tick(
                    get_mood(), idle_s=obj.get("idle_s"), busy=obj.get("busy", True)
                )
            elif op == "observe":
                activity, outcome = obj.get("activity"), obj.get("outcome")
                if activity not in ACTIVITIES or outcome not in ("success", "failure"):
                    raise ValueError
                self.actor.observe(activity=activity, outcome=outcome)
            elif op == "cancelled":
                self.actor.observe(outcome="cancelled")
            elif op == "feedback":
                value = obj.get("value")
                if value in ("like", "dislike"):
                    if (
                        type(obj.get("card")) is not int
                        or obj["card"] != issued
                        or not self.actor.state()["selected"]
                    ):
                        raise ValueError
                elif value not in ("undo", "later"):
                    raise ValueError
                self.actor.feedback(value)
            else:
                raise ValueError
        except (ValueError, TypeError, OverflowError):
            return self._reply(seq, error=BUSY)
        except OSError:
            return self._reply(seq, error=ERROR)
        with self._gate:
            if self._seq != seq:
                # A stop on the input thread overtook a slow snapshot or write.
                self.actor.stop()
                return None
            if idea:
                self._issued = seq if self.actor.state()["selected"] else None
            elif op in ("feedback", "turn", "cancelled"):
                self._issued = None
            return self._reply(seq, idea)
