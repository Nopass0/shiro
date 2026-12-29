"""One bounded local practice session. Independent cancellation from speech and chat."""

from __future__ import annotations

import threading
from collections import deque
from pathlib import Path

BUSY = "Предыдущий шаг ещё выполняется. Обнови состояние сеанса."
FAILED = (
    "Не удалось обработать сеанс. Проверь папку, доступ к файлам и параметры операции."
)


def _path(value):
    if (
        not isinstance(value, str)
        or not value
        or len(value) > 800
        or "\0" in value
        or not Path(value).is_absolute()
    ):
        raise ValueError("folder")
    return Path(value)


class DeskLink:
    def __init__(self, models, emit, meaning=None):
        self.meaning = meaning
        self.models = models
        self.emit = emit
        self.work = None
        self.policy = None
        self.office_values = None
        self.gate = threading.Condition()
        self.jobs = deque()
        self.running = False
        self.closed = False
        self.stop = threading.Event()
        self.thread = None

    def submit(self, packet):
        op = packet.get("op")
        seq = packet.get("seq")
        if type(seq) is not int or not 0 < seq < 2**64 or not isinstance(op, str):
            raise ValueError("deskwork")
        with self.gate:
            if self.closed:
                return
            if op == "cancel":
                self.stop.set()
                self.stop = threading.Event()
                self.jobs.clear()
            elif self.jobs:
                self.emit({"event": "deskwork", "seq": seq, "error": BUSY})
                return
            self.jobs.append((packet, self.stop))
            if self.thread is None:
                self.thread = threading.Thread(
                    target=self._run, name="office-practice", daemon=True
                )
                self.thread.start()
            self.gate.notify()

    def _run(self):
        while True:
            with self.gate:
                self.gate.wait_for(lambda: self.closed or self.jobs)
                if self.closed:
                    return
                obj, flag = self.jobs.popleft()
                self.running = True
            result = self.request(obj, flag.is_set)
            with self.gate:
                self.running = False
            if not flag.is_set():
                self.emit(result)
            del obj, flag, result

    def request(self, obj, cancel=lambda: False):
        msg = {"event": "deskwork", "seq": obj["seq"], "error": None}
        try:
            result = self._request(obj, cancel)
        except Exception:  # noqa: BLE001 -- never surface generated data or paths in errors
            result = {"error": FAILED}
        return {**msg, **result}

    def _request(self, obj, cancel):
        from .deskwork import Deskwork, scenarios
        from .work_policy import WorkPolicy

        op = obj["op"]
        if op == "office_plan":
            from .office_request import Clarify, load, plan

            if (
                self.work is not None
                or cancel()
                or set(obj) != {"cmd", "seq", "op", "seed", "text"}
                or obj["cmd"] != "deskwork"
            ):
                raise ValueError("office_plan")
            if self.office_values is None:
                self.office_values = load(self.models)
            try:
                target = plan(obj["text"], obj["seed"], self.office_values)
            except Clarify as question:
                return {"error": str(question)}
            if cancel():
                raise ValueError("cancel")
            return {"office_plan": target}
        if op == "scenarios":
            return {"scenarios": scenarios()}
        if op == "close":
            self.work = None
            if self.policy:
                self.policy.reset()
            return {"session": None}
        if op == "cancel" and self.work is None:
            return {"session": None}
        if op in ("create", "open"):
            if self.work is not None:
                return {"error": "Сначала закрой текущий сеанс."}
            if op == "create":
                self.work = Deskwork.create(
                    _path(obj["root"]), obj["scenario"], obj["seed"], obj["rows"]
                )
            else:
                self.work = Deskwork.open(_path(obj["path"]))
            view = self.work.observe()
        elif self.work is None:
            return {"error": "Выбери папку задания."}
        elif op == "step":
            rev = obj["revision"]
            if type(rev) is not int or rev < 0:
                raise ValueError("revision")
            view = self.work.step(obj["candidate"], cancel, revision=rev)
        elif op == "check":
            return {"check": self.work.check()}
        elif op == "preview":
            return {"preview": self.work.preview(obj["path"])}
        elif op == "cancel":
            view = self.work.observe()
            if view["status"] == "active":
                view = self.work.pause()
        elif op in ("pause", "resume", "observe"):
            view = getattr(self.work, op)()
        else:
            raise ValueError("operation")
        if cancel() and view["status"] == "active":
            view = self.work.pause()
        view["path"] = str(self.work.path)
        view["suggest"] = None
        if view["status"] == "active" and not cancel():
            try:
                if self.policy is None:
                    self.policy = WorkPolicy(self.models / "desk.npz")
                    extra = self.models / "work_meaning.npz"
                    if self.meaning is not None and extra.is_file():
                        from .work_meaning import WorkMeaning

                        transfer = self.models / "work_transfer.onnx"
                        if transfer.is_file():
                            from .work_transfer import WorkTransfer

                            try:
                                self.policy = WorkTransfer(
                                    self.policy, transfer, self.meaning
                                )
                            except Exception:  # noqa: BLE001 - fall back on incompatible optional ONNX graphs
                                self.policy = WorkMeaning(
                                    self.policy, extra, self.meaning
                                )
                        else:
                            self.policy = WorkMeaning(self.policy, extra, self.meaning)
                view["suggest"] = self.policy.suggest(view)
            except (OSError, ValueError, KeyError, IndexError):
                # Manual practice remains available without the optional ranker.
                self.policy = None
        return {"session": view}

    def close(self):
        with self.gate:
            self.closed = True
            self.stop.set()
            self.jobs.clear()
            self.gate.notify_all()
        if self.thread is not None:
            self.thread.join(timeout=3)
