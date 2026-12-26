"""Public office practice API. State is a cursor, not a transcript or answer key."""

from __future__ import annotations

import copy
import json
import re
import threading

from . import engine, menu
from .folder import LOCK, STATE, Folder, WorkspaceError, digest
from .grade import INPUT_ERRORS, grade
from .materials import inputs, records
from .preview import denied, preview
from .reference import expected
from .spec import OUT, make_brief

_ACTIVE = "active"
_PAUSED = "paused"
_DONE = "done"
_VERSION = 1


def _bytes(state):
    return json.dumps(
        state,
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
        allow_nan=False,
    ).encode("utf-8")


def _stopped(cancel):
    if cancel is None:
        return False
    if callable(cancel):
        return bool(cancel())
    if hasattr(cancel, "is_set"):
        return bool(cancel.is_set())
    return bool(cancel)


def _cursor(b):
    return {
        "format": _VERSION,
        "scenario": b.scenario.id,
        "seed": b.seed,
        "rows": b.rows,
        **({"wording": b.wording} if b.wording else {}),
        "revision": 0,
        "steps": 0,
        "status": _ACTIVE,
        "app": "files",
        "selected": {},
        "modify": False,
        "owned": {},
    }


def _validate(state, b, labels):
    if (
        set(state) != set(_cursor(b))
        or state["format"] != _VERSION
        or type(state["selected"]) is not dict
        or type(state["modify"]) is not bool
        or state["status"] not in (_ACTIVE, _PAUSED, _DONE)
        or state["app"] not in {row[0] for row in menu.FLOW.values()}
        or type(state["owned"]) is not dict
        or not all(
            type(state[k]) is int and 0 <= state[k] < 2**31
            for k in ("steps", "revision")
        )
    ):
        raise WorkspaceError("Неверное состояние сеанса.")
    selected = state["selected"]
    if set(selected) - set(menu.FLOW) or menu.remaining(selected, None) != selected:
        raise WorkspaceError("Нарушены зависимости между этапами.")
    for key, value in selected.items():
        if not isinstance(value, str) or value not in labels.get(key, {"": ""}):
            raise WorkspaceError("Неизвестный параметр этапа.")
    if (_DONE == state["status"]) != ("verify" in selected):
        raise WorkspaceError("Некорректный статус проверки.")
    allowed = {b.work, *OUT.values()}
    for name, checksum in state["owned"].items():
        if (
            name not in allowed
            or not isinstance(checksum, str)
            or not re.fullmatch("[a-f0-9]{64}", checksum)
        ):
            raise WorkspaceError("Путь результата вне сеанса.")


class Deskwork:
    """User-selected parent directory, synthetic files, one explicit action per step."""

    def __init__(self, folder, b, material, source, state):
        self._folder = folder
        self._brief = b
        self._material = material
        self._checksum = {name: digest(payload) for name, payload in source.items()}
        self._state = state
        self._stamp = digest(_bytes(state))
        self._values = {}
        self._labels = menu.options(b)
        self._mutex = threading.RLock()
        self._verdict = None
        self._message = (
            "Откройте учебное задание. Все файлы и черновики останутся в этой папке."
        )
        self._reference = None

    @property
    def path(self):
        return self._folder.path

    @classmethod
    def create(cls, root, scenario=0, seed=1, rows=240, *, wording=0):
        b = make_brief(scenario, seed, rows, wording=wording)
        material = records(b)
        source = inputs(b, material)
        state = _cursor(b)
        folder = Folder.new(root, b.code)
        folder.configure([*source, b.work, *OUT.values()], new=True)
        for file, payload in source.items():
            folder.write(file, payload)
        folder.write(LOCK, b"1")
        folder.write(STATE, _bytes(state))
        return cls(folder, b, material, source, state)

    @classmethod
    def open(cls, path):
        folder = Folder(path)
        with folder.lock():
            try:
                raw = folder.read(STATE)
                if len(raw) > 32000:
                    raise WorkspaceError("Недопустимый размер состояния.")
                state = json.loads(raw)
                b = make_brief(
                    state["scenario"],
                    state["seed"],
                    state["rows"],
                    wording=state.get("wording", 0),
                )
                if (
                    not folder.path.name.startswith("ShiroDesk-" + b.code + "-")
                    or _bytes(state) != raw
                ):
                    raise WorkspaceError("Неизвестный формат состояния.")
                _validate(state, b, menu.options(b))
                material = records(b)
                source = inputs(b, material)
                folder.configure([*source, b.work, *OUT.values()])
                session = cls(folder, b, material, source, state)
                for name in source:
                    session._source(name)
                session._restore()
                return session
            except INPUT_ERRORS as e:
                raise WorkspaceError(
                    "Не удалось открыть сеанс. Проверьте папку и исходные файлы."
                ) from e

    def _restore(self):
        # Recompute only from generated inputs. Never display values from a cursor.
        files = {}
        selected = self._state["selected"]
        for stage in menu.FLOW:
            if stage in selected and stage != "verify":
                entry = engine.apply(
                    stage,
                    selected[stage],
                    self._brief,
                    selected,
                    self._values,
                    self._source,
                    files.__getitem__,
                )
                self._values[stage] = entry.value
                if entry.output:
                    files[entry.output[0]] = entry.output[1]
        for name, payload in files.items():
            if self._state["owned"].get(name) != digest(payload):
                raise WorkspaceError(
                    "Сохранённый результат не соответствует выбранным действиям."
                )
        self._message = {
            _ACTIVE: "Работа продолжена с последнего сохранённого шага.",
            _PAUSED: "Работа приостановлена. Продолжить можно по команде.",
            _DONE: "Сеанс завершён. Результаты можно проверить повторно.",
        }[self._state["status"]]

    def _source(self, name):
        return self._folder.read(name, self._checksum[name])

    def _output(self, name):
        return self._folder.read(name, self._state["owned"][name])

    def _visible(self):
        result = dict.fromkeys(self._checksum, "input")
        selected = self._state["selected"]
        if "extract" in selected:
            result[self._brief.work] = "work"
        for stage, key in (
            ("register", "book"),
            ("exceptions", "csv"),
            ("proof", "proof"),
            ("memo", "document"),
            ("receiver", "draft"),
        ):
            if stage in selected:
                result[OUT[key]] = "draft" if key == "draft" else "result"
        return result

    def _files(self):
        result = []
        for name, role in self._visible().items():
            try:
                size = self._folder.size(name)
                available = True
            except (OSError, WorkspaceError):
                size = 0
                available = False
            result.append(
                {
                    "path": name,
                    "name": name.split("/")[-1],
                    "kind": name.rsplit(".", 1)[-1],
                    "role": role,
                    "size": size,
                    "available": available,
                }
            )
        return result

    def preview(self, path):
        with self._mutex:
            try:
                if not isinstance(path, str) or path not in self._visible():
                    return denied()
                payload = (
                    self._source(path) if path in self._checksum else self._output(path)
                )
                return preview(path, payload, self._source, self._folder)
            except INPUT_ERRORS:
                return denied()

    def observe(self):
        with self._mutex:
            return self._view()

    def _view(self, ok=True, message=None):
        st = self._state
        visible = copy.deepcopy(engine.facts(self._values))
        if self._verdict:
            visible["review"] = copy.deepcopy(self._verdict)
        text = message or self._message
        return menu.observe(
            self._brief,
            st["selected"],
            self._labels,
            ok=ok,
            status=st["status"],
            app=st["app"],
            message=text,
            speech=text,
            revision=st["revision"],
            steps=st["steps"],
            modify=st["modify"],
            facts=visible,
            files=self._files(),
        )

    def check(self):
        """Check on-disk artifacts each time, even after a successful prior review."""
        with self._mutex:
            if self._reference is None:
                self._reference = expected(self._brief, self._material)
            return grade(self._folder, self._checksum, self._brief, self._reference)

    def _persist(self, state, message, output=None):
        state["revision"] += 1
        change = None
        if output:
            name, data = output
            change = (name, data, self._state["owned"].get(name))
            state["owned"][name] = digest(data)
        raw = _bytes(state)
        self._folder.commit(raw, self._stamp, change)
        self._state = state
        self._stamp = digest(raw)
        self._message = message

    def _current(self):
        return digest(self._folder.read(STATE)) == self._stamp

    def _pause(self, interrupted):
        state = copy.deepcopy(self._state)
        state["status"] = _PAUSED
        self._persist(
            state, "Работа приостановлена. Следующее действие не выполнялось."
        )
        return self._view(not interrupted)

    def pause(self):
        return self._control(_PAUSED)

    def resume(self):
        return self._control(_ACTIVE)

    def _control(self, mode):
        with self._mutex:
            try:
                with self._folder.lock():
                    if not self._current():
                        return self._view(
                            False, "Сеанс уже изменён. Откройте его заново."
                        )
                    if self._state["status"] == mode:
                        return self._view()
                    if self._state["status"] == _DONE:
                        return self._view(
                            False, "Работа завершена. Можно повторно проверить файлы."
                        )
                    if mode == _PAUSED:
                        return self._pause(False)
                    state = copy.deepcopy(self._state)
                    state["status"] = _ACTIVE
                    self._persist(state, "Можно продолжать с сохранённого шага.")
                    return self._view()
            except INPUT_ERRORS:
                return self._view(False, "Не удалось сохранить состояние сеанса.")

    def step(self, id, cancel=None, *, revision=None):
        """Only visible IDs can run. Cancellation before commit leaves outputs intact."""
        with self._mutex:
            try:
                with self._folder.lock():
                    if not self._current() or (
                        revision is not None and revision != self._state["revision"]
                    ):
                        return self._view(
                            False, "Список действий устарел. Обновите сеанс."
                        )
                    if self._state["status"] != _ACTIVE:
                        return self._view(False, "Сеанс сейчас не принимает шаги.")
                    if _stopped(cancel):
                        return self._pause(True)
                    return self._act(id, cancel)
            except INPUT_ERRORS:
                return self._view(
                    False,
                    "Шаг не сохранён. Проверьте целостность файлов и доступность папки.",
                )

    def _act(self, ident, cancel):
        state = copy.deepcopy(self._state)
        selected = state["selected"]
        options = menu.choices(
            selected,
            self._labels,
            self._brief.code + "/" + str(state["revision"]),
            state["modify"],
        )
        if type(ident) is not str or not any(c["id"] == ident for c in options):
            return self._view(False, "Выберите одно из доступных действий.")
        app, stage, *extra = ident.split(".")
        option = extra[0] if extra else ""
        state["steps"] += 1
        state["app"] = app
        output = None
        verdict = None
        values = self._values.copy()
        ok = True
        if stage in ("reconsider", "back"):
            state["modify"] = stage == "reconsider"
            message = (
                "Выберите решение для пересмотра."
                if state["modify"]
                else "Продолжаю без изменения условий."
            )
        elif stage == "change":
            kept = menu.remaining(selected, option)
            state["selected"] = kept
            state["modify"] = False
            values = {k: v for k, v in values.items() if k in kept}
            if option == "package":
                # The same .eml serves both the compose and the attachment step.
                output = engine.apply(
                    "receiver",
                    kept["receiver"],
                    self._brief,
                    kept,
                    values,
                    self._source,
                    self._output,
                ).output
            message = "Выберите новый вариант. Зависимые документы нужно обновить."
        elif stage == "verify":
            verdict = self.check()
            message = verdict["speech"]
            ok = verdict["ok"]
            if ok:
                selected[stage] = ""
                state["status"] = _DONE
        else:
            result = engine.apply(
                stage, option, self._brief, selected, values, self._source, self._output
            )
            selected[stage] = option
            values[stage] = result.value
            output = result.output
            message = result.message
        if _stopped(cancel):
            return self._pause(True)
        self._persist(state, message, output)
        self._values = values
        self._verdict = verdict
        return self._view(ok)
