"""Local planner I/O. A generation may be cancelled from the input thread.
The neural conversation model can return text and speech only.
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import queue
import re
import sys
import threading
import time
from pathlib import Path

from .actions import Actions
from .affect import Affect
from .corpus import dialogue
from .events import listen_for
from .language import clean
from .memory import Memory, sensitive
from .vocal import vocal_request


def answer(body, route="chat", **kw):
    return dict(route=route, text=body, status="done", **kw)


class Local:
    def __init__(self, base, models, gguf, folder, emit):
        self.emit = emit
        self.memory = Memory(folder)
        self.actions = Actions(models, base, self.memory)
        self.affect = Affect(
            models, path=(folder / "preferences.json") if folder else None
        )
        self.folder = folder
        self.models, self.gguf = models, gguf
        self.history = collections.deque(maxlen=8)
        self.faq = list(dialogue())
        self.lookup = {
            clean(q): j for j, (_, _, qs, _) in enumerate(self.faq, 1) for q in qs
        }
        self.generator = None
        self.recordings = {
            clean(t): k
            for k, t in json.loads(
                Path("assets/voice/lines.json").read_text("utf8")
            ).items()
        }
        self.observations = collections.deque(maxlen=14)
        self.inputs = set()
        self.watch = None
        self.watching = False
        self.touched = time.monotonic()
        self.serial = 0
        self.notes_request = ""
        self.forget = None

    def send(self, event, **data):
        self.emit(dict(event=event, **data))

    def tick(self):
        now = time.monotonic()
        if self.generator is not None and now - self.touched > 90:
            self.generator.close()
            self.generator = None
            self.memory.shrink()
        self.send("mood", mood=self.affect.tick())

    def feedback(self, name):
        state = self.affect.feedback(name)
        self.send("mood", mood=state)

    def ambient(self, e):
        if e.get("source") not in self.inputs:
            return
        self.send("mood", mood=self.affect.ingest(sound=e))
        if e.get("silent") or e.get("confidence", 0) < 0.20:
            return
        self.observations.append((time.monotonic(), e))
        if self.watch and e["code"] in self.watch and e["confidence"] >= 0.38:
            self.watch = None
            self.send(
                "alert", text="Похоже, слышу " + e["label"] + ".", stop=self.watching
            )

    def observation(self, q):
        if re.fullmatch(
            r"(?:широ )?(?:что (?:сейчас )?(?:ты )?(?:слышишь|слышно|слышала)(?: сейчас)?|что за звук|какие звуки (?:ты )?слышишь)",
            q,
        ):
            if not self.inputs:
                return answer(
                    "Включи микрофон или звук Windows, чтобы я могла послушать.",
                    "sound",
                )
            recent = list(
                dict.fromkeys(
                    e["label"]
                    for t, e in reversed(self.observations)
                    if time.monotonic() - t < 12
                )
            )[:4]
            return answer(
                "За последние секунды я различила " + ", ".join(recent) + "."
                if recent
                else "Знакомых звуков пока не различаю.",
                "sound",
            )
        if q in {"хватит слушать звуки", "отмени ожидание звука"}:
            self.watch = None
            self.send("watch", text="")
            return answer("Больше не жду сигнала.", "sound")
        if re.search(
            r"^(?:широ )?(скажи|сообщи|остановись|напомни|дай знать|прервись) (?:мне )?(?:когда|если) ",
            q,
        ):
            matches = listen_for(q)
            if not self.inputs:
                return answer("Сначала включи нужный источник звука.", "sound")
            if not matches:
                return answer(
                    "Какой звук ждать? Например, звонок, стук или лай.", "sound"
                )
            self.watch = matches
            self.watching = "остановись" in q or "прервись" in q
            self.send("watch", text=q)
            return answer("Слушаю. Среагирую один раз.", "sound")

    def talk(self, serial, request, r, state, cancel):
        context = r.pop("context", "")
        idx = r.pop("faq", 0)
        confidence = r.pop("faq_conf", 0.0)
        q = clean(request)
        exact = self.lookup.get(q) or self.lookup.get(q.removeprefix("широ "))
        if exact or (
            0 < idx <= len(self.faq)
            and confidence > 0.94
            and len(q.split()) <= 7
            and not context
        ):
            idx = exact or idx
            r.update(text=self.faq[idx - 1][3], source="faq")
            return
        if self.generator is None:
            if not any(self.gguf.glob("*.gguf")):
                r["text"] = (
                    "Для свободного разговора нужен локальный языковой модуль. Команды и заметки доступны."
                )
                r["status"] = "unavailable"
                return
            from .dialogue import Dialogue

            self.generator = Dialogue(self.gguf, self.models, threads=3, backend="auto")
        if cancel():
            return
        limit = {"long": 248, "short": 79}.get(state["length"], 142)
        spoken = 0
        prev = 0

        def stream(s):
            nonlocal spoken, prev
            if cancel() or not s:
                return
            if len(s) > prev:
                self.send("stream", id=serial, text=s)
                prev = len(s)
            for p in re.finditer(r"[.!?…](?:\s|$)", s[spoken:]):
                end = spoken + p.end()
                if end - spoken >= 29 and end < len(s):
                    piece = s[spoken:end]
                    self.send("speech", id=serial, text=piece, last=False)
                    spoken = end
                    break

        if state.get("persona") == "playful" and state["style"] == "bright":
            request = "Ответь с лёгкой улыбкой. " + request
        elif state.get("persona") == "serious":
            request = "Ответь строго по делу. " + request
        result = self.generator.generate(
            request,
            context=context,
            history=list(self.history),
            length=limit,
            passes=2,
            min_conf=0.52,
            cancel=cancel,
            on_text=stream,
        )
        trace = self.generator.trace
        if cancel():
            return
        r.update(
            text=result or "Не получилось сформулировать ответ. Уточни вопрос.",
            source="model",
            stats=trace,
        )
        if spoken and result[spoken:].strip():
            self.send("speech", id=serial, text=result[spoken:], last=True)
        if result and not sensitive(result):
            self.history.extend([("user", request), ("assistant", result)])

    def ask(self, obj, cancel):
        q = obj["text"]
        if not isinstance(q, str) or not 1 <= len(q) <= 4096:
            raise ValueError("request length")
        if (
            clean(q) in ("продолжи", "продолжай", "возобнови")
            and self.actions.task is None
            and not self.history
        ):
            return answer(
                "Сейчас нет приостановленной задачи. Скажи, что сделать.", "ask"
            )
        kind, val = vocal_request(q)
        if kind == "cue":
            self.actions.cancel()
            return answer(val[1], "voice", recording=val[0], voice_only=True)
        if kind == "style":
            self.affect.feedback(val)
            self.actions.cancel()
            return answer(
                {
                    "serious": "Хорошо, буду серьёзнее.",
                    "playful": "Ладно, добавим немного озорства!",
                    "auto": "Вернулась к обычной манере.",
                }.get(val, "Хорошо, учту."),
                "voice",
            )
        sounds = self.observation(clean(q))
        if sounds is not None:
            self.actions.cancel()
            return sounds
        return self.actions.begin(
            q,
            obj.get("screen"),
            demo=bool(obj.get("demo")),
            provider=obj.get("provider", "outlook"),
            cancel=cancel,
        )

    def command(self, obj, cancel=lambda: False):
        start = time.perf_counter()
        op = obj["cmd"]
        if op == "feedback":
            return self.feedback(obj["value"])
        if op == "notes":
            return self.send(
                "notes",
                notes=self.memory.notes(obj.get("query", ""), 100),
                skills=self.memory.skills(),
                stats=self.memory.stats(),
                persistent=self.folder is not None,
            )
        if op == "ambient":
            return self.ambient(obj["sound"])
        if op == "inputs":
            self.inputs = {
                k
                for k, v in (("mic", obj.get("mic")), ("desktop", obj.get("system")))
                if v
            }
            self.watch = None
            self.observations.clear()
            return
        if op == "cancel":
            self.actions.cancel()
            self.watch = None
            self.forget = None
            self.send("mood", mood=self.affect.ingest(interrupted=True))
            return
        if op == "clear":
            self.actions.cancel()
            self.history.clear()
            if self.generator:
                self.generator.clear()
            self.send("mood", mood=self.affect.reset())
            return
        if cancel():
            return
        serial = obj["id"]
        q = obj.get("text", "") if op == "ask" else ""
        if op == "ask":
            r = self.ask(obj, cancel)
        elif op == "advance":
            r = self.actions.advance(obj.get("screen"), cancel=cancel)
        elif op == "choose":
            r = self.actions.choose(obj.get("index"), obj.get("learn", False))
        elif op == "teach":
            r = self.actions.teach(obj["name"], obj["steps"])
        elif op == "undo":
            r = self.actions.undo()
        elif op == "forget":
            if self.forget != obj.get("key") or not self.forget:
                raise ValueError("expired")
            r = answer(
                "Заметка удалена."
                if self.memory.forget(self.forget)
                else "Заметка уже удалена.",
                "memory",
            )
        elif op == "delete":
            key = int(obj["key"])
            if obj.get("type") == "skill":
                ok = self.memory.drop_skill(key)
            elif obj.get("type") == "note":
                ok = self.memory.forget(key)
            else:
                raise ValueError("unknown entry")
            r = answer("Запись удалена." if ok else "Запись не найдена.", "memory")
        elif op == "save":
            try:
                r = answer(
                    "Сохранила заметку.",
                    "memory",
                    note=self.memory.remember(obj["body"]),
                )
            except ValueError as e:
                r = answer(str(e), "memory")
        else:
            raise ValueError("unknown command")
        if cancel():
            return
        self.forget = r.get("forget")
        outcome = {
            "stopped": "cancelled",
            "error": "failure",
            "login": "blocked",
            "confirm": "pending",
            "unverified": "failure",
        }.get(r["status"])
        if op == "advance" and r["status"] == "done":
            outcome = "success"
        mood = (
            self.affect.snapshot()
            if r["route"] == "voice"
            else self.affect.ingest(
                q, self.actions.last_intent if q else None, outcome=outcome
            )
        )
        self.send("mood", id=serial, mood=mood)
        if r["route"] == "chat":
            self.talk(serial, q, r, mood, cancel)
        if cancel():
            return
        self.touched = time.monotonic()
        elapsed = round(1000 * (time.perf_counter() - start), 2)
        r.pop("context", None)
        if not r.get("recording"):
            r["recording"] = self.recordings.get(clean(r["text"]), "")
        source = {
            "model": "Локальная модель",
            "faq": "Быстрый ответ",
            "joint": "Планировщик",
            "tokens": "Планировщик",
            "guard": "Проверка",
            "local": "Локально",
        }.get(r.get("source"), "На устройстве")
        info = f"{source}  ·  {round(elapsed)} мс"
        if r.get("stats"):
            info = f"Первый токен за {round(r['stats'].get('first_ms', 0))} мс  ·  {r['stats'].get('tps', 0):.1f} ток/с"
        self.send("answer", id=serial, mood=mood, ms=elapsed, info=info, **r)

    def close(self):
        if self.generator:
            self.generator.close()
        self.memory.close()


def run(base, models, gguf, folder, stdin, stdout):
    lock = threading.Lock()

    def emit(obj):
        line = json.dumps(
            obj, ensure_ascii=False, allow_nan=False, separators=(",", ":")
        ).encode("utf8")
        with lock:
            stdout.write(line + b"\n")
            stdout.flush()

    try:
        app = Local(base, models, gguf, folder, emit)
    except Exception as e:
        emit(
            {
                "event": "error",
                "text": "Ошибка загрузки локальных моделей. " + type(e).__name__,
            }
        )
        raise
    jobs = queue.Queue(24)
    shutdown = threading.Event()
    current = 0

    def submit():
        nonlocal current
        while not shutdown.is_set():
            line = stdin.readline(13_000_001)
            if not line:
                break
            if len(line) > 13_000_000:
                break
            try:
                obj = json.loads(line)
                if not isinstance(obj, dict):
                    raise TypeError()
                command = obj.get("cmd")
                if command == "quit":
                    break
                if command in {"inputs", "ambient", "feedback"}:
                    app.command(obj)
                    continue
                if "id" in obj:
                    current = int(obj["id"])
                jobs.put_nowait(obj)
            except (
                TypeError,
                ValueError,
                KeyError,
                queue.Full,
                OSError,
                AttributeError,
            ):
                emit({"event": "error", "text": "Не удалось обработать запрос."})
        shutdown.set()

    app.send("ready", mood=app.affect.snapshot(), persistent=folder is not None)
    reader = threading.Thread(target=submit, daemon=True)
    reader.start()
    try:
        while not shutdown.is_set():
            try:
                obj = jobs.get(timeout=0.8)
            except queue.Empty:
                app.tick()
                continue
            tag = obj.get("id")

            def cancel(tag=tag):
                return shutdown.is_set() or (tag is not None and tag != current)

            try:
                if obj["cmd"] in {"cancel", "clear"} or not cancel():
                    app.command(obj, cancel)
            except Exception as e:  # noqa: BLE001 -- isolate worker requests
                if not cancel():
                    app.send(
                        "error", text="Ошибка локального модуля. " + type(e).__name__
                    )
    finally:
        app.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", type=Path, default=Path("models"))
    parser.add_argument("--base", type=Path, default=Path(".local/models"))
    parser.add_argument("--gguf", type=Path, default=Path(".local/gguf"))
    parser.add_argument("--ephemeral", action="store_true")
    args = parser.parse_args()
    path = (
        None
        if args.ephemeral
        else Path(os.environ.get("LOCALAPPDATA", Path.home() / ".local" / "share"))
        / "Shiro"
    )
    run(args.base, args.models, args.gguf, path, sys.stdin.buffer, sys.stdout.buffer)


if __name__ == "__main__":
    main()
