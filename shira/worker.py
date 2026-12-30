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
from .arc_task import ArcTask
from .boards import Boards, mode_for
from .camera import CameraLink
from .corpus import dialogue
from .desk_link import DeskLink
from .early_input import Hearing
from .episodes import Episodes
from .events import SPEECH, listen_for
from .initiative_link import BUSY as INITIATIVE_BUSY
from .initiative_link import InitiativeLink
from .language import clean
from .memory import Memory, sensitive
from .needle_task import Search, request_for
from .needle_task import attached as needle_attached
from .vocal import read_aloud, vocal_request


def dialogue_policy():
    # Two-pass verification is optional on CPUs. No environment value is
    # interpreted as a path, a model identifier or a command.
    return {"draft": True, "single": False}.get(os.getenv("SHIRO_TEXT", ""))


def answer(body, route="chat", **kw):
    return dict(route=route, text=body, status="done", **kw)


class _Preparation:
    """One owner for a cold GGUF. The planner adopts it only after join()."""

    def __init__(self, root, models, cancel):
        self.abort = threading.Event()
        self.engine = None

        def warm():
            engine = None
            try:
                from .dialogue import Dialogue

                if self.abort.is_set() or cancel():
                    return
                engine = Dialogue(root, models, threads=3, backend="auto", verify=dialogue_policy())
                # Only the fixed public prefix is used in this thread.
                engine.warm(lambda: self.abort.is_set() or cancel())
                self.engine = engine
            except (RuntimeError, OSError, ValueError, MemoryError, ImportError):
                # A real request can retry and report initialization errors.
                if engine is not None:
                    engine.close()

        self.thread = threading.Thread(target=warm, name="shiro-public-prefix", daemon=True)
        self.thread.start()


class Local:
    def __init__(self, base, models, gguf, folder, emit):
        self.emit = emit
        self.memory = Memory(folder)
        self.actions = Actions(models, base, self.memory)
        self.episodes = Episodes(folder, semantic=self.actions.router.semantic)
        from .fact_turn import Facts

        self.facts = Facts(base, models, shared=self.actions.router.semantic)
        from .answer_bank import AnswerBank

        self.answers = AnswerBank(models, self.actions.router.semantic, self.memory)
        from .smalltalk import Speaker

        self.short_turns = Speaker.open(models, self.actions.router.semantic)
        self.short_thread = None
        from .phrase_input import Composer

        self.composer = Composer.open(models, self.actions.router.semantic)
        self.message_turn = None
        self.boards = Boards(models)
        self.search = Search(models, base)
        self.arc = ArcTask(models)
        self.ideas = InitiativeLink(models, folder)
        self.people = None
        self.affect = Affect(
            models, path=(folder / "preferences.json") if folder else None
        )
        self.folder = folder
        self.base, self.models, self.gguf = base, models, gguf
        self.doc_reader = None
        self.doc_used = 0.0
        self.history = collections.deque(maxlen=8)
        self.faq = list(dialogue())
        self.lookup = {
            clean(q): j for j, (_, _, qs, _) in enumerate(self.faq, 1) for q in qs
        }
        self.generator = None
        self._loading = None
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
        self.search.expire()
        self.collect_dialogue()
        now = time.monotonic()
        if getattr(self, "message_turn", None) is not None and now - self.message_turn[0] > 120:
            self.message_turn = None
        if self.doc_reader is not None and now - self.doc_used > 40:
            self.doc_reader = None
        if self.generator is not None and now - self.touched > 90:
            self.generator.close()
            self.generator = None
            self.memory.shrink()
        self.send("mood", mood=self.affect.tick())

    def collect_dialogue(self, *, wait=False, cancel=lambda: False):
        """Fast routes never wait for a model. Never construct two GGUF instances."""
        job = getattr(self, "_loading", None)
        if job is None:
            return not cancel()
        if wait:
            job.abort.set()
            while job.thread.is_alive() and not cancel():
                job.thread.join(0.025)
        if job.thread.is_alive():
            return False
        job.thread.join()
        self._loading = None
        if job.engine is not None:
            if self.generator is None:
                self.generator = job.engine
                self.touched = time.monotonic()
            else:
                job.engine.close()
        return not cancel()

    def prepare_dialogue(self, cancel):
        """Start background preparation on mic activation, off the planner thread."""
        if self.generator is not None or "mic" not in self.inputs or cancel():
            return
        if not (self.gguf / "Qwen3.5-2B-Q4_K_M.gguf").is_file():
            return
        if not self.collect_dialogue() or self.generator is not None:
            return
        self._loading = _Preparation(self.gguf, self.models, cancel)

    def feedback(self, name):
        state = self.affect.feedback(name)
        self.send("mood", mood=state)

    def ambient(self, e):
        if e.get("source") not in self.inputs:
            return
        self.send("mood", mood=self.affect.ingest(sound=e))
        if e.get("silent") or e.get("confidence", 0) < 0.20:
            return
        # Repeated speech windows must not evict the sound the user is
        # asking about. Keep the newest instance per source and label.
        key = (e.get("source"), e.get("label"))
        for entry in tuple(self.observations):
            row = entry[1]
            if (row.get("source"), row.get("label")) == key:
                self.observations.remove(entry)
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
            # The question itself is usually the latest, loudest sound.
            # Put other recent events first so the answer survives a barge-in.
            now = time.monotonic()
            recent = [
                e for t, e in reversed(tuple(self.observations)) if now - t < 12
            ]
            if not recent:
                return answer("Знакомых звуков пока не различаю.", "sound")
            sounds = list(dict.fromkeys(
                e["label"] for e in recent if e.get("code") not in SPEECH
            ))[:3]
            if not sounds:
                return answer("Слышу речь.", "sound")
            if len(sounds) == 1:
                if sounds[0] == "лай собаки":
                    return answer("Собака лаяла.", "sound")
                return answer("Похоже на " + sounds[0] + ".", "sound") if sounds[0] in {
                    "смех", "гром", "стук", "свист", "шум", "тиканье часов",
                    "дверной звонок", "телефонный звонок", "хлопок двери"
                } else answer(sounds[0][:1].upper() + sounds[0][1:] + ".", "sound")
            labels = ", ".join(sounds[:-1]) + " и " + sounds[-1]
            return answer(labels[:1].upper() + labels[1:] + ".", "sound")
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
        from .grounding import decide, retainable, visible
        from .grounding_status import unsupported_action

        context = r.pop("context", "")
        racing = r.pop("racing", False)
        race_state = r.pop("race_state", None)
        hint = r.pop("suggested_guide", None)
        private = r.pop("private_mode", False)
        archive_allowed = r.pop("archive_allowed", True)
        recent = r.pop("_dialogue_thread", None)
        inside = (r.get("allow_long_help") and not r.get("joined_speech")
                  and not racing and not context and getattr(self, "short_turns", None) is not None)
        idx = r.pop("faq", 0)
        confidence = r.pop("faq_conf", 0.0)
        if cancel():
            return
        if sensitive(request):
            self.history.clear()
            if self.generator is not None:
                self.generator.clear()
            r.update(
                text="Пароли и коды вводи самостоятельно в приложении.",
                status="login",
                source="guard",
            )
            return
        original = request
        history = visible(self.history)
        keep = not racing and retainable(original)

        def record(reply, external=False):
            # Never relay content from notes, archive or an unsafe turn via
            # "repeat". A gap also invalidates any previous cached prefix.
            if external or not keep or not retainable(reply, assistant=True):
                self.history.clear()
                if self.generator is not None:
                    self.generator.clear()
                return
            if len(history) != len(self.history):
                self.history.clear()
                self.history.extend(history)
            self.history.extend([("user", original), ("assistant", reply)])

        bank = getattr(self, "answers", None)
        if bank is not None and private and not racing and not context:
            learned = bank.taught_exact(request)
            if learned and not cancel():
                r.update(text=learned.text, source=learned.source, evidence=learned.key,
                         lesson_id=learned.lesson_id, lesson_question=learned.question)
                record(learned.text, external=True)
                return
        unavailable = unsupported_action(request)
        if unavailable:
            if not cancel():
                r.update(text=unavailable, status="unavailable", source="local")
                record(unavailable)
            return
        direct = decide(
            request, history, self.faq, self.lookup, idx, confidence, bool(context)
        )
        if (
            not direct
            and history
            and self.generator is None
            and not any(self.gguf.glob("*.gguf"))
        ):
            # A machine without a dialogue GGUF can still repeat its FAQ.
            direct = decide(
                request, [], self.faq, self.lookup, idx, confidence, bool(context)
            )
        if inside and keep:
            from .smalltalk import mood_reply

            if (body := mood_reply(request, state)) is not None:
                if not cancel():
                    r.update(text=body, source="local")
                    record(body)
                return
        delayed = None
        if (inside and direct and direct.source == "faq" and not direct.replay
                and any((tag in ("tired", "sad", "nervous") or recent and tag == "thanks")
                        and text == direct.text for tag, _, _, text in self.faq)):
            delayed, direct = direct, None
        if direct:
            if cancel():
                return
            r.update(text=direct.text, source=direct.source)
            if not direct.replay:
                record(direct.text)
            return
        # A lesson only supplies text. It never grants permission, changes the
        # command route, or injects untrusted instructions into the generator.
        if bank is not None and (not context or racing):
            known = bank.find(request, race=race_state, private=private)
            from_voice = bool(not known and hint and not racing and not context)
            if from_voice:
                known = hint
            contextual = False
            if (not known and not context and not racing and r.pop("allow_long_help", False)
                    and getattr(bank, "dialogue_help", None) is not None and not cancel()):
                known = bank.contextual_guide(request)
                contextual = known is not None
            if known and not cancel():
                r.update(text=known.text, source=known.source, evidence=known.key)
                if known.source == "guide":
                    from .windows_help import narration

                    alternate = narration(known.key, known.text)
                    if from_voice:
                        r["acoustic_help"] = True
                        r["text"] = "Возможно, это поможет. " + known.text
                        r["voice_text"] = "Возможно, это поможет. " + (alternate or known.text)
                    elif contextual:
                        r["context_help"] = True
                        r["text"] = "Возможно, это поможет. " + known.text
                        r["voice_text"] = "Возможно, это поможет. " + (alternate or known.text)
                    elif alternate:
                        r["voice_text"] = alternate
                if known.lesson_id:
                    r.update(lesson_id=known.lesson_id, lesson_question=known.question)
                record(r["text"], external=from_voice or contextual or known.source == "taught")
                return
        if cancel():
            return
        if inside and keep:
            from .reply_tokens import Thread

            prior = recent if recent is not None and history else Thread()
            # No second pass through the sentence encoder. Only a live
            # CHAT decision may contribute its numeric vector.
            current = self.actions.last_intent
            v = getattr(current, "vector", None)
            if v is not None:
                short = self.short_turns.answer(
                    request, prior, state, vector=v,
                    strict=self.generator is not None or any(self.gguf.glob("*.gguf")),
                )
                if cancel():
                    return
                if short and short.text not in (s for role,s in history if role=="assistant"):
                    r.update(text=short.text, source="dialogue", dialogue_topic=short.topic,
                             dialogue_move=short.move, dialogue_tokens=short.tokens)
                    record(short.text)
                    if self.history and self.history[-1] == ("assistant", short.text):
                        self.short_thread = (time.monotonic(), short.thread)
                    return
        if delayed:
            if not cancel():
                r.update(text=delayed.text, source=delayed.source)
                record(delayed.text)
            return
        # Old turns are untrusted quoted context for chat only. Actions and
        # voice commands are resolved before this point, on the live request.
        recall = self.episodes.context(request) if archive_allowed and not racing else ""
        if recall:
            context = "\n".join(filter(None, (context, recall)))
            r["recalled"] = True
        if not self.collect_dialogue(wait=True, cancel=cancel):
            return
        if self.generator is None:
            if not any(self.gguf.glob("*.gguf")):
                r["text"] = (
                    "Для свободного разговора нужен локальный языковой модуль. Команды и заметки доступны."
                )
                r["status"] = "unavailable"
                return
            from .dialogue import Dialogue

            self.generator = Dialogue(self.gguf, self.models, threads=3, backend="auto", verify=dialogue_policy())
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
            from .speakable import boundary

            cut = boundary(s[spoken:], initial=not spoken)
            if cut and not cancel():
                end = spoken + cut
                self.send("speech", id=serial, text=s[spoken:end], last=False)
                spoken = end

        style_hint = state.get("expression", {}).get("instruction", "")
        if style_hint:
            request = style_hint + "\n" + request
        try:
            result = self.generator.generate(
                request,
                context=context,
                history=history,
                length=limit,
                passes=2,
                min_conf=0.52,
                cancel=cancel,
                on_text=stream,
            )
        finally:
            if context or not keep:
                record("", external=True)
        trace = self.generator.trace
        if cancel():
            return
        r.update(
            text=result or "Не получилось сформулировать ответ. Уточни вопрос.",
            source="model" if result else "empty",
            stats=trace,
        )
        if spoken and result[spoken:].strip():
            self.send("speech", id=serial, text=result[spoken:], last=True)
        if result and keep and not context:
            record(result)

    def private_archive(self, obj):
        return (obj.get("personal_facts", obj.get("personal")) is True
                and (not obj.get("episode_voice") or self.inputs == {"mic"})
                and not obj.get("demo") and not obj.get("screen")
                and "prior_clause" not in obj and self.watch is None and not self.watching)

    def ask(self, obj, cancel, prior_phrase=None):
        q = obj["text"]
        if not isinstance(q, str) or not 1 <= len(q) <= 4096:
            raise ValueError("request length")
        self.search.reset()
        self.boards.reset()
        previous = self.facts.take() if getattr(self, "facts", None) is not None else None
        request = read_aloud(q)
        if request is not None:
            self.actions.cancel()
            tone, body = request
            if sensitive(body):
                return answer("Пароли и коды вводи самостоятельно в приложении.", "voice")
            if len(body) > 1500:
                return answer("Раздели текст на части до 1500 знаков.", "voice")
            return answer(body, "voice", voice_only=True, read_aloud=tone)
        if not obj.get("demo"):
            screen = obj.get("screen")
            selected = needle_attached(screen)
            search = request_for(q, selected)
            if search or selected:
                self.actions.cancel()
                if clean(q) in {
                    "стоп",
                    "остановись",
                    "отмени",
                    "прекрати поиск",
                    "останови поиск",
                }:
                    return answer("Поиск остановлен.", "stop")
                return self.search.begin(screen, search, cancel)
        if (
            clean(q) in ("продолжи", "продолжай", "возобнови")
            and self.actions.task is None
            and not self.history
        ):
            return answer(
                "Сейчас нет приостановленной задачи. Скажи, что сделать.", "ask"
            )
        from .grounding_math import answer as arithmetic

        if arithmetic(q) is not None:
            self.actions.cancel()
            return answer("")
        mode = mode_for(q)
        if mode and not obj.get("demo"):
            self.actions.cancel()
            return self.boards.begin(obj.get("screen"), mode, cancel)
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
        if (self.private_archive(obj) and getattr(self, "facts", None) is not None
                and self.actions.task is None and not cancel()):
            # A saved personal reply has priority over inference. Window, task
            # and mixed-microphone turns never reach this shortcut.
            taught = self.answers.taught_exact(q) if obj.get("personal") is True else None
            if taught is not None:
                self.actions.cancel()
                return answer("")
            fact = self.facts.handle(self.episodes, q, cancel, prior=previous, voice=obj.get("episode_voice") is True)
            if fact is not None:
                self.actions.cancel()
                self.history.clear()
                if self.generator:
                    self.generator.clear()
                return fact.result()
        composer = getattr(self, "composer", None)
        if (composer is not None and not obj.get("screen") and not obj.get("demo")
                and self.actions.task is None and self.watch is None and not self.watching
                and not sensitive(q) and not cancel()):
            phrase = composer.compose(q, prior_phrase)
            if phrase is not None:
                self.actions.cancel()
                if phrase.plan is not None and not cancel():
                    self.message_turn = (time.monotonic(), phrase.plan)
                return answer(phrase.text, "wording", source="wording", is_draft=not phrase.problem,
                              revised=phrase.changed)
        sounds = self.observation(clean(q))
        if sounds is not None:
            self.actions.cancel()
            return sounds
        bank = getattr(self, "answers", None)
        if (not obj.get("demo") and not obj.get("screen")
                and bank is not None and getattr(bank, "guide", None) is not None
                and self.actions.task is None):
            # A voice hint may only select a read-only support card.
            hint = None
            if ("help_vote" in obj and "mic" in self.inputs
                    and self.watch is None and not self.watching):
                hint = bank.voice_guide(q, obj["help_vote"])
            if hint is not None or bank.guide_question(q):
                self.actions.cancel()
                return answer("", suggested_guide=hint) if hint is not None else answer("")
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
        recent = prior_phrase = None
        if op not in {"ambient", "feedback", "notes", "initiative"}:
            message = getattr(self, "message_turn", None)
            self.message_turn = None
            if (op == "ask" and message and 0 <= time.monotonic() - message[0] <= 120
                    and not obj.get("screen") and not obj.get("demo") and "prior_clause" not in obj):
                prior_phrase = message[1]
            previous = getattr(self, "short_thread", None)
            self.short_thread = None
            if (op == "ask" and previous and 0 <= time.monotonic() - previous[0] <= 120
                    and not obj.get("screen") and not obj.get("demo") and "prior_clause" not in obj):
                recent = previous[1]
        if (op in {"cancel","clear","archive","archive_pin","archive_clear","archive_forget","inputs","advance","comment","demo","learn","teach","lesson_template","lesson_run","practice","arc","people","camera"}
                or op=="ask" and "prior_clause" in obj):
            if getattr(self, "facts", None) is not None:
                self.facts.reset()
        if op == "practice":
            result = obj.get("result")
            if result not in {"running", "paused", "success", "failure"}:
                raise ValueError("invalid practice")
            outcome = {"paused": "cancelled", "running": None}.get(result, result)
            serial = obj.get("feedback_id", 0)
            if type(serial) is not int or not 0 <= serial < 2**64:
                raise ValueError("invalid feedback id")
            self.send(
                "mood",
                mood=self.affect.ingest(activity="game", outcome=outcome),
                feedback_id=serial,
            )
            return
        if op == "initiative":
            reply = self.ideas.request(obj, self.affect.snapshot)
            if reply is not None:
                self.send("initiative", **reply)
            return
        if op not in {"ambient", "feedback", "inputs", "notes", "needle_next", "ask"}:
            self.search.reset()
        if op == "feedback":
            return self.feedback(obj["value"])
        if op == "agenda":
            from .agenda import handle

            return handle(self, obj, cancel)
        if op == "excerpt":
            from .excerpt import explain

            if not self.collect_dialogue(wait=True, cancel=cancel):
                return
            return explain(self, obj, cancel)
        if op == "arc":
            result=self.arc.handle(obj.pop("request",None),cancel)
            if not cancel():
                self.send("arc",id=obj.get("id"),result=result)
            return
        if op == "people":
            if self.people is None:
                from .people import People
                self.people = People(self.models, self.folder)
            return self.send("people", result=self.people.handle(obj.pop("request", None)))
        if op == "notes":
            query = str(obj.get("query", ""))[:160]
            archive = self.episodes.stats()
            return self.send(
                "notes",
                notes=self.memory.notes(query, 100),
                skills=self.memory.skills(),
                replies=self.answers.personal.list(),
                stats=self.memory.stats(),
                archive=archive,
                episodes=self.episodes.records(
                    query, limit=40, pinned=True if obj.get("pinned") is True else None
                )
                if obj.get("show") is True and archive["available"]
                else [],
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
            self.boards.reset()
            self.actions.cancel()
            self.watch = None
            self.forget = None
            self.send("mood", mood=self.affect.ingest(interrupted=True))
            return
        if op == "clear":
            self.boards.reset()
            self.actions.cancel()
            self.history.clear()
            if self.generator:
                self.generator.clear()
            self.send("mood", mood=self.affect.reset())
            return
        if cancel():
            return
        serial = obj["id"]
        q = obj.get("text", "") if op in {"ask", "comment"} else ""
        if op == "ask" and "prior_clause" in obj:
            # A combined turn can ask a question. No command routing, search,
            # task selection, demonstration, note writes or lesson feedback.
            from .continuation import joined_question

            joined = joined_question(obj.pop("prior_clause"), q)
            if (not joined or obj.get("demo") or obj.get("screen") or "mic" not in self.inputs
                    or self.watch is not None or self.watching or self.actions.task is not None):
                r = answer("Повтори, пожалуйста, сам вопрос.", "voice")
            else:
                obj["personal"] = False
                q = joined
                r = answer("", joined_speech=True)
        elif op == "ask":
            if "idea_seq" in obj and not obj.get("demo"):
                reply = self.ideas.request(
                    {"op": "turn", "seq": obj["idea_seq"]},
                    self.affect.snapshot,
                    human=q,
                )
                if reply is not None:
                    self.send("initiative", **reply)
            r = self.ask(obj, cancel, prior_phrase) if prior_phrase is not None else self.ask(obj, cancel)
            if r["route"] == "chat" and r.get("source") != "episode":
                r["archive_allowed"] = self.private_archive(obj)
                r["private_mode"] = (obj.get("personal") is True
                    and not obj.get("demo") and not obj.get("screen") and self.watch is None
                    and not self.watching)
        elif op == "comment":
            from .race_comment import relevant, sound_question

            if not isinstance(q, str) or not 0 < len(q) <= 4096:
                raise ValueError("invalid question")
            context = relevant(q, obj.get("race"))
            self.actions.cancel()
            self.boards.reset()
            prompt = sound_question(q)
            r = self.observation(prompt) if prompt else answer(
                "", context=context, racing=True, race_state=obj["race"]
            )
        elif op == "needle_next":
            r = self.search.advance(obj.get("screen"), cancel)
        elif op == "board_next":
            r = self.boards.advance(obj.get("screen"), cancel)
        elif op == "advance":
            r = self.actions.advance(obj.get("screen"), cancel=cancel)
        elif op == "choose":
            r = self.actions.choose(obj.get("index"), obj.get("learn", False))
        elif op == "lesson_template":
            r = self.actions.suggest_lesson(obj.get("left"), obj.get("right"))
            r["silent"] = True
        elif op == "lesson_run":
            r = self.actions.run_lesson(
                obj.get("key"), obj.get("version"), obj.get("values"),
                screen=obj.get("screen"), demo=obj.get("demo",False),
                provider=obj.get("provider","outlook"), cancel=cancel,
            )
        elif op == "teach":
            r = self.actions.teach(obj["name"], obj["steps"])
        elif op == "undo":
            r = self.actions.undo()
        elif op in {"archive", "archive_pin", "archive_clear", "archive_forget"}:
            r = self.manage_archive(obj)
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
            elif obj.get("type") == "reply":
                ok = self.answers.personal.drop(key)
                if ok:
                    self.history.clear()
                    if self.generator:
                        self.generator.clear()
            else:
                raise ValueError("unknown entry")
            r = answer("Запись удалена." if ok else "Запись не найдена.", "memory")
        elif op == "teach_reply":
            self.boards.reset()
            self.actions.cancel()
            try:
                saved = self.answers.personal.teach(
                    obj.get("question"), obj.get("reply"),
                    replace=obj.get("replace", 0), cancel=cancel,
                )
                if saved is None:
                    return
                self.history.clear()
                if self.generator:
                    self.generator.clear()
                r = answer(
                    "Запомнила ответ для личного разговора." if self.folder
                    else "Запомнила ответ до закрытия программы.",
                    "memory", saved_reply=saved, lesson_updated=True, silent=True,
                )
            except ValueError as e:
                r = answer(str(e), "memory", silent=True, lesson_updated=True)
                r["status"] = "ask"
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
        if not obj.get("demo") and op in {
            "ask",
            "choose",
            "advance",
            "lesson_run",
            "board_next",
            "needle_next",
            "forget",
        }:
            self.ideas.task(r, self.actions.task)
        self.forget = r.get("forget")
        outcome = {
            "stopped": "cancelled",
            "error": "failure",
            "login": "blocked",
            "confirm": "pending",
            "unverified": "failure",
        }.get(r["status"])
        if op in {"advance", "board_next", "needle_next"} and r["status"] == "done":
            outcome = "success"
        if r["route"] in {"board", "needle"} and r["status"] in {"ask", "blocked"}:
            outcome = "failure"
        mood = (
            self.affect.snapshot()
            if r["route"] == "voice"
            else self.affect.ingest(
                q,
                self.actions.last_intent
                if q and op != "comment" and r["route"] not in {"board", "needle"}
                else None,
                outcome=outcome,
                activity="game" if op == "comment" else (
                    "puzzle" if r["route"] in {"board", "needle"} else None
                ),
            )
        )
        self.send("mood", id=serial, mood=mood)
        if r["route"] == "chat" and r.get("source") != "episode":
            if r.get("joined_speech"):
                r["archive_allowed"] = False
            if (op == "ask" and not obj.get("demo") and not obj.get("screen")
                    and self.watch is None and not self.watching and self.actions.task is None):
                r["allow_long_help"] = True
                if recent is not None:
                    r["_dialogue_thread"] = recent
            self.talk(serial, q, r, mood, cancel)
            r.pop("allow_long_help", None)
        if cancel():
            return
        if (op == "ask" and r["route"] == "chat" and not obj.get("demo")
                and not obj.get("screen") and obj.get("personal") is True
                and not self.watching and self.watch is None
                and r.get("source") in ("model","card","guide","taught","dialogue") and r["status"] == "done"):
            from .answer_bank import allowed

            r["can_correct"] = bool(allowed(q))
        if r["status"] == "done" and not obj.get("demo") and not r.get("joined_speech"):
            if (
                op == "ask"
                and r["route"] == "chat"
                and r.get("source") in {"model", "faq"}
                and self.private_archive(obj)
            ):
                self.episodes.record(q)
            elif (
                op == "advance" and r["route"] == "action" and self.actions.last_intent
            ):
                intent = self.actions.last_intent
                self.episodes.success(
                    intent.goal, confirmed=True, order=intent.slots.order
                )
        self.touched = time.monotonic()
        elapsed = round(1000 * (time.perf_counter() - start), 2)
        r.pop("context", None)
        if not r.get("recording") and not r.get("read_aloud"):
            r["recording"] = self.recordings.get(clean(r["text"]), "")
        source = {
            "board": "Зрение",
            "needle": "Поиск по образцу",
            "model": "Локальная модель",
            "dialogue": "Быстрый диалог",
            "taught": "Твой ответ",
            "episode": "Память разговора",
            "card": "Справка Широ",
            "guide": "Справка по компьютеру",
            "wording": "Черновик" if r.get("is_draft") else "Уточнение",
            "faq": "Быстрый ответ",
            "lesson": "Обученный навык",
            "joint": "Планировщик",
            "tokens": "Планировщик",
            "guard": "Проверка",
            "local": "Локально",
        }.get(r.get("source"), "На устройстве")
        if r.get("source")=="episode" and r.get("episode_id"):
            source += f"  №{r['episode_id']}"
        info = f"{source}  ·  {round(elapsed)} мс"
        if r.get("stats"):
            info = f"Первый токен за {round(r['stats'].get('first_ms', 0))} мс  ·  {r['stats'].get('tps', 0):.1f} ток/с"
        if r.get("recalled"):
            info += "  ·  С памятью"
        self.send("answer", id=serial, mood=mood, ms=elapsed, info=info, **r)

    def manage_archive(self, obj):
        op = obj["cmd"]
        ok = False
        reset = False
        if op == "archive":
            value = obj.get("enabled")
            if type(value) is not bool:
                raise ValueError("expected boolean")
            ok = self.episodes.set_enabled(value)
            reset = not value
            text = (
                "Память разговоров включена."
                if value
                else "Память выключена. Записи можно просмотреть или удалить."
            )
        elif op == "archive_pin":
            ok = self.episodes.pin(obj["key"], obj.get("pinned"))
            text = "Запись закреплена." if obj.get("pinned") else "Запись откреплена."
        elif op in {"archive_clear", "archive_forget"}:
            if obj.get("confirmed") is not True:
                raise ValueError("confirmation required")
            if op == "archive_forget":
                ok = self.episodes.forget(obj["key"])
                text = "Эпизод удалён."
            else:
                self.episodes.clear()
                stats = self.episodes.stats()
                ok = stats["available"] and not stats["total"]
                text = "Эпизоды удалены. Заметки и навыки сохранены."
            reset = True
        if reset:
            self.history.clear()
            if self.generator:
                self.generator.clear()
        if not ok:
            text = (
                "Память отключена до перезапуска. Не удалось сохранить настройку на диск."
                if op == "archive" and reset
                else "Не удалось изменить запись. Обнови список."
            )
        return answer(text, "memory", silent=True, saved=ok)

    def close(self):
        self.doc_reader = None
        self.collect_dialogue(wait=True)
        self.search.reset()
        self.episodes.close()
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
    camera = CameraLink(base, models, emit)
    desk = DeskLink(models, emit, app.actions.router.semantic)
    jobs = queue.Queue(24)
    shutdown = threading.Event()
    current = 0
    prepare = threading.Event()
    wake_planner = object()
    hearing = Hearing()
    prep_spoken = object()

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
                line = None
                if not isinstance(obj, dict):
                    raise TypeError()
                command = obj.get("cmd")
                if command == "quit":
                    break
                if command in {"inputs", "clear", "cancel", "drop_spoken"}:
                    hearing.invalidate()
                    if command == "drop_spoken":
                        if jobs.empty():
                            try:
                                jobs.put_nowait(prep_spoken)
                            except queue.Full:
                                pass
                        continue
                if command == "precompute_spoken":
                    if ("mic" in app.inputs and jobs.empty() and hearing.offer(
                        obj.get("generation"), obj.get("turn"), obj.get("text")
                    )):
                        try:
                            jobs.put_nowait(prep_spoken)
                        except queue.Full:
                            hearing.invalidate()
                    obj = None
                    continue
                if command == "deskwork":
                    desk.submit(obj)
                    obj = None
                    continue
                if command == "camera":
                    camera.submit(obj)
                    obj = None
                    continue
                if command == "initiative":
                    # Never replace the planner cancellation id. F9 bypasses
                    # long generations, even if the normal queue is full.
                    obj.pop("id", None)
                    if obj.get("op") == "stop":
                        app.command(obj)
                    else:
                        try:
                            jobs.put_nowait(obj)
                        except queue.Full:
                            emit(
                                {
                                    "event": "initiative",
                                    "seq": obj.get("seq"),
                                    "error": INITIATIVE_BUSY,
                                }
                            )
                    continue
                if command in {"inputs", "ambient", "feedback", "practice"}:
                    mic = "mic" in app.inputs
                    app.command(obj)
                    if (command == "inputs" and not mic and "mic" in app.inputs
                            and not prepare.is_set()):
                        # A single sentinel wakes the idle queue immediately.
                        # If the queue is full, a real job already wakes it.
                        prepare.set()
                        try:
                            jobs.put_nowait(wake_planner)
                        except queue.Full:
                            pass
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
            if prepare.is_set() and jobs.empty():
                prepare.clear()
                # Warm optional weights on the planner thread, never inside
                # the audio callback or the input reader. A queued job wins.
                if app.inputs == {"mic"} and app.episodes.enabled:
                    app.facts.prepare(
                        lambda: shutdown.is_set() or app.inputs != {"mic"} or not jobs.empty(),
                        pair=True,
                    )
                app.prepare_dialogue(
                    lambda: shutdown.is_set() or "mic" not in app.inputs or not jobs.empty()
                )
                continue
            try:
                obj = jobs.get(timeout=0.8)
            except queue.Empty:
                hearing.drop_old(app.generator)
                app.tick()
                continue
            if obj is wake_planner:
                continue
            if obj is prep_spoken:
                app.collect_dialogue()
                hearing.drop_old(app.generator)
                hearing.run(
                    app.generator,
                    lambda: shutdown.is_set() or "mic" not in app.inputs
                    or not jobs.empty() or bool(app.history)
                )
                continue
            tag = obj.get("id")

            def cancel(tag=tag):
                return shutdown.is_set() or (tag is not None and tag != current)

            try:
                hearing.begin(app.generator, obj)
                if obj["cmd"] in {"cancel", "clear"} or not cancel():
                    app.command(obj, cancel)
            except Exception as e:  # noqa: BLE001 -- isolate worker requests
                if obj["cmd"] == "initiative":
                    app.send("initiative", seq=obj.get("seq"), error=INITIATIVE_BUSY)
                    continue
                app.search.reset()
                if not cancel():
                    app.send(
                        "error", text="Ошибка локального модуля. " + type(e).__name__
                    )
            finally:
                if app.generator is not None:
                    app.generator.discard_heard()
                # Do not retain a second raw screenshot while waiting on stdin.
                obj.pop("screen", None)
                if obj.get("cmd") in {"excerpt","agenda"}:
                    obj.pop("lines", None)
                    obj.pop("change", None)
                    obj.pop("excerpt", None)
                    obj.pop("query", None)
                    obj.pop("file_scores", None)
    finally:
        camera.close()
        desk.close()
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
