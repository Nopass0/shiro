"""Window-scoped, interruptible action proposals for the local worker.

Only the native host can commit an input. Each confirmation authorizes one
step. The next proposal is generated from fresh numeric state.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field, replace
from functools import wraps
from pathlib import Path

from .goals import order_of, split_requests
from .ground import (
    BROWSERS,
    NAMES,
    Candidate,
    Ground,
    Observation,
    canonical,
    center,
    checkpoint,
    correction_scope,
    description,
)
from .language import QUOTES, Element, clean, quoted
from .memory import Memory, sensitive
from .plan_tokens import Focus, Order, Scene, Signal, State, Step
from .plan_tokens import Goal as G
from .plan_tokens import Op as A
from .plan_tokens import Ref as R
from .request_gate import contextual_block
from .router import Intent, Router, about_usage, normalized, trim
from .sandbox import MailDemo
from .semantic import Meaning
from .skills import Skills, dangerous, printable, validate
from .workflows import LOCAL, MAIL, oracle

LAUNCH = {A.BROWSER, A.MAIL, A.NOTEPAD, A.CALC, A.EXPLORER}
POINT = {A.CLICK, A.DOUBLE, A.FOCUS, A.SELECT_SORT, A.PICK, A.OPEN_DRAFT}
MAIL_SCENES = {Scene.MAIL, Scene.INBOX, Scene.SORT, Scene.DRAFT}
KEYS = {
    R.CTRL_F: "ctrl+f",
    R.CTRL_T: "ctrl+t",
    R.CTRL_SHIFT_T: "ctrl+shift+t",
    R.CTRL_A: "ctrl+a",
    R.CTRL_C: "ctrl+c",
    R.CTRL_L: "ctrl+l",
    R.ENTER: "enter",
    R.ALT_LEFT: "alt+left",
}
VERBS = {
    A.TALK: "Ответить",
    A.STOP: "Остановиться",
    A.CHESS: "Перейти к шахматам",
    A.STORE: "Сохранить заметку",
    A.READ: "Найти заметки",
    A.FORGET: "Проверить заметку",
    A.PAUSE: "Поставить на паузу",
    A.TEACH: "Открыть обучение",
    A.PLAY: "Проиграть звук",
    A.DESCRIBE: "Прочитать окно",
    A.LOGIN: "Дождаться входа",
    A.ASK: "Уточнить запрос",
    A.CLICK: "Нажать",
    A.DOUBLE: "Нажать дважды",
    A.PICK: "Выбрать",
    A.FOCUS: "Выбрать поле",
    A.SELECT_SORT: "Выбрать",
    A.OPEN_DRAFT: "Открыть черновик",
    A.BROWSER: "Открыть браузер",
    A.NOTEPAD: "Открыть Блокнот",
    A.EXPLORER: "Открыть Проводник",
    A.CALC: "Открыть Калькулятор",
    A.OBSERVE: "Обновить снимок окна",
    A.CHECK: "Проверить результат",
    A.DONE: "Готово",
    A.SCROLL_DOWN: "Прокрутить вниз",
    A.SCROLL_UP: "Прокрутить вверх",
}
QUESTIONS = {
    R.CRITERION: "Как расположить письма? Сначала новые, по отправителю или сначала непрочитанные?",
    R.WINDOW: "Выбери окно клавишей F8 и скажи «продолжи».",
    R.TARGET: "Уточни название элемента в кавычках.",
    R.CONTENT: "Укажи текст в кавычках.",
    R.USER: "Уточни, что нужно сделать.",
    R.MISSING: "На снимке не видно подходящего элемента.",
    R.STUCK: "Не вижу ожидаемого изменения. Проверь окно.",
}
LOGIN = "Войди в приложении самостоятельно. После входа выбери окно и скажи «продолжи»."


def _guarded(method):
    @wraps(method)
    def run(self, *args, **kwargs):
        try:
            return method(self, *args, **kwargs)
        except InterruptedError:
            return self.cancel()
        except ValueError as error:
            self._reset()
            return self._reply("error", str(error), "error")

    return run


@dataclass
class Pending:
    step: Step
    before: Observation
    check: bool
    observe: bool
    correction: tuple | None = None


@dataclass
class Task:
    requests: list[tuple[Intent, str]]
    provider: str
    demo: MailDemo | None = None
    named_provider: bool = False
    history: list[A] = field(default_factory=list)
    bound: tuple = ()
    pending: Pending | None = None
    waiting: Pending | None = None
    options: list[Candidate] = field(default_factory=list)
    choice_obs: Observation | None = None
    field: Element | None = None
    batch: bool = False
    criterion: bool = False
    paused: bool = False

    @property
    def intent(self):
        return self.requests[0][0]

    @property
    def command(self):
        return self.requests[0][1]


class Actions:
    def __init__(self, models: Path, base: Path, memory: Memory):
        models, base = Path(models), Path(base)
        semantic = (
            Meaning(base, threads=1) if (base / "semantic.onnx").is_file() else None
        )
        self.router = Router(models, semantic)
        self.memory = memory
        self.skills = Skills(self.router, memory)
        self.ground = Ground(models, base, self.router.policy, memory)
        self._reset()

    def _reset(self):
        self.task: Task | None = None
        self.last_intent: Intent | None = None
        self._decision = None
        self._notes = []

    def _name(self, step):
        op, ref = step.op, step.ref
        slots = self.last_intent.slots
        if op in (A.KEY, A.COPY):
            return "Нажать " + KEYS.get(ref, slots.shortcut).upper()
        if op == A.TYPE:
            suffix = ""
            if self.last_intent.goal == G.TYPE and slots.target:
                suffix = f" в поле «{slots.target}»"
            elif self.last_intent.goal == G.DRAFT:
                suffix = " в черновик"
            elif self.last_intent.goal == G.MAIL_QUERY:
                suffix = " в поиск по почте"
            return f"Ввести «{slots.content}»{suffix}"
        if op == A.MAIL:
            return (
                "Открыть Gmail" if self.task.provider == "gmail" else "Открыть Outlook"
            )
        if op in POINT:
            return f"{VERBS[op]} «{NAMES.get(ref, slots.target)}»"
        return VERBS[op]

    def _reply(self, route, text, status="done", **extra):
        intent, decision = self.last_intent, self._decision
        steps = decision.steps if decision else ()
        return {
            "route": route,
            "text": text,
            "status": status,
            "goal": int(intent.goal) if intent else -1,
            "plan": [list(step.pair()) for step in steps],
            "steps": [self._name(step) for step in steps],
            "source": decision.source if decision else "local",
            "confidence": float(decision.confidence) if decision else 0.0,
            **extra,
        }

    def cancel(self):
        self._reset()
        return self._reply("stop", "Остановилась.", "stopped", goal=int(G.STOP))

    def _login(self):
        if self.task.intent.goal in (G.TYPE, G.KEY, G.COPY_ALL):
            # Do not retain a possibly confidential direct input or replay it in
            # whatever field receives focus after the user signs in.
            self._reset()
            return self._reply(
                "ask",
                "Пройди вход самостоятельно. После входа дай новую команду.",
                "login",
            )
        return self._reply("ask", LOGIN, "login")

    @_guarded
    def teach(self, name, steps):
        self._reset()
        key = self.skills.teach(name, steps)
        return self._reply(
            "learn", f"Навык «{name}» сохранён.", skill=key, goal=int(G.LEARN)
        )

    @_guarded
    def synonym(self, alias, command):
        self._reset()
        key = self.skills.teach(alias, command, alias=True)
        return self._reply(
            "learn", f"Запомнила команду «{alias}».", skill=key, goal=int(G.LEARN)
        )

    def undo(self):
        self._reset()
        kind = self.memory.undo_learning()
        text = {
            "skill": "Последний навык удалён.",
            "update": "Последнее исправление отменено.",
        }
        return self._reply(
            "learn",
            text.get(kind, "Нет исправлений для отмены."),
            undone=kind,
            goal=int(G.LEARN),
        )

    def _notes_reply(self, intent):
        content = intent.slots.content.strip()
        if intent.goal == G.REMEMBER:
            if not content:
                return self._reply("memory", "Что запомнить?", "ask")
            key = self.memory.remember(content)
            return self._reply("memory", "Сохранила заметку.", note=key)
        if intent.goal == G.FORGET and not content:
            return self._reply("memory", "Укажи номер или текст одной заметки.", "ask")
        if re.fullmatch(r"(?:№\s*|номер )?\d{1,12}", content):
            row = self.memory.note(int(re.search(r"\d+", content)[0]))
            rows = [row] if row else []
        else:
            rows = self.memory.notes(content, 8)
        if not rows:
            return self._reply("memory", "Подходящих заметок не нашла.", notes=[])
        lines = [f"№{r['id']} · {r['body']}" for r in rows]
        if intent.goal == G.RECALL:
            return self._reply("memory", "\n".join(lines), notes=rows)
        self._notes = rows
        if len(rows) == 1:
            return self.choose(0)
        return self._reply("memory", "Какую заметку удалить?", "choose", choices=lines)

    def _local(self, intent, text, cancel):
        goal = intent.goal
        self.last_intent = intent
        self._decision = self.router.plan(intent, State(), ())
        checkpoint(cancel)
        if goal == G.WAIT:
            if self.task:
                self.task.pending = None
                self.task.options.clear()
                self.task.choice_obs = None
                self.task.paused = True
            return self._reply("wait", "На паузе. Чтобы продолжить, скажи «продолжи».")
        if goal in (G.REMEMBER, G.RECALL, G.FORGET):
            return self._notes_reply(intent)
        if goal == G.LEARN:
            return self._reply(
                "learn",
                "Дай навыку название и запиши до восьми команд. Можно подставлять поля «{имя}» и «{город}».",
                "ask",
            )
        if goal == G.CHAT:
            return self._reply(
                "chat",
                "",
                faq=int(intent.faq),
                faq_conf=float(intent.faq_conf),
                context=self.memory.context(text),
            )
        return self._reply("chess" if goal == G.CHESS else "play", "")

    @_guarded
    def begin(
        self, text, screen=None, demo=False, provider="outlook", cancel=lambda: False
    ):
        checkpoint(cancel)
        if (
            not isinstance(text, str)
            or not text.strip()
            or len(text) > 4096
            or not printable(text)
        ):
            raise ValueError("Проверь длину запроса и управляющие символы.")
        if provider not in ("gmail", "outlook"):
            raise ValueError("Выбери Outlook или Gmail.")
        text = text.strip()
        # Keep the wake name out of both the intent input and the skill trigger.
        text = re.sub(
            r"^(?:широ|shiro)\b[\s,!.:—-]+(?=\S)",
            "",
            text,
            count=1,
            flags=re.IGNORECASE,
        )
        active = self.task
        if demo and active and not active.demo:
            # A continuation in the sandbox cannot adopt a live host proposal.
            self._reset()
            active = None
        prior = active.intent.goal if active else (G.OPEN_MAIL if demo else None)
        state = State(previous=prior, active=bool(active))
        first = self.router.interpret(text, state)
        checkpoint(cancel)
        if first.goal == G.STOP:
            return self.cancel()
        if sensitive(text) or any(sensitive(q) for q in quoted(text)):
            self._reset()
            return self._reply(
                "ask", "Пароли и коды вводи самостоятельно в приложении.", "login"
            )
        if first.goal == G.WAIT:
            self._notes.clear()
            return self._local(first, text, cancel)
        if active:
            criterion = order_of(text) if active.criterion else Order.NONE
            if criterion and re.fullmatch(
                r"(?:по )?(?:дат\w*|времен\w*|отправител\w*|автору|(?:сначала )?непрочитан\w*|сначала новые)",
                clean(text),
            ):
                active.requests[0] = (
                    replace(
                        active.intent,
                        slots=replace(active.intent.slots, order=criterion),
                    ),
                    active.command,
                )
                active.criterion = False
            elif first.goal != G.NEXT:
                active = None
        if active:
            active.paused = False
            active.pending = None
            active.options.clear()
            active.choice_obs = None
            return self._run(screen, cancel)
        self._reset()
        if demo and first.goal in (G.REMEMBER, G.FORGET):
            raise ValueError("Демо не изменяет личные заметки.")
        # Keep a question intact even when it includes a sequence such as
        # "how do I do X and then Y". Its later clauses are not commands.
        if first.goal == G.CHAT and (
            contextual_block(trim(normalized(text))) or (not demo and about_usage(text))
        ):
            return self._local(first, text, cancel)
        if first.goal in (G.REMEMBER, G.RECALL, G.FORGET, G.LEARN):
            return self._local(first, text, cancel)
        requests = []
        lesson = self.skills.resolve(text, first)
        if lesson:
            requests = [(i, "") for i in lesson]
        else:
            parts = split_requests(text)
            if not 1 <= len(parts) <= 8:
                raise ValueError("Раздели задачу на группы до восьми команд.")
            head = first if len(parts) == 1 else None
            if (
                len(parts) > 1
                and not demo
                and not state.active
                and first.goal == G.CHAT
            ):
                # A past-tense narrative also contains "then". Only fold it
                # back to chat if *every* independent clause is chat. A stop
                # or a genuine action must still take the original path.
                for index, part in enumerate(parts):
                    item = self.router.interpret(part, state)
                    checkpoint(cancel)
                    if index == 0:
                        head = item
                    if item.goal != G.CHAT:
                        break
                else:
                    return self._local(first, text, cancel)
            for index, part in enumerate(parts):
                # Only the first state is identical to the narrative check.
                intent = (
                    head
                    if index == 0 and head is not None
                    else self.router.interpret(part, state)
                )
                checkpoint(cancel)
                if intent.goal == G.STOP:
                    return self.cancel()
                if intent.goal in LOCAL and intent.goal != G.ASK:
                    if len(parts) == 1:
                        return self._local(intent, text, cancel)
                    raise ValueError(
                        "Проверь последовательность и укажи каждое действие отдельно."
                    )
                requests.append((intent, part))
                state = State(previous=intent.goal)
        return self._launch(
            requests, "" if lesson else text, screen, demo, provider, cancel
        )

    @_guarded
    def suggest_lesson(self, a, b):
        self._reset()
        lines, labels = self.skills.suggest(a, b)
        return self._reply(
            "learn",
            "Шаблон проверен на двух примерах. Проверь поля и сохрани навык.",
            lesson_template=lines,
            fields=list(labels),
            silent=True,
        )

    @_guarded
    def run_lesson(
        self,
        ident,
        version,
        values,
        screen=None,
        demo=False,
        provider="outlook",
        cancel=lambda: False,
    ):
        """No query classification or command text generation on the form path."""
        self._reset()
        checkpoint(cancel)
        if provider not in ("outlook", "gmail") or type(demo) is not bool:
            raise ValueError("Проверь параметры запуска.")
        parts = self.memory.skill_by_id(ident, version, values)
        requests = [(Intent(None, goal, slots, 1.0), "") for goal, slots in parts]
        return self._launch(requests, "", screen, demo, provider, cancel)

    def _launch(self, requests, text, screen, demo, provider, cancel):
        checkpoint(cancel)
        for intent, _ in requests:
            validate(intent.goal, intent.slots)
        named = set()
        if any(i.goal in MAIL for i, _ in requests):
            named = set(
                re.findall(r"\b(?:gmail|outlook)\b", clean(QUOTES.sub("", text)))
            )
            named.update(
                i.slots.target
                for i, _ in requests
                if i.goal in MAIL and i.slots.target in ("gmail", "outlook")
            )
            if len(named) > 1:
                raise ValueError("Выбери один почтовый сервис.")
            if named:
                provider = next(iter(named))
        if demo and not all(i.goal in MAIL | {G.OPEN_BROWSER} for i, _ in requests):
            raise ValueError("Демо выполняет только команды учебной почты и браузера.")
        self.task = Task(
            requests,
            provider,
            MailDemo() if demo else None,
            bool(named),
            batch=len(requests) > 1,
        )
        return self._run(screen, cancel)

    @_guarded
    def advance(self, screen, success=True, cancel=lambda: False):
        """Receive the host's single-use approval receipt and a fresh observation."""
        checkpoint(cancel)
        task = self.task
        if not task or task.paused or task.demo or task.pending is None:
            raise ValueError("Нет подтверждённого шага для проверки.")
        if success is not True:
            return self.cancel()
        task.waiting, task.pending = task.pending, None
        return self._run(screen, cancel)

    @_guarded
    def choose(self, index, learn=False):
        if type(index) != int or index < 0 or type(learn) != bool:
            raise ValueError("Выбери один из предложенных вариантов.")
        if self._notes and index < len(self._notes):
            note = self._notes[index]
            self._notes.clear()
            return self._reply(
                "memory",
                f"Удалить заметку №{note['id']} «{note['body']}»?",
                "ask",
                forget=note["id"],
            )
        task = self.task
        if not task or task.paused or task.demo or index >= len(task.options):
            raise ValueError("Обнови список вариантов.")
        options, obs = task.options, task.choice_obs
        task.options, task.choice_obs = [], None
        chosen = options[index]
        correction = None
        step = self._plan(obs)[0]
        if step.op not in POINT:
            raise ValueError("Цель шага изменилась.")
        if learn and index != 0:
            target = NAMES.get(step.ref, task.intent.slots.target)
            correction = (
                correction_scope(obs.app, target),
                task.intent.goal,
                chosen.feature,
                options[0].feature,
                chosen.base - options[0].base,
            )
        return self._proposal(step, obs, chosen.node, correction)

    def _run(self, screen, cancel):
        task = self.task
        demo = task.demo
        obs = self.ground.observe(demo.screen() if demo else screen, cancel)
        for _ in range(72):
            checkpoint(cancel)
            result = (
                self._receive(obs, cancel) if task.waiting else self._step(obs, cancel)
            )
            if result is None:
                continue  # next goal in a bounded user request
            checkpoint(cancel)
            if not demo:
                return result
            if result["status"] != "confirm":
                result["demo"] = demo.report(result["status"] == "done")
                result["trace"] = list(demo.trace)
                if demo.steps:
                    result["steps"] = list(demo.steps)
                return result
            checkpoint(cancel)
            # Demo mode never returns a native action, including on failures.
            snapshot = demo.apply(result["action"], self._name(task.pending.step))
            task.waiting, task.pending = task.pending, None
            obs = self.ground.observe(snapshot, cancel)
        raise ValueError("Достигнут предел шагов. Уточни задачу.")

    def _plan(self, obs, signal=Signal.IDLE):
        task = self.task
        intent = self.last_intent = task.intent
        slots = intent.slots
        scene = obs.scene
        if (
            intent.goal in MAIL
            and task.named_provider
            and obs.provider
            and task.provider != obs.provider
            and scene in MAIL_SCENES
        ):
            scene = Scene.WINDOW
        if (
            intent.goal == G.WRITE_NOTE
            and scene == Scene.EDITOR
            and not task.history
            and re.search(
                r"\b(?:в новом блокноте|новый блокнот|открой блокнот)\b",
                clean(QUOTES.sub("", task.command)),
            )
        ):
            scene = Scene.WINDOW
        state = State(
            scene=scene,
            focus=obs.focus,
            signal=signal,
            active=bool(task.history),
            target=bool(slots.target),
            payload=bool(slots.content),
            order=slots.order,
            previous=intent.goal if task.history else None,
        )
        decision = self.router.plan(intent, state, task.history)
        if (
            not decision.steps
            or decision.goal != intent.goal
            or decision.steps != oracle(intent.goal, state, task.history)
        ):
            raise ValueError("Шаг выходит за рамки запроса.")
        self._decision = decision
        if task.demo:
            task.demo.trace.append([list(s.pair()) for s in decision.steps])
        return decision.steps

    def _step(self, obs, cancel, signal=Signal.IDLE):
        task = self.task
        if task.bound and obs.key and obs.key != task.bound:
            raise ValueError("Окно изменилось. Выбери его заново и повтори запрос.")
        step = self._plan(obs, signal)[0]
        checkpoint(cancel)
        goal, slots = task.intent.goal, task.intent.slots
        if obs.protected or step.op == A.LOGIN:
            return self._login()
        if step.op == A.DONE:
            return self._complete()
        if step.op == A.ASK:
            task.criterion = step.ref == R.CRITERION
            need = {"need": "screen"} if step.ref == R.WINDOW else {}
            return self._reply("ask", QUESTIONS[step.ref], "ask", **need)
        if step.op == A.DESCRIBE:
            target = next(iter(quoted(task.command)), "")
            if not obs.pixels and not any(
                n.label
                and n.enabled
                and (not target or canonical(n.label) == canonical(target))
                for n in obs.nodes
            ):
                return self._reply(
                    "ask", "Для чтения окна нужен снимок.", "ask", need="pixels"
                )
            return self._complete(obs.describe(target), "ask")
        if step.op in LAUNCH:
            return self._proposal(step, obs)
        if not obs.key:
            raise ValueError("Выбери окно для действия.")
        task.bound = obs.key
        if goal in (G.NEW_TAB, G.REOPEN, G.BROWSE_BACK) and obs.app not in BROWSERS:
            return self._reply(
                "ask", "Выбери окно браузера и повтори запрос.", "ask", need="screen"
            )
        if step.op in POINT:
            target = NAMES.get(step.ref, slots.target)
            ranked = self.ground.rank(obs, goal, step, target, task.command)
            checkpoint(cancel)
            if not ranked:
                self._plan(obs, Signal.MISSING)
                need = {} if obs.pixels else {"need": "pixels"}
                return self._reply(
                    "ask", f"Не вижу доступный элемент «{target}».", "ask", **need
                )
            if len(ranked) > 1 or not ranked[0].exact:
                self._plan(obs, Signal.AMBIGUOUS)
                task.options, task.choice_obs = ranked, obs
                choices = [description(c.node) for c in ranked]
                if len(set(choices)) < len(choices):
                    choices = [description(c.node, precision=True) for c in ranked]
                return self._reply(
                    "action",
                    "Уточни, какой элемент выбрать.",
                    "choose",
                    choices=choices,
                )
            return self._proposal(step, obs, ranked[0].node)
        return self._proposal(step, obs)

    def _proposal(self, step, obs, node=None, correction=None):
        task = self.task
        intent, op, ref = task.intent, step.op, step.ref
        validate(intent.goal, intent.slots)
        action = {"op": int(op), "arg": "", "label": "", "proof": ""}
        text = self._name(step)
        if op in POINT:
            if (
                not node
                or not node.enabled
                or node.sensitive
                or dangerous(node.label)
                or node not in obs.nodes
            ):
                raise ValueError("Элемент недоступен. Обнови окно.")
            if obs.risky and canonical(node.label) in ("yes", "ok", "next", "apply"):
                raise ValueError("Подтверди это решение в приложении самостоятельно.")
            if op == A.FOCUS and intent.goal == G.TYPE and intent.slots.target:
                if node.source == "uia" and node.role == "entry" and node.label:
                    task.field = node
                    action["target_box"] = list(node.box)
                elif intent.query is None or task.batch:
                    raise ValueError(
                        "Для этой последовательности нужно именованное поле Windows."
                    )
            action.update(
                op=int(A.DOUBLE if op == A.DOUBLE else A.CLICK),
                label=node.label,
                point=center(node),
                proof=node.source,
            )
            text = VERBS[op] + " · " + description(node)
        elif op == A.MAIL:
            action["arg"] = task.provider
        elif op == A.TYPE:
            if obs.focus not in (Focus.EDIT, Focus.SEARCH, Focus.SUBJECT):
                return self._reply(
                    "ask",
                    "Поставь курсор в поле ввода и скажи «продолжи».",
                    "ask",
                    need="screen",
                )
            if intent.goal == G.MAIL_QUERY and obs.focus != Focus.SEARCH:
                return self._reply(
                    "ask", "Выбери поле поиска по почте.", "ask", need="screen"
                )
            if obs.app in BROWSERS and re.match(
                r"^(?:javascript|vbscript|file|data|shell|ms-[\w-]+)\s*:",
                intent.slots.content.strip(),
                re.IGNORECASE,
            ):
                raise ValueError("Исполняемые адреса в браузере требуют ручного ввода.")
            if (
                intent.goal == G.TYPE
                and intent.slots.target
                and (task.field is not None or intent.query is None)
            ):
                node = task.field
                if not node or node not in obs.nodes:
                    raise ValueError(
                        "Выбранное поле изменилось. Проверь окно и повтори запрос."
                    )
                action.update(
                    proof="lesson-edit", label=node.label, target_box=list(node.box)
                )
            action["arg"] = intent.slots.content
        elif op in (A.KEY, A.COPY):
            key = KEYS.get(ref, intent.slots.shortcut)
            if key == "enter" and (
                obs.scene == Scene.DRAFT
                or obs.risky
                or (
                    obs.focus != Focus.SEARCH
                    and intent.goal != G.SEARCH
                    and any(
                        n.enabled
                        and n.role in ("button", "menu")
                        and dangerous(n.label)
                        for n in obs.nodes
                    )
                )
            ):
                raise ValueError(
                    "Enter может отправить данные. Нажми его самостоятельно."
                )
            if key == "ctrl+v" and obs.focus not in (Focus.EDIT, Focus.SEARCH):
                raise ValueError("Для вставки требуется активное поле ввода.")
            action.update(op=int(A.KEY), arg=key)
        elif op not in LAUNCH | {A.SCROLL_DOWN, A.SCROLL_UP}:
            raise ValueError("Недоступная операция.")
        tail = self._decision.steps[1:]
        check = bool(
            tail
            and tail[-1].op == A.CHECK
            and all(s.op in (A.CHECK, A.OBSERVE) for s in tail)
        )
        task.pending = Pending(
            step, obs, check, bool(tail and tail[0].op == A.OBSERVE), correction
        )
        return self._reply("action", text, "confirm", action=action)

    def _receive(self, obs, cancel):
        task = self.task
        p = task.waiting
        step, before = p.step, p.before
        if step.op not in LAUNCH and obs.key and obs.key != before.key:
            raise ValueError("Другое окно. Проверку остановила, действие не повторю.")
        if obs.protected:
            self._plan(obs)
            return self._login()
        if not obs.key or not self._expected(step, obs):
            self._plan(obs, Signal.STUCK)
            return self._reply(
                "ask",
                "Проверь результат в нужном окне, нажми F8 и скажи «продолжи».",
                "ask",
                need="screen",
            )
        checkpoint(cancel)
        task.waiting = None
        task.bound = obs.key
        task.history.append(step.op)
        if p.observe:
            task.history.append(A.OBSERVE)
        if not p.check:
            if p.correction:
                self.memory.update(*p.correction)
            return self._step(obs, cancel, Signal.CHANGED)
        task.history.append(A.CHECK)
        if task.demo:
            verified = task.demo.check(task.intent.goal, task.intent.slots)
        elif step.op in LAUNCH:
            verified = True  # _expected checked the target application
        elif step.op == A.SELECT_SORT:
            verified = obs.order == task.intent.slots.order
        elif step.op == A.COPY or (
            step.op == A.KEY and task.intent.slots.shortcut == "ctrl+c"
        ):
            # The snapshot deliberately does not read the user's clipboard.
            verified = False
        elif step.op == A.TYPE and task.field is not None:
            verified = obs.field_checked and task.field in obs.nodes
        elif obs.editor_checked and step.op in (A.TYPE, A.KEY):
            verified = before.focus == Focus.EDIT and (
                step.op == A.TYPE
                and obs.editor_checked == "typed"
                or step.op == A.KEY
                and task.intent.slots.shortcut == "ctrl+s"
                and obs.editor_checked == "saved"
            )
        elif step.op == A.TYPE:
            query = clean(task.intent.slots.content)
            verified = bool(query) and any(
                f" {query} " in f" {clean(n.label)} " and n not in before.nodes
                for n in obs.nodes
            )
        else:
            verified = before.signature != obs.signature
        if not verified:
            self._plan(obs, Signal.STUCK)
            self.task = None
            return self._reply(
                "action",
                "Шаг выполнен, но по окну результат не подтверждается. Проверь его вручную.",
                "unverified",
            )
        if p.correction:
            self.memory.update(*p.correction)
        return self._step(obs, cancel, Signal.CONFIRMED)

    def _expected(self, step, obs):
        """Check a semantic postcondition before moving to a dependent action."""
        task, op, ref = self.task, step.op, step.ref
        if op == A.BROWSER:
            return obs.app in BROWSERS and (
                task.intent.goal != G.SEARCH or obs.scene == Scene.BROWSER
            )
        if op == A.MAIL:
            return obs.scene in MAIL_SCENES and (
                not obs.provider or obs.provider == task.provider
            )
        if op == A.NOTEPAD:
            return obs.scene == Scene.EDITOR
        if op == A.EXPLORER:
            return obs.scene == Scene.FILES
        if op == A.CALC:
            return obs.calculator
        if op == A.CLICK and ref == R.INBOX:
            return obs.scene in (Scene.INBOX, Scene.SORT)
        if op == A.CLICK and ref == R.SORT:
            return obs.scene == Scene.SORT
        if op == A.OPEN_DRAFT:
            return obs.scene == Scene.DRAFT
        if op == A.FOCUS or ref in (R.CTRL_F, R.CTRL_L):
            if ref == R.SEARCH:
                return obs.focus == Focus.SEARCH and obs.scene in MAIL_SCENES
            if ref == R.BODY:
                return obs.scene == Scene.DRAFT and obs.focus == Focus.EDIT
            return obs.focus in (Focus.EDIT, Focus.SEARCH, Focus.SUBJECT)
        if op == A.TYPE and task.intent.goal == G.MAIL_QUERY:
            return obs.focus == Focus.SEARCH and obs.scene in MAIL_SCENES
        if op == A.TYPE and task.intent.goal == G.SEARCH:
            return obs.scene == Scene.BROWSER and obs.focus in (
                Focus.SEARCH,
                Focus.EDIT,
            )
        return True

    def _complete(self, text="Результат проверен по выбранному окну.", route="action"):
        task = self.task
        if task.demo and not task.history:
            task.demo.check(task.intent.goal, task.intent.slots)
        if len(task.requests) > 1:
            task.requests.pop(0)
            task.field = None
            task.history.clear()
            return None
        if task.demo:
            text = "Демо завершено. Результат проверен на учебных письмах."
        self.task = None
        return self._reply(route, text)
