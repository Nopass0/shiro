"""Explicit user lessons. Store validated goals and slots, never executable text."""

from __future__ import annotations

import itertools
import re
import unicodedata
from dataclasses import replace

from .goals import Slots, split_requests
from .language import QUOTES, clean, quoted
from .lesson_program import PARAM, TEXT, compile_steps, derive
from .memory import TEACHABLE, safe, sensitive
from .plan_tokens import Goal as G
from .plan_tokens import State
from .router import normalized, trim

# This is a subset of desktop::safe_key. Alt+Tab would leave the selected window.
KEYS = frozenset(
    [
        "ctrl+a",
        "ctrl+c",
        "ctrl+f",
        "ctrl+l",
        "ctrl+t",
        "ctrl+shift+t",
        "ctrl+s",
        "ctrl+v",
        "ctrl+z",
        "ctrl+y",
        "alt+left",
        "esc",
        "enter",
        "tab",
        "f5",
        "up",
        "down",
        "left",
        "right",
        "space",
        "home",
        "end",
        "pageup",
        "pagedown",
    ]
)
POINT = {G.CLICK, G.DOUBLE, G.SELECT}

# Do not automate the final commit, authentication, or permission changes.
DANGER = re.compile(
    r"\b(?:отправ(?:ь|ить|ка|ляем|лять)|переслать|оплат\w*|плат[её]ж\w*|купить|покупк\w*|"
    r"заказ(?:ать)?|удал\w*|очист\w*|стереть|сотри|установить|скачать|загрузить|"
    r"подтверд\w*|подтверждени\w*|соглас\w*|разреш\w*|принять|опубликовать|поделиться|"
    r"выполнить|запустить|от имени администратора|сбросить|форматир\w*|перезагрузить|"
    r"перевести|подписать|завершить|войти|выйти|авториз\w*|парол\w*|"
    r"send|submit|forward message|purchase|pay|buy|checkout|order now|delete|erase|"
    r"remove|uninstall|install|download|upload|accept|allow|approve|confirm|publish|"
    r"share|transfer|sign in|sign out|login|log in|password|grant|authorize|run|execute|restart)\b"
)
UNSAFE_QUERY = re.compile(
    r"(?i)^(?:[a-z][a-z0-9+.-]*:|[/\\]|www\.|\S+\.\w{2,}(?:[/#?]|$))"
)


def printable(text):
    return isinstance(text, str) and not any(
        unicodedata.category(ch) in ("Cc", "Cf", "Cs", "Zl", "Zp") for ch in text
    )


def dangerous(label):
    if not printable(label) or sensitive(label):
        return True
    normalized = clean(label)
    return bool(DANGER.search(normalized))


def validate(goal, slots: Slots, *, lesson=False):
    """Check the user-supplied slots once on binding and again after substitution."""
    if lesson and goal not in TEACHABLE:
        raise ValueError("Эта команда не подходит для навыка.")
    for s in (slots.target, slots.content, slots.shortcut):
        if s:
            safe(s, 300 if lesson else 600)
            if not printable(s):
                raise ValueError("Убери управляющие символы из текста.")
    if slots.target and dangerous(slots.target):
        raise ValueError("Такое действие оставлю тебе. Выбери безопасную цель.")
    if goal == G.KEY and slots.shortcut not in KEYS:
        raise ValueError("Это сочетание клавиш недоступно для выбранного окна.")
    if goal == G.SEARCH and UNSAFE_QUERY.match(slots.content.strip()):
        raise ValueError("Для поиска введи слова без адреса или команды.")
    if lesson:
        if (
            (goal in POINT and not clean(slots.target))
            or (goal in TEXT and not slots.content)
            or (goal == G.SORT_MAIL and not slots.order)
        ):
            raise ValueError(
                "Укажи цель, текст или порядок сортировки для каждого шага."
            )
        if (
            "{" in slots.target
            or "}" in slots.target
            or re.search("[{}]", PARAM.sub("", slots.content))
            or re.search("[{}]", slots.shortcut)
            or (goal not in TEXT and PARAM.search(slots.content))
        ):
            raise ValueError(
                "Пиши параметр строчными буквами в фигурных скобках только в тексте для ввода."
            )


class Skills:
    def __init__(self, router, memory):
        self.router, self.memory = router, memory

    def plan_lesson(self, steps):
        if isinstance(steps, str):
            steps = steps.strip().splitlines()
        if not isinstance(steps, (tuple, list)) or not 1 <= len(steps) <= 8:
            raise ValueError("Для навыка нужно от одного до восьми шагов.")
        parts = []
        for line in steps:
            for request in split_requests(safe(line, 1000)):
                if len(parts) == 8:
                    raise ValueError("Для навыка нужно от одного до восьми шагов.")
                intent = self.router.interpret(
                    request, State(previous=parts[-1][0] if parts else None)
                )
                validate(intent.goal, intent.slots, lesson=True)
                parts.append((intent.goal, intent.slots))
        return parts

    def suggest(self, a, b):
        lines, program = derive(self.router, a, b)
        if compile_steps(self.plan_lesson(lines)) != program:
            raise ValueError("Повторное чтение изменило шаги. Уточни названия команд.")
        return lines, program.labels

    def teach(self, name, steps, *, alias=False):
        name = safe(name, 90)
        if (
            not printable(name)
            or quoted(name)
            or len(split_requests(name)) != 1
            or re.match(
                r"^(?:стоп|стой|пауза|продолж\w*|дальше|не|нет|никогда|как|почему|что|если|да|отмена|подожди|отмени|stop)\b",
                trim(clean(name)),
            )
            or self.router.interpret(name).goal
            in (G.WAIT, G.STOP, G.LEARN, G.REMEMBER, G.RECALL, G.FORGET)
        ):
            raise ValueError("Дай навыку отдельное название без служебных команд.")
        parts = self.plan_lesson(steps)
        compile_steps(parts)
        if alias and len(parts) != 1:
            raise ValueError("Для синонима нужна одна команда.")
        return self.memory.put_skill(name, parts)

    def resolve(self, text, intent):
        """Only a complete trigger phrase can invoke a skill. No fuzzy execution."""
        if intent.goal in (
            G.STOP,
            G.WAIT,
            G.NEXT,
            G.LEARN,
            G.REMEMBER,
            G.RECALL,
            G.FORGET,
        ):
            return None
        if re.match(
            r"^(?:не|нет|никогда|как|почему|что|если)\b", trim(normalized(text))
        ):
            return None
        call = re.sub(
            r"^(?:(?:запусти|выполни|включи|примени)\s+)?(?:команду|навык)\s+",
            "",
            text.strip(),
            flags=re.IGNORECASE,
        )
        # Only accept a contiguous quoted suffix. In "skill «x» and click"
        # the tail disqualifies the whole call. Slots never become commands.
        quoted_at = list(QUOTES.finditer(call))
        head = call if not quoted_at else call[: quoted_at[0].start()]
        head = head.strip(" ,.!?")
        args = quoted(call)
        if quoted_at:
            if call[quoted_at[-1].end() :].strip(" .!?"):
                return None
            if any(
                call[a.end() : b.start()].strip(" ,")
                for a, b in itertools.pairwise(quoted_at)
            ):
                return None
        if not head:
            if call == text.strip() or not args:
                return None
            head = args.pop(0)
        if not head:
            return None
        route = self.memory.recall_skill(head, args)
        if not route:
            return None
        if not 1 <= len(route) <= 8:
            raise ValueError("Некорректная длина навыка.")
        result = []
        for goal, slots in route:
            validate(goal, slots, lesson=True)
            result.append(
                replace(intent, query=None, goal=goal, slots=slots, vector=None)
            )
        return result
