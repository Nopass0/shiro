"""Local parser for a typed request, never for instructions scraped from a page.

A plan is a proposal. This module cannot capture, click, type, open, save or
send anything. The selected-window policy remains responsible for each target.
"""

from __future__ import annotations

import math
import re
from pathlib import Path

from .brief_model import Reader
from .brief_screen import SCREEN_GOALS, SCROLL, TARGET, command, commands, prohibited
from .brief_shift import ASK, MILESTONES, SHIFT, SHIFT_ENDS, Scope, has
from .brief_slots import NAMES, clean, extract, name
from .skills import printable

ALLOWED_ENDS = SHIFT_ENDS
MAX_REQUEST = 3600
MAX_CLARIFICATION = 700
MAX_SCREEN = 8
AMBIGUOUS = re.compile(
    r"\b(?:либо|или|не знаю|не помню|не определил\w*|какой угодно|не решил\w*)\b"
)
EXTRA = re.compile(
    r"\b(?:а заодно|плюс еще|заодно|подскажи|позвони|отметь себе|распечатай|"
    r"забронируй|напиши мне|скопируй в|создай еще|переименуй|сравни с|составь договор|"
    r"выпиши|обнови запись|закажи|выдай|продай|включи таймер|конвертируй|доработай)\b"
)
HEAD = re.compile(
    r"(?:назови (?:документ|отч[её]т)|(?:заголовок|название отч[её]та)\s*(?:—|[:=]))\s*([^.!?,;\n]+)",
    re.IGNORECASE,
)


def _empty(
    kind="unknown", *, question="Это поручение выходит за пределы доступных действий."
):
    return {
        "kind": kind,
        "status": "unsupported",
        "steps": [],
        "vars": {},
        "params": {"send": False},
        "end": 0,
        "missing": [],
        "conflicts": [],
        "question": question,
        "confidence": 0.0,
        "evidence": {},
    }


def _safe(text, limit):
    return (
        isinstance(text, str)
        and len(text) <= limit
        and printable(re.sub(r"[\r\n\t]", " ", text))
        and not prohibited(text)
        and text.count("«") + text.count('"') + text.count("“") <= 60
        and len(text.split()) <= 480
    )


def _strength(probs):
    return (
        round(math.exp(sum(math.log(max(x, 1e-5)) for x in probs) / len(probs)), 5)
        if probs
        else 0.0
    )


def _screen(text, reader):
    chunks = list(commands(text))
    if not 1 <= len(chunks) <= MAX_SCREEN:
        return _empty("screen")
    items, scores = [], []
    for phrase in chunks:
        parsed = command(phrase, reader)
        if not parsed:
            answer = _empty("screen")
            if AMBIGUOUS.search(clean(phrase)) or has(
                clean(phrase), r"нажми|выбери|прокрути|найди"
            ):
                answer.update(
                    status="ask",
                    missing=["target"],
                    question="Уточни действие и одну видимую цель в выбранном окне.",
                )
            return answer
        item, score = parsed
        if item["goal"] not in SCREEN_GOALS:
            return _empty("screen")
        items.append(item)
        scores.append(score)
    answer = _empty("screen", question="")
    answer.update(
        status="ready",
        steps=[s["goal"] for s in items],
        params={"send": False, "screen": items},
        confidence=_strength(scores),
    )
    return answer


def _clarify(fields, scope, text, reader):
    update, scrubbed = extract(text)
    if update.touched:
        fields.merge(update)
    elif not has(
        clean(text),
        r"последн|статус|согласова|принят|сумм|скача|резерв|файл|письм|книг|вложен",
    ):
        _, _, _, missing, conflicts = scope.resolve(fields)
        unresolved = set(missing + conflicts)
        if len(unresolved) == 1 and unresolved <= set(NAMES):
            k = next(iter(unresolved))
            value = text.strip(' \t\r\n«»“”".,!?')
            if (
                name(value, 45 if k == "project" else 60)
                and value[0].isupper()
                and clean(value) not in {"да", "согласен", "хорошо"}
            ):
                start = text.index(value)
                update.add(k, value, start, start + len(value))
                fields.merge(update)
                return
    scope.read(reader, scrubbed)


def _assessment(text, fields, scope):
    end, values, params, missing, conflicts = scope.resolve(fields)
    if scope.unsupported:
        return _empty("shift")
    result = _empty("shift")
    result.update(
        vars=values,
        params=params,
        evidence={k: v for k, v in fields.evidence.items() if k in values},
    )
    explicit_title = HEAD.search(text)
    if explicit_title and clean(explicit_title[1]) not in {
        clean(values.get("heading", "")),
        "«" + clean(values.get("heading", "")) + "»",
        "по образцу",
        "по форме",
        "по шаблону",
    }:
        conflicts.append("report")
    if end not in SHIFT_ENDS and not missing:
        missing.append("scope")
    if missing or conflicts:
        issue = (conflicts or missing)[0]
        question = ASK.get(issue, ASK["scope"])
        if conflicts:
            question = "Нашла противоречие. " + question
        result.update(
            status="ask",
            missing=missing,
            conflicts=sorted(set(conflicts)),
            question=question,
        )
        return result
    result.update(
        status="ready",
        question="",
        end=end,
        steps=[step for limit, step in MILESTONES if limit <= end],
        confidence=_strength(list(scope.found.values())),
    )
    return result


class Brief:
    """State-free interpreter. A follow-up is passed alongside the original text."""

    def __init__(self, models=Path("models")):
        self.reader = Reader(Path(models) / "brief.npz")

    def parse(self, request, *, clarification=""):
        if (
            not _safe(request, MAX_REQUEST)
            or not _safe(clarification, MAX_CLARIFICATION)
            or not request.strip()
        ):
            return _empty()
        try:
            fields, scrubbed = extract(request)
            normalized = clean(scrubbed)
            if not normalized or EXTRA.search(normalized):
                return _empty()
            direct = next(commands(request), "") if not fields.touched else ""
            if (
                not SHIFT.search(normalized)
                or TARGET.match(clean(direct))
                or SCROLL.match(clean(direct))
            ):
                if clarification.strip():
                    return _empty(
                        "screen", question="Повтори всю команду для выбранного окна."
                    )
                return _screen(request, self.reader)
            scope = Scope()
            scope.read(self.reader, scrubbed)
            if clarification.strip():
                if EXTRA.search(clean(clarification)):
                    return _empty("shift")
                _clarify(fields, scope, clarification, self.reader)
            return _assessment(request + "\n" + clarification, fields, scope)
        except ValueError:
            return _empty(question="Не удалось однозначно разобрать условие.")

    def shift(self, request, *, clarification=""):
        """Validate the exact milestone. Never round up an unknown end index."""
        plan = self.parse(request, clarification=clarification)
        end = plan["end"]
        if (
            plan["status"] != "ready"
            or plan["kind"] != "shift"
            or type(end) is not int
            or end not in SHIFT_ENDS
        ):
            raise ValueError(plan["question"] or "Это не поручение для учебной смены.")
        return dict(plan["vars"]), end

    def initial(self, request, *, clarification=""):
        """Only the complete local route is compatible with Shift.initial."""
        values, end = self.shift(request, clarification=clarification)
        if end != 46:
            raise ValueError("Запрошена только часть смены.")
        return values
