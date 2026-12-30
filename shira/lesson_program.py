"""Small immutable programs of literal spans and integer user-input references.

Only the *content* field may contain references. There is no evaluator, parser
of substitutions, or expansion through a second pass. No inferred lesson is
stored by this module.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, replace

from .language import QUOTES, clean
from .plan_tokens import Goal, Order

LABEL = re.compile(r"[а-яёa-z][а-яёa-z0-9_]{0,23}\Z")
PARAM = re.compile(r"\{([а-яёa-z][а-яёa-z0-9_]{0,23})\}")
NAMES = 8
LIMIT = 300
MAX_TOKENS = 32
TEXT = {Goal.TYPE, Goal.DRAFT, Goal.WRITE_NOTE, Goal.FIND, Goal.SEARCH, Goal.MAIL_QUERY}


def signature(title, raw):
    data = title.encode("utf-8") + b"\0" + raw.encode("utf-8")
    return hashlib.sha256(data).hexdigest()


def fragments(s):
    at = 0
    for count, token in enumerate(PARAM.finditer(s), 1):
        if count > MAX_TOKENS:
            raise ValueError("В одном поле допускается до 32 подстановок.")
        literal = s[at : token.start()]
        if "{" in literal or "}" in literal:
            raise ValueError("Проверь фигурные скобки и названия параметров.")
        if literal:
            yield False, literal
        yield True, token[1]
        at = token.end()
    tail = s[at:]
    if "{" in tail or "}" in tail:
        raise ValueError(
            "Параметр в фигурных скобках должен начинаться со строчной буквы."
        )
    if tail:
        yield False, tail


@dataclass(frozen=True)
class Program:
    labels: tuple[str, ...]
    steps: tuple

    def bind(self, args):
        from .memory import safe
        from .skills import printable, validate

        if not isinstance(args, (list, tuple)) or len(args) != len(self.labels):
            if self.labels:
                raise ValueError(
                    "Заполни по порядку поля «" + "», «".join(self.labels) + "»."
                )
            raise ValueError("Для этого навыка не нужны дополнительные значения.")
        values = []
        for name, value in zip(self.labels, args):
            if not printable(value) or "{" in value or "}" in value:
                raise ValueError(
                    f"Убери управляющие символы и фигурные скобки из поля «{name}»."
                )
            safe(value, LIMIT)
            values.append(value)
        result = []
        for goal, slots, code in self.steps:
            if code:
                content = "".join(values[x] if type(x) is int else x for x in code)
                slots = replace(slots, content=content)
            validate(goal, slots, lesson=True)
            result.append((goal, slots))
        return result


def compile_steps(parts):
    from .skills import validate

    if not 1 <= len(parts) <= 8:
        raise ValueError("Для навыка нужно от одного до восьми шагов.")
    labels = {}
    rows = []
    for goal, slots in parts:
        validate(goal, slots, lesson=True)
        code = []
        for variable, word in fragments(slots.content):
            if variable:
                if goal not in TEXT:
                    raise ValueError("Подстановка возможна только в тексте.")
                code.append(labels.setdefault(word, len(labels)))
            else:
                code.append(word)
        if len(labels) > NAMES:
            raise ValueError("Используй не более восьми разных параметров.")
        rows.append((goal, slots, tuple(code)))
    return Program(tuple(labels), tuple(rows))


def restore(raw):
    import json

    from .goals import Slots

    if not isinstance(raw, str) or len(raw) > 20000:
        raise ValueError("Повреждён навык.")
    try:
        entries = json.loads(raw)
        if not isinstance(entries, list) or not 1 <= len(entries) <= 8:
            raise ValueError
        parts = []
        for entry in entries:
            if not isinstance(entry, list) or len(entry) != 5:
                raise ValueError
            action, target, body, key, order = entry
            if (
                type(action) is not int
                or type(order) is not int
                or not all(isinstance(x, str) for x in (target, body, key))
            ):
                raise ValueError
            parts.append((Goal(action), Slots(target, body, key, Order(order))))
        return compile_steps(parts)
    except (ValueError, TypeError, RecursionError) as exc:
        raise ValueError(
            "Не удалось прочитать сохранённый навык. Обучи его заново."
        ) from exc


def _label(target, used):
    stem = "_".join(clean(target).split())[:20]
    if not LABEL.fullmatch(stem):
        stem = "текст"
    name = stem
    i = 1
    while name in used:
        i += 1
        name = f"{stem}_{i}"
    return name


def _combine(left, right, sources):
    """Acyclic two-tape transducer. Reuse only anchors established in another
    field. Entire differences with no such cover become a single free input.
    Cap search work and reject competing segmentations with the same cost.
    """
    if not sources:
        return None
    best = {(0, 0): (0, "", False)}
    layers = [[] for _ in range(len(left) + len(right) + 1)]
    layers[0].append((0, 0))

    def visit(i, j, cost, string, tie):
        k = (i, j)
        prev = best.get(k)
        if prev is None:
            if len(best) >= 4096:
                raise ValueError("Раздели длинную подстановку на два поля.")
            layers[i + j].append(k)
        if prev is None or cost < prev[0]:
            best[k] = (cost, string, tie)
        elif cost == prev[0] and (tie or prev[1] != string):
            best[k] = (cost, prev[1], True)

    for layer in layers:
        for i, j in layer:
            used, text, tie = best[i, j]
            if i < len(left) and j < len(right) and left[i] == right[j]:
                visit(i + 1, j + 1, used, text + left[i], tie)
            for (a, b), name in sources.items():
                if left.startswith(a, i) and right.startswith(b, j):
                    # Prefer covering a larger varying span, then fewer references.
                    visit(
                        i + len(a),
                        j + len(b),
                        used + 1 - (len(a) + len(b)) * 64,
                        text + "{" + name + "}",
                        tie,
                    )
    answer = best.get((len(left), len(right)))
    if not answer or answer[2]:
        return None
    return answer[1]


def derive(router, example_a, example_b):
    """Parameterize only complete data fields, holding all opcodes fixed.
    A proposed template must reproduce both original typed programs exactly.
    """
    from .memory import safe
    from .skills import printable, validate

    if not all(
        isinstance(d, list) and 1 <= len(d) <= 8 for d in (example_a, example_b)
    ) or len(example_a) != len(example_b):
        raise ValueError(
            "Укажи от одного до восьми шагов в каждом примере в одном порядке."
        )
    raw = []
    compiled = [[], []]
    anchors = {}
    for line_no, (a, b) in enumerate(zip(example_a, example_b), 1):
        for line in (a, b):
            safe(line, 1000)
            if not printable(line) or "{" in line or "}" in line:
                raise ValueError(
                    "В примерах нужны реальные значения без фигурных скобок."
                )
        pair = []
        for side, line in enumerate((a, b)):
            from .goals import split_requests

            if len(split_requests(line)) != 1:
                raise ValueError("В примерах пиши по одной команде на строку.")
            intent = router.interpret(line)
            validate(intent.goal, intent.slots, lesson=True)
            pair.append((intent.goal, intent.slots))
            compiled[side].append(pair[-1])
        (ga, x), (gb, y) = pair
        msg = f"Шаг {line_no}. Оставь одинаковые команды и названия полей, изменяй только текст в кавычках."
        if ga != gb or replace(x, content=y.content) != y:
            raise ValueError(msg)
        if a == b:
            raw.append((a, None))
            continue
        if ga not in TEXT or x.content == y.content:
            raise ValueError(msg)

        def unique(line, value, error=msg):
            matches = [
                m
                for m in QUOTES.finditer(line)
                if next(z for z in m.groups() if z is not None) == value
            ]
            if len(matches) != 1:
                raise ValueError(error)
            match = matches[0]
            return line[: match.start()], line[match.end() :]

        head, tail = unique(a, x.content)
        if (head, tail) != unique(b, y.content):
            raise ValueError(msg)
        key = x.content, y.content
        raw.append(((head, tail), key))
        anchors.setdefault(key, x.target)
    if not anchors:
        raise ValueError("Измени значения в кавычках во втором примере.")
    sources = {}
    expansions = {}
    # A longer composition may use two shorter fields even when it came first.
    for k in sorted(anchors, key=lambda k: len(k[0]) + len(k[1])):
        pattern = _combine(*k, sources)
        if pattern is None:
            label = _label(anchors[k], set(sources.values()))
            sources[k] = label
            pattern = "{" + label + "}"
        expansions[k] = pattern
    lines = []
    for location, key in raw:
        if key is None:
            lines.append(location)
        else:
            head, tail = location
            lines.append(head + "«" + expansions[key] + "»" + tail)
    if len("\n".join(lines)) > 1900:
        raise ValueError("Сократи два примера.")
    proposed = []
    for (goal, slots), (_, key) in zip(compiled[0], raw):
        proposed.append(
            (goal, replace(slots, content=expansions[key]) if key else slots)
        )
    program = compile_steps(proposed)
    lookup = {name: key for key, name in sources.items()}
    for i in (0, 1):
        if program.bind([lookup[name][i] for name in program.labels]) != compiled[i]:
            raise ValueError("Не удалось проверить каждый шаг на обоих примерах.")
    return lines, program
