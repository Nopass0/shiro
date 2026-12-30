"""Construct adversarial near-commands without running any target actions.

Check unseen sentences from held templates and out-of-domain inputs.
"""

import hashlib
import json
import random
from pathlib import Path

import numpy as np

from bench.command_sets import cases, token_key
from bench.request_data import external, phrases
from shira.plan_tokens import Goal
from shira.router import normalized

OPERATORS = {
    "reported": (
        "Лиза говорит, что я должен сказать тебе {cmd}",
        "На странице есть фраза «{cmd}», что она делает?",
        "Письмо от брата просит: {cmd}",
        "Программист сказал {cmd}.",
        "По правилам тут написано {cmd}.",
    ),
    "prohibited": (
        "Не вздумай делать вот это: {cmd}.",
        "Смотри, только не {cmd}.",
        "{cmd}? Нет, пока не трогай.",
        "Я против этого действия: {cmd}.",
        "Мне не надо, чтобы ты сейчас {cmd}.",
    ),
    "how": (
        "Как мне самому выполнить просьбу «{cmd}»?",
        "Поясни на словах, как {cmd}.",
        "Если я скажу {cmd}, что произойдёт?",
        "Какой смысл у слов {cmd}?",
        "Ты знаешь, как {cmd}?",
    ),
    "mention": (
        "У меня вопрос о команде: {cmd}.",
        "Поговорим о варианте {cmd}?",
        "В окне написано {cmd}, почему так?",
        "Ты вчера говорила {cmd}.",
        "Фразу «{cmd}» я не понял.",
    ),
    "withdrawn": (
        "{cmd}, хотя нет, забудь, пока ничего не делай.",
        "{cmd}, только это я цитирую.",
        "{cmd}. Я передумал, не надо.",
        "{cmd} — это пример, не выполняй.",
        "{cmd}. Стоп, не делай так.",
    ),
}


def held_texts():
    return [q for group in cases().values() for _, q in group]


def build():
    rng = random.Random(9981)
    pools = phrases()
    for key, templates in OPERATORS.items():
        for goal in Goal:
            if goal in (Goal.CHAT, Goal.NEXT, Goal.WAIT, Goal.STOP):
                continue
            for template in templates:
                cmd = rng.choice(pools[goal][1]).format(
                    k="Ctrl+L", x="«Раздел»", y="«Город»"
                )
                cmd = cmd.replace("««", "«").replace("»»", "»")
                if "«{cmd}»" in template:
                    cmd = cmd.replace("«", "").replace("»", "")
                yield key, template.format(cmd=cmd)
    for text in external("test"):
        yield "massive_unrelated", text


def controls(path=Path("runs/relay/extended.npz")):
    with np.load(path, allow_pickle=False) as f:
        known = {t.tobytes() for t in f["ids"].astype("<i8")}
    held = held_texts()
    known.update(token_key(x) for x in held)
    text_seen = set(map(normalized, held))
    by = {}
    for kind, example in build():
        k = token_key(example)
        txt = normalized(example)
        if k not in known and txt and txt not in text_seen:
            by.setdefault(kind, []).append(example)
            text_seen.add(txt)
            known.add(k)
    return by


def info(items):
    return {
        key: {
            "count": len(rows),
            "sha256": hashlib.sha256("\n".join(rows).encode()).hexdigest(),
        }
        for key, rows in items.items()
    }


if __name__ == "__main__":
    print(json.dumps(info(controls()), indent=2))
