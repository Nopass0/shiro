"""Training-only Russian parallel corpus with word alignment for masked prediction."""

from __future__ import annotations
import numpy as np
import re
from itertools import product
from shira.phrasing import (
    ACTS,
    NOUNS,
    CASES,
    LENGTH,
    MASK,
    PAD,
    STYLE,
    SUBJECTS,
    Message,
    surface,
)


def parallel(m, inflect=True, share=False):
    """One supervised alignment of words. This function is never shipped."""
    if not m.valid():
        raise ValueError(m)
    f, b = m.formal, m.brief
    scheduled = m.clock >= 0 or m.day != 0
    words = [PAD] * LENGTH

    def place(start, end, phrase):
        w = re.findall(r"\$\w+|[а-яё]+(?:-[а-яё]+)?|[.,?!]", phrase)
        assert len(w) <= end - start, (phrase, w, m)
        words[start : start + len(w)] = w

    if m.hello:
        place(0, 2, "здравствуйте!" if f else "привет!")
    if m.sorry:
        place(
            2,
            6,
            ("прошу прощения." if not b else "извините.")
            if f
            else ("прости." if b else "извини, пожалуйста."),
        )
    a = ACTS[m.act]
    s = SUBJECTS[m.topic]
    goal = NOUNS.get(s, "- - - - - x").split()
    nom, gen, dat, acc, prep, g = goal
    if inflect:
        nom, acc, prep = CASES
    p = "."
    main = ""
    shift = False
    if a == "late":
        main = "опоздаю" if b else "я задержусь"
        if m.delay:
            main += " на"
    if a == "propose":
        if s in ("meeting", "call"):
            main = (
                ("встретимся" if s == "meeting" else "созвонимся")
                if b
                else (
                    "предлагаю встретиться"
                    if s == "meeting"
                    else "предлагаю созвониться"
                )
            )
        else:
            main = ("проведём " if b else "предлагаю провести ") + acc
        p = "?" if b else "."
    if a == "postpone":
        main = ("перенесём " if b else "можно перенести ") + acc
        shift = True
        p = "?"
    if a == "moved":
        main = nom + " " + {"f": "перенесена", "n": "перенесено", "m": "перенесён"}[g]
        if not b:
            main = "сообщаю, что " + main
        shift = True
    if a == "confirm":
        main = "подтверждаю " + acc if b else "подтверждаю, что буду на " + prep
    if a == "decline":
        if s == "call":
            main = "не смогу созвониться"
        elif s == "meeting":
            main = "не смогу встретиться"
        else:
            main = "не смогу прийти на " + acc
        if not b:
            main = "к сожалению, " + main
    if a == "cancel":
        main = ("отменяю " if b else "мне придётся отменить ") + acc
    if a == "remind":
        main = "напоминаю о " + prep
    if a == "request":
        main = (
            ("пришлите" if f else "пришли") + (", пожалуйста, " if not b else " ") + acc
        )
    if a == "ready":
        main = nom + " " + {"f": "готова", "n": "готово", "m": "готов"}[g]
    if a == "received":
        main = nom + " " + {"f": "получена", "n": "получено", "m": "получен"}[g]
        if not b:
            main = "подтверждаю, что " + main
    if a == "thank":
        main = ("спасибо за " if b else "большое спасибо за ") + acc
    if a == "away":
        main = "буду на связи" if scheduled or m.delay else "сейчас не на связи"
        if not b and (scheduled or m.delay):
            main = "сейчас не на связи. " + main
    if a == "callback":
        main = "перезвоню" if b else "я " + ("вам" if f else "тебе") + " перезвоню"
    if a == "acknowledge":
        main = "хорошо" if b else "хорошо, договорились"
    if m.delay and a != "late":
        main += " через"
    if share and a in ("moved", "ready", "received"):
        main = main.rsplit(" ", 1)[0] + " $" + a
    assert main
    place(6, 18, main)
    if m.delay:
        place(18, 19, "$delay")
    if m.day:
        place(19, 21, ("на " if shift else "в " if m.day >= 4 else "") + "$day")
    if m.clock >= 0:
        place(21, 23, ("на " if shift and not m.day else "в ") + "$time")
    place(23, 24, p)
    if m.thanks and a != "thank":
        if b:
            place(24, 30, "спасибо!")
        elif a in ("late", "cancel", "away", "decline", "moved"):
            place(24, 30, "спасибо за понимание.")
        else:
            place(24, 30, "спасибо вам!" if f else "спасибо тебе!")
    if m.check:
        if a in ("propose", "postpone", "moved", "confirm", "remind", "callback"):
            place(30, LENGTH, "вам удобно?" if f else "тебе удобно?")
        else:
            place(
                30,
                LENGTH,
                "дайте знать, пожалуйста." if f else "дай знать, пожалуйста.",
            )
    assert surface(m, words), (words, m)
    return tuple(words)


def frames():
    for a, s, d, t, n in product(
        range(1, len(ACTS)), range(len(SUBJECTS)), (0, 1, 7), (-1, 610), (0, 24)
    ):
        m = Message(a, s, d, t, n)
        if not m.valid():
            continue
        for bits in product((False, True), repeat=len(STYLE)):
            yield Message(a, s, d, t, n, *bits)


def examples(inflect=True, share=False):
    plans = list(frames())
    pairs = [parallel(q, inflect, share) for q in plans]
    vocab = (PAD, MASK, *sorted(set(w for words in pairs for w in words) - {PAD, MASK}))
    index = {v: i for i, v in enumerate(vocab)}
    return (
        plans,
        np.array([q.vector(share) for q in plans], np.int32),
        np.array([[index[w] for w in words] for words in pairs], np.int16),
        vocab,
    )


def split(plans, blocked=False):
    """Group all styles for each semantic pattern and noun before splitting.

    Withhold entire event/act combinations, except where the surface action
    would never occur in training (e.g. meeting -> встретиться).
    """
    unseen = {
        "confirm": "lesson",
        "cancel": "interview",
        "propose": "session",
        "remind": "demo",
        "postpone": "call",
        "decline": "interview",
        "moved": "session",
        "ready": "budget",
        "request": "slides",
        "received": "photo",
        "thank": "invoice",
    }
    if blocked:
        # Hide every identity and parameter value for a combination of
        # sentence type, information density and explicit style requests.
        def bucket(m):
            code = (
                m.act * 3721
                + int(bool(m.day)) * 147
                + int(m.day >= 4) * 113
                + int(m.clock >= 0) * 337
                + int(m.delay > 0) * 17
                + sum(getattr(m, n) << i for i, n in enumerate(STYLE)) * 251
            )
            # A small integer permutation. Identical semantic inputs stay together.
            return ((code * 196613 + 325007) ^ (code * 3323)) % 19

        return np.array(
            [2 if bucket(m) < 3 else 1 if bucket(m) == 3 else 0 for m in plans]
        )
    # Shift individual style combinations to development. For unsupported noun cases
    # the token that would be needed must still appear in train.
    return np.array(
        [
            2
            if unseen.get(ACTS[m.act]) == SUBJECTS[m.topic]
            else 1
            if (
                m.day * 5
                + m.clock * 7
                + m.act * 61
                + m.topic * 101
                + m.delay * 3
                + sum(getattr(m, n) << i for i, n in enumerate(STYLE)) * 17
            )
            % 13
            == 8
            else 0
            for m in plans
        ]
    )


if __name__ == "__main__":
    ps, x, y, v = examples()
    bins = split(ps)
    print(x.shape, y.shape, len(v), np.bincount(bins), len(set(map(tuple, y))))
    print(
        "no support",
        [(i, v[i]) for i in set(y[bins == 2].flat) - set(y[bins == 0].flat)],
    )
