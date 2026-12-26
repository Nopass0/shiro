"""Token trajectories, including perturbations, follow-ups, and missing state."""

from __future__ import annotations

import json
import random
from collections import defaultdict
from dataclasses import replace
from pathlib import Path

import numpy as np

from .examples import TEMPLATES, VALUES, utterance
from .goals import order_of, query_ids
from .plan_tokens import Focus as F
from .plan_tokens import Goal as G
from .plan_tokens import Op as A
from .plan_tokens import Order, State, encode_steps, events
from .plan_tokens import Scene as W
from .plan_tokens import Signal as S
from .workflows import MAIL, oracle

EXTRA = {
    G.CLICK: (
        "нажми кнопку «{x}»|открыть {x}|щелчок по «{x}»|ты можешь выбрать {x}|тапни по «{x}»|перейти к {x}",
        "жми на «{x}»|ткни по значку «{x}»",
    ),
    G.DOUBLE: (
        "открыть {x} двойным кликом|щелкнуть 2 раза по «{x}»|дважды кликни мышкой по {x}",
        "левый двойной клик по {x}|открой двойным нажатием «{x}»",
    ),
    G.TYPE: (
        "внеси текст «{x}»|напиши в активное поле «{x}»|введи строку «{x}»|набери здесь «{x}»",
        "вставь сюда «{x}»|напечатай в поле «{x}»",
    ),
    G.KEY: (
        "ctrl+v|нажми ctrl+s|пожалуйста нажми кнопку Enter|вызови ctrl+z|применить клавиши ctrl+f",
        "клавиши Ctrl+Y|жми esc",
    ),
    G.OPEN_MAIL: (
        "открой электронную почту|запустить почту|заглянем в почту|перейти к почте|зайти в почтовый ящик",
        "зайди на сайт почты|покажи мой почтовый ящик",
    ),
    G.SORT_MAIL: (
        "сделай сортировку писем|почту отсортировать|расставь письма|отсортировать входящие|сделай порядок в письмах|почта сортировка|разбери входящие|почту по дате|упорядочить электронные письма",
        "наведи порядок в ящике|выстрой письма",
    ),
    G.ASK: (
        "расскажи что на моем экране|какие элементы есть в окне|прочти окно|покажи кнопки|найди кнопку «{x}»",
        "объясни что открыто|опиши это приложение",
    ),
    G.CHAT: (
        "почему так|какое у тебя мнение|помоги пожалуйста|мне интересно узнать|давай обсудим {x}|ты можешь рассказать мне о {x}|ты понимаешь {x}|когда появился {x}|что это такое|как решить задачу|сколько стоит {x}|это интересно|классный фильм|Привет, как тебя зовут?|я хочу с тобой поговорить",
        "поговорим немного|не знаю что делать|добрый день широ",
    ),
    G.STOP: (
        "не делай этого|отмени|не продолжай|всё останови|остановиться|замри|прекрати говорить|не нажимай ничего|закончить выполнение",
        "пожалуйста прервись|заканчивай",
    ),
    G.REMEMBER: (
        "записать в память {x}|запомни эту информацию {x}|добавь заметку «{x}»|запиши в заметки «{x}»",
        "сделай запись о {x}|добавить заметку «{x}»",
    ),
    G.RECALL: (
        "прочитай заметки|что помнишь про {x}|вспомни про {x}|покажи память|что в заметках|выведи заметки",
        "выведи информацию из памяти|память про {x}",
    ),
    G.FORGET: (
        "удалить из памяти «{x}»|удали заметку «{x}»|сотри эту запись «{x}»",
        "забудь запись «{x}»|забудь это",
    ),
    G.FIND: (
        "найди на странице «{x}»|найди в документе «{x}»|найди в окне «{x}»|поиск на странице «{x}»|отыщи текст «{x}»|find on page «{x}»|поиск слова «{x}» в окне",
        "поищи на странице «{x}»|найти в окне «{x}»",
    ),
    G.NEW_TAB: (
        "открой вкладку|новая вкладка|добавь вкладку|открой новую вкладку|создай пустую вкладку|new tab",
        "создать новую вкладку|давай ещё вкладку",
    ),
    G.WRITE_NOTE: (
        "напиши в блокноте «{x}»|открой блокнот с текстом «{x}»|запиши в блокнот «{x}»|введи в блокноте «{x}»|напечатай в блокноте «{x}»|создай в блокноте запись «{x}»",
        "напиши в новом блокноте «{x}»|блокнот с текстом «{x}»",
    ),
    G.FILES: (
        "проводник|запусти проводник|покажи мои файлы|открой проводник|открой мои документы|open explorer",
        "давай откроем проводник|открой программу проводник",
    ),
    G.CALCULATOR: (
        "включи калькулятор|запусти калькулятор|открой калькулятор|калькулятор|покажи калькулятор|open calculator",
        "открыть калькулятор windows|мне нужен калькулятор",
    ),
    G.COPY_ALL: (
        "выдели и скопируй всё|скопируй все|копировать весь текст|скопируй содержимое страницы|выдели весь текст и скопируй|скопируй весь документ|copy all",
        "скопируй весь текст в буфер обмена|копируй всё",
    ),
    G.REOPEN: (
        "верни закрытую вкладку|открой закрытую вкладку|восстанови вкладку|верни последнюю вкладку|reopen closed tab",
        "восстановить закрытую вкладку|снова открой закрытую вкладку",
    ),
    G.MAIL_QUERY: (
        "найди в почте «{x}»|поищи среди писем «{x}»|поиск по почте «{x}»|найди письма от «{x}»|найди в письмах «{x}»|search mail «{x}»",
        "отыщи в почте «{x}»|поищи письмо от «{x}»",
    ),
    G.DRAFT: (
        "создай черновик «{x}»|напиши черновик письма «{x}»|подготовь черновик с текстом «{x}»|начни черновик «{x}»|создать черновик «{x}»|подготовь письмо «{x}»",
        "сделай черновик «{x}»|новый черновик письма «{x}»",
    ),
    G.NEXT: (
        "продолжи задачу|что дальше|давай дальше|продолжай|дальше|следующий шаг|продолжи|продолжим|теперь дальше|я вошёл|авторизация готова|next step",
        "можешь продолжать|вошла в аккаунт|сделай следующий шаг",
    ),
    G.BROWSE_BACK: (
        "назад в браузере|вернись на предыдущую страницу|на страницу назад|вернись назад|go back",
        "предыдущая страница|назад на страницу",
    ),
    G.SELECT: (
        "выдели «{x}»|выбери файл «{x}»|выдели папку «{x}»|выдели строку «{x}»|отметь «{x}»",
        "выделить «{x}»|отметь файл «{x}»",
    ),
    G.LEARN: (
        "хочу тебя научить|добавить навык|создай навык|научись новой команде|выучи команду «{x}»|научу тебя|запиши навык",
        "как тебя научить|давай выучим команду",
    ),
    G.PLAY: (
        "воспроизведи звук|проиграй звук|озвучь пример|подай сигнал|издай звук|покажи голос",
        "дай послушать голос|дай звуковой сигнал",
    ),
    G.NOTEBOOK: (
        "блокнот|открой блокнот|запусти блокнот|открой редактор блокнот|включи блокнот|новый блокнот|open notepad",
        "покажи мне блокнот|открыть блокнот",
    ),
}


def wording(rng, goal, valid):
    x = rng.choice(
        VALUES if not valid else ["Волга", "груша", "Псков", "пример 47", "финансы"]
    )
    if goal.name in TEMPLATES and (goal not in EXTRA or rng.random() < 0.60):
        text = utterance(rng, goal.name, valid)
    else:
        text = rng.choice(EXTRA[goal][int(valid)].split("|")).format(x=x)
        text = (
            rng.choice(["", "", "", "широ, ", "пожалуйста ", "можешь "])
            + text
            + rng.choice(["", "", "!", " пожалуйста"])
        )
    if goal == G.SORT_MAIL and not order_of(text):
        text += rng.choice(
            [
                "",
                " по дате",
                " по автору",
                " по отправителю",
                " сначала непрочитанные",
                " по времени",
            ]
        )
    return text


def states(rng, goal):
    prev = None
    if goal == G.NEXT:
        prev = rng.choice(
            [
                None,
                G.SORT_MAIL,
                G.SEARCH,
                G.FIND,
                G.WRITE_NOTE,
                G.DRAFT,
                G.MAIL_QUERY,
                G.COPY_ALL,
                G.TYPE,
                G.OPEN_MAIL,
            ]
        )
        goal = prev or G.NEXT
    elif rng.random() < 0.24:
        prev = rng.choice(list(G))
    scene = rng.choice(list(W))
    if goal in MAIL and rng.random() < 0.68:
        scene = rng.choice(
            [W.MAIL, W.BROWSER, W.LOGIN, W.SORT, W.INBOX, W.DESKTOP, W.DRAFT]
        )
    elif rng.random() < 0.45:
        scene = rng.choice([W.NONE, W.DESKTOP, W.WINDOW, W.BROWSER, W.EDITOR])
    focus = rng.choice(list(F)) if rng.random() < 0.43 else F.NONE
    signal = rng.choice(list(S)) if rng.random() < 0.34 else S.IDLE
    active = rng.random() < 0.46 or prev is not None and rng.random() < 0.8
    history = rng.choices(list(A), k=rng.randint(0, 5)) if active else []
    if active and rng.random() < 0.68:
        history.append(rng.choice([A.KEY, A.FOCUS, A.TYPE, A.OBSERVE, A.MAIL, A.CLICK]))
    return State(
        scene,
        focus,
        signal,
        Order.NONE,
        prev,
        rng.random() < 0.73,
        rng.random() < 0.86,
        active,
    ), history


def build(n, seed, valid):
    rng = random.Random(seed)
    result = []
    goals = list(G) + [
        G.SORT_MAIL,
        G.SORT_MAIL,
        G.SEARCH,
        G.TYPE,
        G.NEXT,
        G.NEXT,
        G.MAIL_QUERY,
        G.DRAFT,
        G.CLICK,
        G.CHAT,
    ]
    for i in range(n):
        goal = rng.choice(goals)
        text = wording(rng, goal, valid)
        state, history = states(rng, goal)
        state = replace(
            state, order=rng.choice(list(Order)) if goal == G.NEXT else order_of(text)
        )
        steps = oracle(goal, state, history)
        result.append(
            (
                query_ids(text),
                state.encode(),
                events(history),
                int(goal),
                encode_steps(steps),
            )
        )
    return [np.asarray(a, dtype=np.int64) for a in zip(*result)]


def web(split):
    raw = json.loads(
        Path(f"data/raw/web-multi_{split}_data.json").read_text(encoding="utf8")
    )
    mapping = {
        "click": A.CLICK,
        "hover": A.HOVER,
        "input": A.TYPE,
        "select_text": A.PICK,
        "enter": A.KEY,
        "copy": A.COPY,
        "answer": A.TALK,
    }
    series = defaultdict(list)
    for row in raw:
        name, idx = row["uid"].rsplit("_step_", 1)
        for a in row["actions_label"]:
            op = (
                A.SCROLL_UP
                if a["name"] == "scroll" and a["scroll"]["absolute"]["down"] < 0
                else (A.SCROLL_DOWN if a["name"] == "scroll" else mapping[a["name"]])
            )
            series[name].append((int(idx), op))
    seq = [
        [op for i, op in sorted(turns, key=lambda t: t[0])] for turns in series.values()
    ]
    pairs = [(events(row[:j]), int(row[j])) for row in seq for j in range(1, len(row))]
    return np.stack([p[0] for p in pairs]), np.asarray([p[1] for p in pairs]), len(seq)
