"""Synthetic instructions and inverse grounding examples from OS-Atlas Windows labels."""

from __future__ import annotations
from collections import Counter
import json, random, hashlib
from pathlib import Path
import numpy as np
from .language import (
    OPS,
    ROLES,
    CONCEPTS,
    Element,
    hash_ids,
    matrix,
    clean,
    FEATURE_COUNT,
)

TEMPLATES = {
    "CLICK": (
        "нажми {x}|кликни по кнопке {x}|открой {x}|выбери {x}|щелкни {x}|перейди в {x}|найди кнопку {x} и нажми|ткни в {x}|включи {x}|нажми на {x}|покажи вкладку {x}|клик {x}|click {x}|select {x}|choose {x}|open {x}|tap on {x}",
        "кликни по {x}|давай откроем {x}|нажми на значок {x}|click the {x} button",
    ),
    "DOUBLE": (
        "дважды нажми {x}|сделай двойной клик на {x}|кликни два раза по {x}|двойной щелчок {x}|два раза нажми {x}|double click {x}|double tap {x}",
        "щёлкни дважды на {x}|нажми на {x} два раза|double-click the icon {x}",
    ),
    "TYPE": (
        'введи «{v}» в поле {x}|напечатай «{v}»|впиши «{v}» в строку {x}|набери {v}|в поле «{x}» введи «{v}»|вставь «{v}» в поле «{x}»|type "{v}" into {x}|enter "{v}" in field {x}|введи текст {v}|введи {v}|напиши в поле {x} «{v}»',
        'набери «{v}» в графу {x}|введи в поле «{x}» текст «{v}»|type the words "{v}"',
    ),
    "SCROLL_DOWN": (
        "прокрути вниз|листай дальше|вниз|опустись ниже|пролистай страницу вниз|прокрути еще немного|ниже|scroll down|page down|прокрутка вниз",
        "прокрути страницу пониже|листай вниз еще|scroll further down",
    ),
    "SCROLL_UP": (
        "прокрути вверх|листай назад|вверх|поднимись выше|выше|пролистай страницу вверх|к началу страницы|scroll up|page up|прокрутка вверх",
        "листай немного выше|крути страницу вверх|please scroll up",
    ),
    "KEY": (
        "нажми {k}|клавиша {k}|на клавиатуре {k}|нажми сочетание {k}|{k}|press {k}|hit {k}|нажать {k}|прожми {k}|горячая клавиша {k}",
        "нажми на клавишу {k}|комбинация клавиш {k}|press the key {k}",
    ),
    "OPEN_BROWSER": (
        "открой браузер|запусти браузер|открой хром|открой chrome|включи браузер|открой веб браузер|нужен браузер|перейди в браузер|open browser|start chrome|launch the browser|запусти edge",
        "можешь запустить мой браузер|открой мне браузер|open the web browser",
    ),
    "OPEN_MAIL": (
        "открой почту|покажи почту|зайди в почтовый ящик|перейди в почту|хочу проверить почту|запусти почту|почта|покажи входящие|open mail|go to inbox|open my email|открой gmail|открой входящие",
        "открой мою электронную почту|зайди в почту|show me my inbox",
    ),
    "SORT_MAIL": (
        "рассортируй почту{c}|разбери письма{c}|отсортируй почту{c}|упорядочи входящие{c}|сортировка писем{c}|наведи порядок в почте{c}|рассортируй мою почту{c}|отсортируй письма{c}|открой почту и отсортируй письма{c}|sort mail{c}|organize the inbox{c}|sort emails{c}",
        "разложи письма в ящике{c}|можешь рассортировать мои входящие{c}|sort my inbox{c}",
    ),
    "SEARCH": (
        "найди {v}|поищи {v}|найди в интернете {v}|в поиске набери «{v}»|поищи «{v}»|искать {v}|ищи {v}|search for {v}|search {v}|look up {v}",
        'поищи в интернете «{v}»|найди информацию про {v}|please search for "{v}"',
    ),
    "WAIT": (
        "подожди|пауза|приостанови|постой|секунду|минутку|давай на паузу|wait|pause|hold on",
        "подожди чуть-чуть|давай сделаем паузу|wait please",
    ),
    "STOP": (
        "стоп|остановись|прекрати|замолчи|хватит|ничего не делай|останови все|не надо|перестань|отмени задачу|прервись|stop|cancel task|stop now",
        "срочно остановись|хватит говорить|stop everything",
    ),
    "ASK": (
        "что ты видишь|что на экране|где {x}|какие кнопки видны|посмотри на экран|опиши окно|что видно|что здесь открыто|опиши интерфейс|inspect screen|describe the screen|where is {x}",
        "что сейчас на экране|расскажи что видно в окне|what can you see on screen",
    ),
    "CHAT": (
        "привет|как дела|кто ты|спасибо|кто тебя создал|объясни {v}|расскажи про {v}|я люблю {v}|что такое {x}|давай поговорим|что ты умеешь|ты кто|почему {v}|сколько будет {v}|как работает {x}|как открыть {x}|куда нажать|напиши историю про {v}|hello|what is {x}|tell me about {v}|представься|придумай {v}|как ты|мне грустно|широ",
        "добрый вечер|чем ты можешь помочь|как ты устроена|здравствуй|расскажи о себе|как сделать {v}|who are you",
    ),
    "CHESS": (
        "сыграем в шахматы|найди шахматный ход|ход в шахматах|шахматы {m}|мой ход {m}|ответь на {m}|позиция fen {m}|play chess|chess move {m}|лучшая шахматная стратегия",
        "давай в шахматы|какой ход в шахматах лучше|your chess move",
    ),
    "REMEMBER": (
        "запомни {v}|запиши в память {v}|сохрани в памяти {v}|запомни что {v}|remember {v}|сделай заметку {v}",
        "запомни пожалуйста {v}|внеси в память {v}|remember this {v}",
    ),
    "RECALL": (
        "вспомни {v}|что я говорил про {v}|что ты помнишь о {v}|найди в памяти {v}|поищи в заметках {v}|напомни {v}|recall {v}|what do you remember about {v}",
        "что я просил запомнить про {v}|напомни мне про {v}|look in memory for {v}",
    ),
    "FORGET": (
        "забудь {v}|удали из памяти {v}|забудь всё|очисти память|сотри заметку {v}|forget {v}|clear memory",
        "забудь про {v}|очисти все заметки|forget about {v}",
    ),
}
VALUES = [
    "тестовый проект",
    "зеленый чай",
    "новые сообщения",
    "Никита",
    "шахматная доска",
    "план на май",
    "2026",
    "лето",
    "A-12",
    "погода",
    "работа",
    "цветы",
    "обучение модели",
    "привет, мир",
    "расписание",
    "meeting notes",
    "weekly review",
    "new folder",
    "42",
    "help",
]
KEYS = [
    "Ctrl+C",
    "Ctrl+A",
    "Alt+Tab",
    "Tab",
    "F5",
    "Enter",
    "Escape",
    "Esc",
    "Ctrl+F",
    "Ctrl+Z",
    "Ctrl+L",
    "ввод",
    "энтер",
    "Ctrl+Y",
    "Alt+Left",
]
PREFIXES = [
    "",
    "",
    "",
    "пожалуйста, ",
    "Широ, ",
    "можешь ",
    "сейчас ",
    "давай ",
    "мне нужно, чтобы ты ",
    "Shiro, ",
]
SUFFIXES = ["", "", "", "!", " пожалуйста", ".", " сейчас"]


def utterance(rng, op, valid=False):
    fmt = rng.choice(TEMPLATES[op][int(valid)].split("|"))
    x = rng.choice(rng.choice(CONCEPTS))
    v = rng.choice(
        VALUES
        if not valid
        else [
            "синий воздушный шар",
            "Пётр",
            "Карелия",
            "Alice",
            "выставка в музее",
            "Rocket Studio",
        ]
    )
    return (
        rng.choice(PREFIXES)
        + fmt.format(
            x=x,
            v=v,
            k=rng.choice(KEYS),
            m=rng.choice(["e2e4", "g1f3", "d2d4", "a7a8q"]),
            c=rng.choice(
                [
                    "",
                    " по дате",
                    " по отправителю",
                    " сначала непрочитанные",
                    " by date",
                    " by sender",
                ]
            ),
        )
        + rng.choice(SUFFIXES)
    )


def intent_data(n, seed, valid=False):
    rng = random.Random(seed)
    labels = np.arange(n, dtype=np.int64) % len(OPS)
    rng.shuffle(labels)
    return np.asarray(
        [hash_ids(utterance(rng, OPS[i], valid)) for i in labels], np.int64
    ), labels


def random_box(rng):
    x = rng.random() * 0.76
    y = rng.random() * 0.9
    return (x, y, x + rng.uniform(0.06, 0.23), y + rng.uniform(0.03, 0.09))


def synthetic_screen(rng, n, valid=False):
    choices = rng.sample(CONCEPTS, n)
    nodes = [
        Element(rng.choice(row), rng.choice(ROLES), random_box(rng)) for row in choices
    ]
    idx = rng.randrange(n)
    c = choices[idx]
    target = rng.choice(c)
    role = nodes[idx].role
    draw = rng.random()
    if draw < 0.20:
        same = (idx + 1) % n
        side = rng.choice(["left", "right", "top", "bottom"])
        a, b = random_box(rng), random_box(rng)
        u = 0 if side in ("left", "right") else 1
        if abs(a[u] - b[u]) < 0.28:
            a = (0.05, 0.1, 0.16, 0.2)
            b = (0.6, 0.7, 0.78, 0.8)
        if (a[u] < b[u]) != (side in ("left", "top")):
            a, b = b, a
        nodes[idx] = Element(nodes[idx].label, role, a)
        nodes[same] = Element(nodes[idx].label, role, b)
        prompt = rng.choice(
            [
                side,
                {
                    "left": "слева",
                    "right": "справа",
                    "top": "сверху",
                    "bottom": "снизу",
                }[side],
            ]
        )
        return target, nodes, idx, f"Нажми «{target}» {prompt}"
    if draw < 0.34:
        same = (idx + 1) % n
        nodes[same] = Element(nodes[idx].label, role, random_box(rng), enabled=False)
    elif draw < 0.47:
        same = (idx + 1) % n
        role = rng.choice(["button", "link", "entry", "tab"])
        nodes[idx] = Element(nodes[idx].label, role, random_box(rng))
        nodes[same] = Element(
            nodes[idx].label,
            rng.choice([r for r in ROLES if r != role]),
            random_box(rng),
        )
        hint = {
            "button": "кнопку",
            "link": "ссылку",
            "entry": "поле",
            "tab": "вкладку",
        }[role]
        return target, nodes, idx, f"Выбери {hint} «{target}»"
    elif draw < 0.6:
        label = rng.choice(["Project ", "Файл ", "Отчёт ", "contact ", "План "]) + str(
            rng.randrange(10000)
        )
        nodes[idx] = Element(label, role, random_box(rng))
        target = label
    elif draw < 0.71 and len(target) > 5:
        # Noise must be applied to the visible alias, otherwise the task can be unknowable.
        target = nodes[idx].label
        if len(target) > 5:
            i = rng.randrange(1, len(target) - 1)
            target = target[:i] + target[i + 1 :]
    else:
        nodes[(idx + 1) % n] = Element(
            nodes[idx].label + " " + rng.choice(["as", "копия", "2", "settings"]),
            role,
            random_box(rng),
        )
    cmd = rng.choice(
        ["открой {}", "нажми {}", "выбери {}", "click {}"]
        if not valid
        else ["покажи {}", "нажми на {}", "open {}"]
    ).format(target)
    return (target if rng.random() < 0.5 else cmd), nodes, idx, cmd


def os_atlas(path, limit, seed, split, n):
    import ijson

    rng = random.Random(seed)
    with Path(path).open("rb") as f:
        rows = ijson.items(f, "item", use_float=True)
        # Reservoir over distinct layouts. All crops of a parent go to one partition.
        pool = []
        seen = set()
        count = 0
        for row in rows:
            name = row["img_filename"].split("_sub")[0]
            bucket = int(hashlib.sha256(name.encode()).hexdigest()[:8], 16) % 20
            if ("train" if bucket < 16 else "val" if bucket < 18 else "test") != split:
                continue
            labels = {}
            for el in row["elements"]:
                s = el["instruction"].strip()
                if not 1 < len(s) < 96 or "://" in s or "@" in s:
                    continue
                labels.setdefault(
                    clean(s), Element(s, box=tuple(el["bbox"]), source="atlas")
                )
            if len(labels) < 4:
                continue
            sig = tuple(sorted(labels))
            if sig in seen:
                continue
            seen.add(sig)
            count += 1
            nodes = rng.sample(list(labels.values()), min(len(labels), n))
            if len(pool) < limit:
                pool.append(nodes)
            else:
                j = rng.randrange(count)
                if j < limit:
                    pool[j] = nodes
    rng.shuffle(pool)
    for nodes in pool:
        idx = rng.randrange(len(nodes))
        target = nodes[idx].label
        if len(target) > 5 and rng.random() < 0.35:
            j = rng.randrange(1, len(target) - 1)
            target = target[:j] + target[j + 1 :]
        cmd = rng.choice(["click ", "нажми ", "открой ", "select "]) + target
        yield cmd, nodes, idx, cmd


def pointer_data(n, seed, split, raw=None, k=9):
    rng = random.Random(seed)
    X = np.zeros((n, k, FEATURE_COUNT), np.float32)
    labels = np.zeros(n, np.int64)
    mask = np.zeros((n, k), bool)
    i = 0

    def add(item, i):
        target, nodes, idx, cmd = item
        X[i, : len(nodes)] = matrix(target, nodes, cmd)
        labels[i] = idx
        mask[i, : len(nodes)] = True

    if raw:
        for item in os_atlas(raw, n // 3, seed, split, k):
            add(item, i)
            i += 1
    count = i
    for i in range(count, n):
        add(synthetic_screen(rng, rng.randint(5, k), split != "train"), i)
    return X, labels, mask, np.array(count)
