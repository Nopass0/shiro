"""Tokenizer front end for the planner. Text slots remain opaque to the decoder."""

from __future__ import annotations

import re
import zlib
from dataclasses import dataclass

from .language import QUOTES, clean, quoted
from .plan_tokens import NUM_BUCKETS, QUERY_LEN, Goal, Order


def query_ids(s):
    words = clean(QUOTES.sub(" slot ", s[:700])).split()
    grams = (
        ["w:" + word for word in words]
        + ["p:" + str(min(i, 2)) + ":" + w for i, w in enumerate(words[:4])]
        + ["b:" + a + " " + b for a, b in zip(words, words[1:])]
    )
    for w in words:
        if w == "slot":
            continue
        x = "^" + w + "$"
        grams.extend("t:" + x[i : i + 3] for i in range(len(w)))
    ids = [
        zlib.crc32(t.encode("utf8")) % (NUM_BUCKETS - 1) + 1 for t in grams[:QUERY_LEN]
    ]
    return ids + [0] * (QUERY_LEN - len(ids))


def order_of(text):
    s = clean(QUOTES.sub(" ", text))
    if re.search("отправител|посылал|автору|sender", s):
        return Order.SENDER
    if re.search("непрочитан|не прочитан|unread", s):
        return Order.UNREAD
    if re.search("дате|дат[аеыу]|времен|новые|свежие|сначала новые|newest|date", s):
        return Order.DATE
    return Order.NONE


@dataclass(frozen=True)
class Slots:
    target: str = ""
    content: str = ""
    shortcut: str = ""
    order: Order = Order.NONE


def split_requests(text):
    # Replace quoted spans with indexes, split only between instructions.
    q = quoted(text)
    if "\x00" in text or len(text) > 4096:
        raise ValueError("bad request")
    i = iter(range(len(q)))
    tmp = QUOTES.sub(lambda m: "\0" + str(next(i)) + "\0", text)
    parts = re.split(
        r"\s*(?:[,;]?\s+(?:(?:а\s+)?(?:затем|потом|после этого|далее|и тогда|then)\s+|и\s+(?=(?:нажми|выбери|введи|открой|впиши|листай|прокрути|напечатай|запусти|кликни|набери)\b))|;\s*)",
        tmp,
        flags=re.I,
    )
    return [
        re.sub(r"\0(\d+)\0", lambda m: "«" + q[int(m[1])] + "»", s.strip().strip(","))
        for s in parts
        if s.strip()
    ]


SHORTCUTS = {
    "ctrl a": "ctrl+a",
    "ctrl c": "ctrl+c",
    "ctrl f": "ctrl+f",
    "ctrl l": "ctrl+l",
    "ctrl t": "ctrl+t",
    "ctrl shift t": "ctrl+shift+t",
    "ctrl s": "ctrl+s",
    "ctrl v": "ctrl+v",
    "ctrl z": "ctrl+z",
    "ctrl y": "ctrl+y",
    "alt tab": "alt+tab",
    "alt left": "alt+left",
    "alt влево": "alt+left",
    "escape": "esc",
    "esc": "esc",
    "эскейп": "esc",
    "эскейпом": "esc",
    "enter": "enter",
    "ввода": "enter",
    "ввод": "enter",
    "энтер": "enter",
    "таб": "tab",
    "табуляция": "tab",
    "tab": "tab",
    "f5": "f5",
    "эф пять": "f5",
    "вверх": "up",
    "вниз": "down",
    "вправо": "right",
    "влево": "left",
    "пробел": "space",
    "home": "home",
    "end": "end",
    "page up": "pageup",
    "page down": "pagedown",
}


def shortcut(s):
    text = clean(s)
    text = re.sub(r"\b(?:контрол|контроль|контрл|контр)\b", "ctrl", text)
    text = re.sub(r"\bальт\b", "alt", text)
    text = re.sub(r"\bшифт\b", "shift", text)
    text = re.sub(
        r"^(?:(?:шира|пожалуйста|ты|давай|можешь|нажми|нажать|нажимай|жми|зажми|дай команду|клавишу|клавиши|кнопку|комбинацию|клавиш|сочетание клавиш|сочетание|кнопка|на|вызови поиск сочетанием|press) )+",
        "",
        text,
    ).removesuffix(" пожалуйста")
    text = text.replace(" и нажми ", " ").replace(" плюс ", " ")
    if text.startswith("ctrl "):
        head, _, last = text.rpartition(" ")
        text = (
            head
            + " "
            + {
                "эф": "f",
                "ф": "f",
                "си": "c",
                "цэ": "c",
                "с": "c",
                "ви": "v",
                "а": "a",
                "зет": "z",
                "эс": "s",
                "ти": "t",
                "эл": "l",
            }.get(last, last)
        )
    return SHORTCUTS.get(text, "")


def slots(s, goal):
    q = quoted(s)
    order = order_of(s)
    if goal in [Goal.CLICK, Goal.DOUBLE, Goal.SELECT]:
        match = re.sub(
            r"^(?:(?:шира|пожалуйста|можешь|нужно|мне|ты|дважды|два раза|нажми|жми|кликни|клик|тыкни|ткни|щ[её]лкни|выбери|открой|выдели|отметь|сделай|два щелчка|тапни|по|на|в|пункт|строку|папку|файл|вкладку|значок|иконку|кнопку|кнопке|кнопкой|ссылку|поле|нажать|двойной|двойное нажатие|щелчок|мышкой|open|click|the|choose|double|select|button)\b[, ]*)+",
            "",
            s,
            flags=re.I,
        )
        match = re.sub(
            r"\s+(?:дважды|два раза|пожалуйста|двойным (?:кликом|нажатием|щелчком))\s*[!.?]*$",
            "",
            match,
            flags=re.I,
        )
        return Slots(target=q[0] if q else match.strip(" ?.!,"))
    if goal in [Goal.TYPE, Goal.WRITE_NOTE, Goal.DRAFT]:
        value = target = ""
        if len(q) > 1:
            if re.search(
                r"(?:пол[ея]|строк[уе]|граф[уе]|field)\s*$",
                s[: QUOTES.search(s).start()],
                re.I,
            ):
                target, value = q[:2]
            else:
                value, target = q[:2]
        elif q:
            value = q[0]
            if goal == Goal.TYPE:
                other = QUOTES.sub(" ", s).strip()
                m = re.search(
                    r"\b(?:в поле|в строку|в графу|в графе|into|in field)\s+(.+?)\s*$",
                    other,
                    re.I,
                )
                if m and clean(m[1]) not in ("введи", "впиши", "набери", "напечатай"):
                    target = m[1].strip(" .,")
        else:
            if goal == Goal.TYPE:
                m = re.search(
                    r"\b(?:введи|напечатай|печатай|впечатай|набери|впиши|вставь|внеси|напиши|type|enter)\b[,: ]+(?:(?:сюда|здесь|текст|в активное поле)\s+)?(.+?)(?:\s+(?:в поле|в строку|в графу|into|in field)\s+(.+))?$",
                    s,
                    re.I,
                )
                if m:
                    value, target = m[1], m[2] or ""
                if re.match(r"^(?:в поле|в графу|в строку)\b", value, re.I):
                    fields = re.split("[:,]", value, maxsplit=1)
                    target = re.sub(
                        "^в (?:поле|графу|строку) ", "", fields[0], flags=re.I
                    ).strip()
                    value = fields[1].strip() if len(fields) > 1 else ""
            else:
                m = re.search(
                    r"(?:в (?:новом )?блокнот[е]?|черновик(?: письма)?|подготовь письмо)(?: с текстом)?[:, ]+(.+)$",
                    s,
                    re.I,
                )
                value = m[1] if m else ""
        return Slots(target=target if goal == Goal.TYPE else "", content=value)
    if goal in [Goal.SEARCH, Goal.MAIL_QUERY, Goal.FIND]:
        value = (
            q[0]
            if q
            else re.sub(
                r"^.*?(?:найди|найти|поищи|ищи|отыщи|поискать|поиск|искать|search for|search|find)\s+(?:(?:мне|в интернете|в сети|на странице|в окне|в документе|в почте|по почте|среди писем|письма от|письма|письмо от|информацию про|сведения о|по запросу|слово|слова|текст|фразу|про)\s+)*",
                "",
                s,
                flags=re.I,
            )
        )
        return Slots(content="" if value == s else value.strip())
    if goal == Goal.KEY:
        return Slots(shortcut=shortcut(s))
    if goal in [Goal.REMEMBER, Goal.RECALL, Goal.FORGET]:
        body = re.sub(
            r"^.*?(?:запомни(?: эту информацию)?|вспомни|забудь(?: запись)?|запиши (?:в память|себе|в заметки)|в память запиши|сделай (?:заметку|запись)|сохрани (?:в памяти|как заметку)|добавь (?:в заметки|заметку)|удали из памяти|сотри из памяти|(?:сотри|убери|удали|найди|покажи|прочитай) (?:эту )?(?:заметк[уи]|запись)|найди в памяти|что (?:ты )?помнишь|не помнишь|что записано|что осталось в памяти|напомни|в заметках|remember|recall|forget)\b[,.: ]*(?:пожалуйста[, ]+)?(?:что |про |мне |об |о |насч[её]т )?",
            "",
            s,
            flags=re.I,
        )
        body = body.strip(" ,.:?!")
        if q and body in ("«" + q[0] + "»", '"' + q[0] + '"', "“" + q[0] + "”"):
            body = q[0]
        return Slots(content=body)
    return Slots(order=order)
