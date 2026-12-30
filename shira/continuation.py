"""Join one short technical preamble to a following question, only in chat.

The gate only sees metadata and recent transcripts. It uses the microphone
clock, so queue pressure never extends the wait for a completed preamble.
Neither fragment can grant screen access. Commands and stop signals bypass it.
"""

from __future__ import annotations

import re

from .memory import sensitive

HOLD = 14  # 448 ms in addition to the existing end-of-speech decision
ASK = re.compile(
    r"\b(?:как\w*|куда|какой|сколько|почему|зачем|можно|где|откуда|что нажать|какие|чем|котор\w+ клавиш\w*|подскаж\w*|расскаж\w*|объясн\w*|посоветуй|научи|давай|какая|каким|ли)\b"
)
REJECT = re.compile(
    r"\b(?:стоп|стой|замолчи|выход|пауза|назад|вперед|налево|направо|хватит|остановись|молчи|перестань|отмен[иа]|помолчи|прекрати|хорошо|старт|поехали|играй|запомни|забудь|позвони|удали|выбери|примен[ия]|установи|нажми|кликни|запусти|отключи|перетащи|включи|сделай|прочт[иу]|прочитай|закрой|открой|введи|вставь|покажи|проверь|напиши|найди|пришли|отправь|перешли|отсортируй|создай|поставь|сохрани|перейди|скажи|выполни|послушай|произнеси|подтверди|переключи|переименуй|набери|заблокируй|поищи|скопируй|парол\w*|код\w*|секрет\w*|карт\w*|логин\w*|адрес почт\w*|ключ\w*|банк\w*|счет\w*|платеж\w*)\b"
)
TOPIC = re.compile(
    r"\b(?:эк[сз]\w*|иксел\w*|ексел\w*|ворд\w*|винд\w*|вкладк\w*|вкладо\w*|проводник\w*|папк\w*|документ\w*|таблиц\w*|столб\w*|браузер\w*|дж[ие]\w*м[аеэи]\w*|гмейл\w*|почт\w*|письм\w*|ноутбук\w*|компьютер\w*|комп\w*|монитор\w*|экран\w*|буфер\w*|пк|приложен\w*|программ\w*|файл\w*|ячейк\w*|абзац\w*|окн\w*|окон\w*|сайт\w*|заклад\w*|формул\w*|копиров\w*|скопиров\w*|загрузк\w*|клавиатур\w*|раскладк\w*|ярлык\w*|шапк\w*|директори\w*|хром\w*|интернет\w*|клавиш\w*|курсор\w*|рабоч\w* стол\w*|оффис\w*|гугл\w*|эдж\w*)\b"
)


def safe(text):
    if not isinstance(text, str) or not 3 <= len(text) <= 168 or sensitive(text):
        return ""
    q = " ".join(text.casefold().replace("ё", "е").split())
    if not re.fullmatch("[а-я ,.—–?!-]+", q) or REJECT.search(q):
        return ""
    return q


INTRO = re.compile(
    r"\b(?:набрал\w*|скопировал\w*|рабочем столе|файл\w*|заполн\w*|таблич\w*|столбе\w*|колон\w*|журнал\w*|пишу|редактир\w*|фрагмент\w*|читаю|набира\w*|переписк\w*|щелч\w*|двойно\w* нажат\w*|правк\w*|отправил\w*|заглавн\w*|заголов\w*|копи[яию]\w*|открыт\w*|подключил\w*|строчк\w*|шрифт\w*|бумаг\w*|договор\w*|ворте|форде|ворде|винте|оборот\w* экран\w*|клеточк\w*)\b"
)


def preamble(text):
    q = safe(text)
    return bool(
        q
        and 3 <= len(q.split()) <= 24
        and not ASK.search(q)
        and "?" not in q
        and (TOPIC.search(q) or INTRO.search(q))
        and not q.startswith(("да ", "нет ", "можешь ", "спасибо ", "слушай как "))
    )


class ChatPause:
    """Called under the Audio bridge lock. At most one candidate is pending."""

    def __init__(self):
        self.clear()

    def clear(self):
        self.pending = None
        self.prefix = None
        self.live = 0
        self.started = 0
        self.blocked = False

    def tick(self, frame, *, flush=False):
        if self.pending is None:
            return ()
        stamp, event = self.pending
        if not flush and frame - stamp < HOLD:
            return ()
        self.pending = None
        return (event,)

    def route(self, event, frame):
        kind = event.get("event")
        i = event.get("id", 0)
        if kind in ("stop", "incomplete", "ended"):
            if i >= self.live:
                self.clear()
                self.live = i
                self.blocked = True
            return (event,)
        if kind == "voicing":
            if i <= self.live:
                return (event,)
            old, previous = self.pending, self.live
            self.clear()
            self.live = i
            self.started = frame
            self.blocked = bool(event.get("overlap"))
            if (
                old is not None
                and not event.get("overlap")
                and previous + 1 == i
                and 0 <= frame - old[0] < HOLD
            ):
                self.prefix = old[1]["text"]
            return (event,)
        if kind != "heard" or not i:
            return (event,)
        if i < self.live:
            # Lower-latency VAD can beat the final ASR packet for the
            # preceding turn. No previously closed turn is replayed.
            if (
                i + 1 == self.live
                and not self.blocked
                and not self.prefix
                and 0 <= frame - self.started < HOLD
                and not event.get("code")
                and preamble(event.get("text"))
            ):
                self.prefix = event["text"]
            return (event,)
        if (
            i != self.live
            or self.blocked
            or event.get("code")
            or event.get("race")
            or event.get("help_vote")
        ):
            self.prefix = None
            return (event,)
        prefix, self.prefix = self.prefix, None
        self.blocked = True
        text = event.get("text", "")
        if prefix:
            if joined_question(prefix, text):
                return (dict(event, prior_clause=prefix),)
        elif preamble(text):
            self.pending = (frame, event)
            return ()
        return (event,)


# Recognizers sometimes lose the first consonant after a quiet segment.
# Only accept a complete topic and operation on the read-only path.
FOLLOW = re.compile(
    r"(?:так\w* |какую |какие |куда |каким |мне )?(?:\w+ ){0,2}(?:перенес\w*|переки\w*|найти|верну\w*|закрепи\w*|посмотр\w*|выбрать|выдел\w*|поднят\w*|удобн\w*|вставить|отменить|показать|попасть|включить|сохранить|изменить|вернуть|сделать|нажат\w*|нажимать|кнопк\w*|нажать|жать|клавиш\w*|закрыть|уменьшить|задержать|свернуть|закинуть|отыскать|подсветить|оставить|открыть|редактировать|таквернуть|остаться)\b"
)


def joined_question(first, second):
    if not preamble(first):
        return ""
    q = safe(second)
    if not q or not (
        ASK.search(q)
        or q.startswith(("что ", "какую ", "а что ", "какие "))
        or FOLLOW.match(q)
    ):
        return ""
    joined = first + ". " + second
    if len(joined) > 272 or sensitive(joined):
        return ""
    return joined
