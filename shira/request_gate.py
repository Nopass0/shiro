"""Reconcile an explicit command boundary with two trained request heads.

No permission checks or actuation here. A positive result is only a goal
candidate. The window, capability, step and receipt checks still apply.
"""

from __future__ import annotations

import re

from .goals import shortcut
from .language import QUOTES
from .memory import sensitive
from .plan_tokens import Goal as G

# Always match after opaque arguments were replaced. Content to type can
# itself be an imperative, a warning or a cancellation.
_RETRACT = re.compile(
    r"\b(?:передумал[аи]?|не (?:выполняй|вздумай|нужно|стоит|следует|трогай|продолжай|"
    r"смей|выполнять|делай|делать|надо|требуется|запускай|открывай|сохраняй|изменяй|"
    r"вводить|вводи|сортируй|печатай|переходи|нажимай|меняй|прокручивай|трогать|"
    r"перемещай|заходи|листа[йть]+|посылай|отправляй|удаляй|копируй|ищи|набирай|"
    r"показывай|выбирай|читай|включай|выключай|записывай|отмечай|создавай|возвращай|"
    r"проверяй|выделяй|сохранять|разрешаю)|ничего не|нельзя|запрещаю|запрещено|"
    r"не (?:хочу|хотел[аи]?) чтобы|не просил[аи]?|ни в коем случае|пока не|"
    r"это (?:просто )?(?:цитата|пример|не просьба|не команда)|цитиру[юе]\w*|только не|"
    r"я против|хотя нет|не (?:нужен|нужна|нужны)|нет (?:не|пока)|оставь как есть)\b"
)
_REPORTED = re.compile(
    r"\b(?:сказал[иоа]?|говорит|говорят|рассказывал[аи]?|написал[аио]?|написано|"
    r"попросил[аи]?|предлагает|просят|просит|посоветовал[аи]?|сказано|"
    r"обсуждали|цитата|это пример|в инструкции|вопрос (?:о|про|по)|"
    r"смысл (?:слов|у слов)|команда означает|означает фраза|фраз[уаы] объект)\b"
)
_ADVICE = re.compile(
    r"^(?:как(?:ой|им|ая|ие|ую)?|куда|почему|зачем|когда|кто|чем|"
    r"если|что будет|что значит|что означает|можно ли|нужно ли|надо ли|"
    r"умеешь|ты (?:умеешь|знаешь|понимаешь)|хочу узнать|обсудим|объясни как|"
    r"расскажи как|подскажи как|интересно|научи меня|помоги понять|я не знаю|"
    r"поясни|переведи|прочитай вслух|what|when|how|do not|не|нет|никогда)\b"
)
_MIXED = re.compile(
    r"\b(?:не|никогда|ни разу|запрет|никому|никто|научишь|каким образом)\b"
)
_EXPLICIT = re.compile(
    r"^(?:запомни|забудь|вспомни|напомни|что (?:ты )?помнишь|что я (?:говорил|просил)|"
    r"что (?:осталось|записано)|не помнишь|покажи (?:память|(?:мои )?заметки)|"
    r"(?:сохрани|добавь|удали|убери|сотри|запиши|прочитай|найди|поищи) (?:эту |в |из |как |мои )?(?:памят\w*|запис\w*|заметк\w*|себе)|"
    r"поищи|загугли|погугли|поиск в интернете|найди (?:в интернете|в сети|в почте|в тексте|на странице)|"
    r"открой|запусти|перейди|скопируй|нажми|нажать|кликни|введи|набери|напечатай|вставь|"
    r"пролистни|пролистай|листай|прокрути|вернись|выбери|восстанови|зайди|сделай|отсортируй|"
    r"включи (?:блокнот|почту|обозреватель|интернет обозреватель|калькулятор|браузер)|"
    r"опиши (?:окно|экран)|где (?:тут|здесь|на экране|в окне)|научись|научу|воспроизведи звук)\b"
)

# Minimal evidence for a candidate that would otherwise be treated as chat.
# Memory writes and deletions are deliberately absent.
_HINTS = {
    G.CLICK: r"клик|щелк|нажат|нажм|ткну|тыкн|жми",
    G.DOUBLE: r"двойн|дважд|два раз|два щелч|два клик",
    G.SELECT: r"выбер|выбрат|выдел|отмет|подсвет|помет|укажи",
    G.TYPE: r"ввод|набер|встав|введ|напечата|печат|впиш|внес|выведи в|заполн",
    G.FIND: r"найд|поищ|отыщ|поиск|ищи",
    G.SEARCH: r"поисков|веб поиск|гугл|поищ|интернет|яндекс",
    G.MAIL_QUERY: r"письм|писем|входящ|почт|ящик",
    G.WRITE_NOTE: r"блокнот|notepad",
    G.DRAFT: r"чернов|письм|ответ",
    G.SCROLL_UP: r"верх|выше|начал|кверху|повыше",
    G.SCROLL_DOWN: r"вниз|ниже|низ[уа]|концу|опуст|спуст",
    G.SORT_MAIL: r"почт|письм|писем|входящ",
    G.OPEN_MAIL: r"почт|письм|писем|входящ|gmail|outlook",
    G.OPEN_BROWSER: r"браузер|обозревател|хром|chrome|edge",
    G.FILES: r"проводник|менеджер файл|файловый менеджер|окно файл|мои документ",
    G.CALCULATOR: r"калькулятор",
    G.NOTEBOOK: r"блокнот|notepad",
    G.COPY_ALL: r"копир|буфер обмен",
    G.BROWSE_BACK: r"назад|предыдущ|прежн|прошлую страни",
    G.REOPEN: r"вклад",
    G.NEW_TAB: r"вклад",
    G.LEARN: r"навык|обуч|науч|пример|выуч",
    G.ASK: r"кноп|экран|окн[аеуо]|интерфейс|панел|элемент",
    G.PLAY: r"голос|озвуч|воспроизве|сигнал|звук",
    G.CHESS: r"шахмат|за белых|за черных|за белы\w*|шахматн",
    G.STOP: r"прекра|останов|отмен|отбой|прерв|хватит|стоп|закончи",
    G.WAIT: r"останов|пауза|паузу|минут|секунд|подожд|погод|приостанов|перерыв",
    G.NEXT: r"дальше|продолж|следующ|возобнов|остановил|прерван",
}
_CUED = {k: re.compile(v) for k, v in _HINTS.items()}
_POINT = {G.CLICK, G.DOUBLE, G.SELECT}
_TEXT = {G.TYPE, G.FIND, G.SEARCH, G.WRITE_NOTE, G.MAIL_QUERY, G.DRAFT}
_WORK = (
    _POINT
    | _TEXT
    | {
        G.KEY,
        G.OPEN_BROWSER,
        G.OPEN_MAIL,
        G.REOPEN,
        G.NEW_TAB,
        G.SORT_MAIL,
        G.BROWSE_BACK,
        G.CALCULATOR,
        G.NOTEBOOK,
        G.FILES,
        G.COPY_ALL,
        G.SCROLL_DOWN,
        G.SCROLL_UP,
    }
)
_MORE_SPECIFIC = {
    G.CLICK: {G.DOUBLE, G.SELECT, G.KEY},
    G.SEARCH: {G.FIND, G.MAIL_QUERY},
    G.OPEN_MAIL: {G.MAIL_QUERY, G.SORT_MAIL, G.DRAFT},
    G.OPEN_BROWSER: {G.BROWSE_BACK, G.REOPEN, G.NEW_TAB},
    G.NEW_TAB: {G.REOPEN},
    G.TYPE: {G.KEY, G.WRITE_NOTE, G.DRAFT},
    G.NOTEBOOK: {G.WRITE_NOTE},
}
_EXPLICIT_STOP = re.compile(
    r"^(?:стоп|стой|хватит|замолчи|остановись|останови|отмени задачу|перестань|"
    r"не надо|ничего не делай|не делай этого|не нажимай|больше ничего|прекрати|прервись|замри|stop|"
    r"все дальше не надо|не продолжай|отмени все|погоди|подожди|пауза|секундочку)\b"
)


_POINT_DESCRIPTION = re.compile(
    r"^(?:кликни|нажми|жми|щелкни|выбери)\b.*\bгде написано объект$"
)
_GAMES = re.compile(
    r"\b(?:игру|игры|игра|игре|пазл\w*|мозаик\w*|головоломк\w*|майнкрафт|minecraft)\b"
)


def contextual_block(s):
    """Called on dequoted text before splitting a mixed request into commands."""
    if _RETRACT.search(s):
        return True
    if _POINT_DESCRIPTION.fullmatch(s) and not _REPORTED.search(
        s.replace("где написано объект", "")
    ):
        return False
    return bool(_REPORTED.search(s))


def combine(text, state, chosen, votes, narrow, wide):
    from .grounding_time import scheduled_reminder
    from .router import _PAST, about_usage, normalized, trim

    s = trim(normalized(text))
    vote = float(votes[chosen])
    if chosen in (G.WAIT, G.STOP) and _EXPLICIT_STOP.match(s):
        return chosen, vote
    if not s or s == "объект" or sensitive(text):
        return G.CHAT, float(votes[0])
    # Preserve genuine memory questions about what the user said.
    if contextual_block(s) and (chosen != G.RECALL or _RETRACT.search(s)):
        return G.CHAT, float(votes[0])
    if re.match(
        r"^(?:поясни|объясни|расскажи|научи меня|подскажи)(?: \w+){0,3} как\b", s
    ):
        return G.CHAT, float(votes[0])
    if _GAMES.search(s) and chosen in (G.CLICK, G.PLAY) and not QUOTES.search(text):
        return G.CHAT, float(votes[0])
    if (
        chosen == G.CLICK
        and re.match(r"^(?:открой|перейди)\b", s)
        and not re.search(
            r"\b(?:объект|кнопк\w*|знач\w*|ссылк\w*|пункт\w*|файл\w*|папк\w*|меню)\b", s
        )
        and narrow[0] > 0.88
        and wide[0] > 0.8
    ):
        return G.CHAT, float(min(narrow[0], wide[0]))
    if _ADVICE.match(s) or about_usage(text) or scheduled_reminder(s):
        return chosen, vote
    if _PAST.match(s) and not re.search(r"\bверни\b|\bвосстанови\b", s):
        return (G.CHAT, float(votes[0])) if chosen in _WORK else (chosen, vote)
    scores = 0.23 * narrow + 0.77 * wide
    best = G(int(scores.argmax()))
    conf = float(scores[best])
    # Nested training sets and a shared frozen encoding. Do not multiply scores.
    if (
        chosen != G.CHAT
        and not _EXPLICIT.match(s)
        and float(narrow[0]) > 0.91
        and float(wide[0]) > 0.84
        and chosen not in (G.STOP, G.WAIT, G.NEXT)
        and not shortcut(text)
    ):
        return G.CHAT, float(min(narrow[0], wide[0]))
    if best == G.CHAT or best == chosen or _MIXED.search(s) or _REPORTED.search(s):
        return chosen, vote
    if chosen != G.CHAT and best not in _MORE_SPECIFIC.get(chosen, ()):
        return chosen, vote
    if best in (G.REMEMBER, G.FORGET, G.RECALL):
        return chosen, vote
    if best == G.NEXT and not (state.active and state.previous is not None):
        return chosen, vote
    if best == G.KEY:
        if not shortcut(text):
            return chosen, vote
    elif best not in _CUED or not _CUED[best].search(s):
        return chosen, vote
    quoted = list(QUOTES.finditer(text))
    if best in (_POINT | _TEXT) and not quoted:
        return chosen, vote
    if (
        best in _POINT
        and len(quoted) != 1
        or best in _TEXT - {G.TYPE}
        and len(quoted) != 1
    ):
        return chosen, vote
    if best == G.TYPE and len(quoted) > 2:
        return chosen, vote
    if best in _WORK and best not in (_POINT | _TEXT) and quoted:
        return chosen, vote
    if best in (G.WAIT, G.STOP):
        threshold = 0.72
    elif best == G.NEXT:
        threshold = 0.73
    elif best == G.ASK:
        threshold = 0.65
    elif chosen != G.CHAT:
        threshold = 0.83
    else:
        threshold = 0.76
    if conf >= threshold:
        return best, conf
    return chosen, vote
