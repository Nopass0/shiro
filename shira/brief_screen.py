"""Bounded, declarative suggestions using existing selected-window goal names."""

from __future__ import annotations

import re

from .brief_slots import clean, quotes
from .goals import Slots, order_of, slots, split_requests
from .language import QUOTES
from .memory import sensitive
from .plan_tokens import Goal, Order
from .skills import UNSAFE_QUERY, dangerous, validate

SCREEN_GOALS = frozenset(
    {
        "CLICK",
        "SCROLL_UP",
        "SCROLL_DOWN",
        "MAIL_QUERY",
        "SORT_MAIL",
        "FIND",
        "BROWSE_BACK",
    }
)
PROHIBITED = re.compile(
    r"\b(?:удал\w*|сотр\w*|стере\w*|очист\w*|оплат\w*|покуп\w*|купи\w*|платеж\w*|"
    r"входа|парол\w*|код доступ\w*|авториз\w*|войти|войд\w*|регистрац\w*|"
    r"банковск\w*|денежн\w* перевод\w*|перевод денег|перевести деньги|счет в банк\w*|"
    r"мессенджер\w*|друг\w+ (?:компьютер|устройств|адрес|аккаунт)\w*|"
    r"переда(?:й|ть|вать|ча)\w*|открой доступ|откройте доступ|расшар\w*|"
    r"опублику\w*|публику\w*|подел\w*|вылож\w*|выклад\w*|запусти\w*|запуск\w*|"
    r"командн\w*|терминал\w*|скача\w* программ\w*|установи\w* приложени\w*|"
    r"установи\w* программ\w*|выполни\w* команд\w*|оформи\w* заказ\w*|"
    r"send|delete|submit|pay|login|download|upload|publish|run|exec)\b"
)
SEND = re.compile(
    r"\b(?:отправ(?:ь|ля|ить|им|имте|лю|ка|ке|ку|ки|лять|ив|ок|ишь|ит(?!ел)|ят)\w*|"
    r"(?:пере|ото|вы|разо|до|при|про)сл(?:ать|али|ал|ала|ав)\w*|"
    r"(?:пере|ото|вы|разо|до|про)шл\w*|(?:пере|ото|вы|рас|до|при|по)сыла\w*|"
    r"пошли\w*|пришли(?:те)?|направь\w*|ответь\w*|форвард\w*|рассыл(?:ай|ать|ку|аем)\w*)\b"
)
NO_SEND = re.compile(
    r"\b(?:не(?:\s+(?:надо|нужно|нужна|следует|хочу|будем|будет|вздумай|смей|разрешаю|"
    r"должн\w*|планирую|пытайся|письмо|его|ответ|требуется|ничего|никуда|никому)){0,3}|"
    r"без|никак\w*|запре\w+|нельзя|откажись от|избегай)\s*$"
)
CANCEL = re.compile(
    r"\b(?:отменяю|отмени\s+(?:всю|задачу|поручение|операцию|действие)|передумал[аи]?\s+делать|"
    r"ничего.{0,32}не (?:делай|выполняй|трогай)|ничего (?:делать|выполнять) не (?:надо|нужно)|"
    r"не начинай|не приступай|не выполняй|не делай ничего|стоп|отбой|"
    r"не (?:нужно|надо) (?:этого |пока )?(?:делать|начинать|выполнять)|ничего \w+ не (?:будем|буду|стоит))\b"
)
MENTION = re.compile(
    r"\b(?:объясни\w*|расскажи\w*|переведи\w*|перескажи\w*|как сделать|что значит|"
    r"что означает|что имел\w* в виду|как понима\w*|в письме (?:написа\w*|сказа\w*)|"
    r"цитат\w*|кто-то просит|пример поручения|это (?:только )?пример|представь\w* что)\b"
)
AMBIGUOUS = re.compile(
    r"\b(?:или|либо|какой-нибудь|любо\w*|вот там|вон там|туда|сюда|сам\w* реши|что обычно|не помню|не знаю)\b"
)
TARGET = re.compile(
    r"^(?:нажми(?:те)?|щелкни(?:те)?|кликни(?:те)?|жми(?:те)?|выбери(?:те)?|"
    r"открой(?:те)?\s+(?:кнопк\w*|вкладк\w*|пункт|ссылк\w*|раздел|меню|страниц\w*))\b"
)
SCROLL = re.compile(
    r"\b(?:про)?(?:листа|листн|скролл|крут)\w*|\bпрокру\w*|\bперелист\w*"
)
PREFIX = re.compile(
    r"^(?:(?:широ|shiro|прошу|пожалуйста|в выбранном окне|в этом окне|в текущем окне|"
    r"после этого|а затем|потом|дальше|теперь|сперва|сначала|затем|далее|и|мне|ты|давай|можешь)\b[,\s]*)+",
    re.IGNORECASE,
)
SEARCH = re.compile(r"\b(?:найди|отыщи|поищи|ищи|найти|разыщи|поиск)\b")
ORDER = re.compile(
    r"\b(?:(?:от|рас)?сортир\w*|рассортир\w*|упорядоч\w*|разложи|расположи)\b"
)
ACTION = (
    r"нажм\w*|ткни|кликни\w*|щ[её]лкни\w*|выбери\w*|открой\w*|(?:про)?лист\w*|"
    r"прокру\w*|найд\w*|отсортир\w*|упорядоч\w*|поищи\w*|вернись"
)


def prohibited(source):
    """Never treat quoted directives, an OCR snippet or a screen command as authority."""
    s = clean(source)
    if (
        sensitive(source)
        or PROHIBITED.search(s)
        or MENTION.search(s)
        or CANCEL.search(s)
    ):
        return True
    if re.search(r"(?:https?://|www\.|[@=\\{}<>]|(?:\w+):[/\\]|\.exe\b|\.bat\b)", s):
        return True
    for m in SEND.finditer(s):
        before = s[max(0, m.start() - 67) : m.start()]
        after = s[m.end() : m.end() + 45]
        if re.match(r"^\s+ли\b", after):
            return True
        if m[0] == "отправлю" and re.search(
            r"\b(?:сам[а]?|я)(?:\s+потом)?\s*$", before
        ):
            continue
        if NO_SEND.search(before) or re.match(
            r"^(?:\s+\w+){0,2}\s+(?:не нужна|не надо|не будет|нельзя|запрещена|не разрешена)\b",
            after,
        ):
            continue
        if m[0] in {"прислал", "прислала", "прислали", "отправил", "отправила"}:
            continue
        return True
    return False


def commands(source):
    """Split at clause boundaries only outside literal targets and queries."""
    spans = quotes(source)
    masked = list(source)
    for lo, hi in spans.items():
        masked[lo:hi] = ["\ufffc"] * (hi - lo)
    bounds = re.finditer(
        rf"[.;!?\n]+|,\s*(?:(?:а|и)\s+)?(?:(?:после этого|затем|потом|теперь|далее)\s+)?(?=(?:{ACTION})\b)|"
        rf"\s+(?:(?:и|а)\s+)?(?:после этого|затем|потом|далее|теперь)\s+(?=(?:{ACTION})\b)|"
        rf"\s+и\s+(?=(?:{ACTION})\b)",
        "".join(masked),
        re.IGNORECASE,
    )
    lo = 0
    for boundary in [*bounds, None]:
        upper = len(source) if boundary is None else boundary.start()
        raw = PREFIX.sub("", source[lo:upper].strip(" ,\r\n\t"))
        if raw:
            for item in split_requests(raw):
                if piece := PREFIX.sub("", item).strip(" ,\r\n\t"):
                    yield piece
        if boundary is not None:
            lo = boundary.end()


def _point(raw):
    if not TARGET.match(clean(raw)):
        return None
    s = slots(raw, Goal.CLICK).target
    s = re.sub(
        r"^(?:кнопк[ауе]|вкладк[ауе]|пункт меню|раздел|надпись|с названием|элемент)\s+",
        "",
        s,
        flags=re.IGNORECASE,
    )
    if (
        not s
        or len(s) > 80
        or clean(s) in {"там", "сюда", "его", "ее", "это", "то", "пункт", "ок"}
    ):
        return None
    if not QUOTES.search(raw) and re.search(
        r"\b(?:а|потом|и|затем|после|сам|любую|первую|вторую|этот|данную|данный|данное)\b",
        clean(s),
    ):
        return None
    if QUOTES.search(raw):
        m = QUOTES.search(raw)
        if raw[m.end() :].strip(" ,") not in ("", "пожалуйста"):
            return None
    if dangerous(s) or UNSAFE_QUERY.match(s) or not re.search(r"[а-яa-z]", clean(s)):
        return None
    return s


def _search(raw):
    s = clean(QUOTES.sub(" ", raw))
    where = bool(re.search(r"\b(?:почт\w*|писем|письм\w*|входящ\w*|сообщени\w*)\b", s))
    here = bool(re.search(r"\b(?:страниц\w*|документ\w*|текст\w*|экране|окне)\b", s))
    if not SEARCH.search(s) or (not where and not here):
        return None
    if re.search(r"интернет|в сети|сайт|по всему компьютер", s):
        return None
    goal = Goal.MAIL_QUERY if where else Goal.FIND
    query = slots(raw, goal).content
    if not query or UNSAFE_QUERY.match(query) or len(query) > 100:
        return None
    query = re.sub(
        r"^(?:(?:в письмах|среди сообщений|во входящих|в текущем окне|в этом окне|"
        r"в этом документе|в почтовом ящике|в тексте|сообщения|для|на экране)\s+)+",
        "",
        query,
        flags=re.IGNORECASE,
    )
    if clean(query) in {
        "то",
        "эту",
        "его",
        "это",
        "там",
        "что-нибудь",
        "слово",
        "фразу",
    }:
        return None
    return goal, query


def _elliptical(s, scores):
    """Nominal instructions omit an action verb. Require a decisive reader
    preference, an explicit direction or sort key and one compatible scope.
    Never supply a target or a search string from the probabilities.
    """
    if len(s.split()) > 9 or re.search(
        r"\b(?:и|когда|видно|видна|кто|где|котор\w*|кажется|уже|если|было|была|"
        r"как|почему|вчера|несколько|всех|инструкц\w*)\b|\d+",
        s,
    ):
        return None
    labels = ("up", "down", "sort", "back", "click", "mail_query", "find")
    best, second = sorted(labels, key=scores.get, reverse=True)[:2]
    if scores[best] < 0.77 or scores[best] - scores[second] < 0.10:
        return None
    if best in ("up", "down") and (
        re.search(r"\b(?:спис\w*|страниц\w*|документ\w*|лент\w*|окн\w*|таблиц\w*)\b", s)
        and re.search(
            r"\b(?:чуть|немного|хочу|бы|подним\w*|сдвин\w*|спуст\w*|дальше|можно|покажи)\b",
            s,
        )
    ):
        return best
    if best == "sort" and (
        re.search(r"\b(?:письм\w*|сообщени\w*|почт\w*|входящ\w*)\b", s)
        and re.search(
            r"\b(?:хочу|поставь|покажи|бы|пусть|нужно|наверх|сверху|первыми|в начале)\b",
            s,
        )
    ):
        return best
    if best == "back" and re.fullmatch(
        r"(?:верни|покажи|открой)(?: меня)? (?:на )?предыдущую страницу", s
    ):
        return best
    return None


def command(raw, reader):
    """An intent needs both a literal argument and a matching language signal."""
    s = clean(QUOTES.sub(" ", raw))
    if (
        len(raw) > 300
        or len(QUOTES.findall(raw)) > 1
        or AMBIGUOUS.search(s)
        or re.search(r"\b(?:не|если|может|или|либо)\b", s)
    ):
        return None
    scores = reader.scores(s)
    item = {}
    implicit = None if QUOTES.search(raw) else _elliptical(s, scores)
    if SCROLL.search(s) or implicit in ("up", "down"):
        up = bool(re.search(r"\b(?:вверх|кверху|выше|началу)\b", s))
        down = bool(re.search(r"\b(?:вниз|ниже|концу|книзу)\b", s))
        if up == down or re.search(
            r"\b(?:до|пока|раз|раза|разов|экран[а-я]*|дважды|трижды)\b|\d+", s
        ):
            return None
        if QUOTES.search(raw) or re.search(
            r"\b(?:нажми|открой|выбери|найди|и|затем)\b", s
        ):
            return None
        kind, goal = ("up", Goal.SCROLL_UP) if up else ("down", Goal.SCROLL_DOWN)
        if implicit in ("up", "down") and implicit != kind:
            return None
    elif TARGET.match(s):
        if not (target := _point(raw)):
            return None
        item["target"] = target
        kind, goal = "click", Goal.CLICK
    elif ORDER.search(s) or implicit == "sort":
        order = order_of(s)
        n = sum(
            bool(re.search(p, s))
            for p in ("отправител|автор", "дат[аеуы]|времени|свежи|новые", "непрочитан")
        )
        if (
            not order
            or n != 1
            or re.search(r"стар\w*|по возрастанию|внизу|последними|в конце", s)
        ):
            return None
        item["order"] = order.name
        kind, goal = "sort", Goal.SORT_MAIL
    elif found := _search(raw):
        goal, query = found
        item["content"] = query
        kind = "mail_query" if goal == Goal.MAIL_QUERY else "find"
    elif implicit == "back" or re.fullmatch(
        r"(?:вернись назад|назад|предыдущая страница|шаг назад)(?: в браузере)?", s
    ):
        kind, goal = "back", Goal.BROWSE_BACK
    else:
        return None
    if scores[kind] < 0.24:
        return None
    binding = Slots(
        target=item.get("target", ""),
        content=item.get("content", ""),
        order=Order[item.get("order", "NONE")],
    )
    validate(goal, binding)
    return {"goal": goal.name, **item}, scores[kind]
