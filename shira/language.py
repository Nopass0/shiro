"""Action vocabulary. Slots are opaque strings, never executable instructions."""

from __future__ import annotations
from dataclasses import dataclass, asdict
from functools import lru_cache
import re, unicodedata, zlib
import numpy as np

OPS = (
    "CLICK",
    "DOUBLE",
    "TYPE",
    "SCROLL_DOWN",
    "SCROLL_UP",
    "KEY",
    "OPEN_BROWSER",
    "OPEN_MAIL",
    "SORT_MAIL",
    "SEARCH",
    "WAIT",
    "STOP",
    "ASK",
    "CHAT",
    "CHESS",
    "REMEMBER",
    "RECALL",
    "FORGET",
)
ROLES = (
    "button",
    "link",
    "entry",
    "check",
    "tab",
    "menu",
    "window",
    "list",
    "icon",
    "text",
    "other",
)
LEXICON = """
save|сохранить|сохрани|сохранение|save file
save as|сохранить как|сохрани как
cancel|отмена|отмени|отменить
close|закрыть|закрой|закрытие|close window|закрыть окно|close this window
minimize|свернуть|сверни|свернуть окно|minimize this window
maximize|развернуть|разверни|развернуть окно|maximize this window
restore|восстановить|восстанови
settings|настройки|настройка|параметры|настройках|настройкам|preferences|options
search|поиск|поиска|найти|search box|search field|поисковая строка|строка поиска|search mail|поиск в почте
back|назад|go back|вернуться
forward|вперед|далее|go forward
next|следующий|дальше|продолжить|continue
yes|да|подтвердить|подтверждение|confirm
no|нет
ok|ок|хорошо|accept
help|помощь|справка|поддержка
inbox|входящие|входящих|входящим|inbox mail
mail|почта|почту|почты|почтовый ящик|gmail|яндекс почта|outlook|email
browser|браузер|браузера|google chrome|chrome|microsoft edge|edge|mozilla firefox|firefox|яндекс браузер
new tab|новая вкладка|новую вкладку|открыть новую вкладку|new tab button
tabs|вкладки|вкладок
reload|перезагрузить|обновить|обнови|обновление|refresh|reload page
drafts|черновики|черновиков
sent|отправленные|отправленных
send|отправить|отправь
reply|ответ|ответить
compose|написать|создать письмо|новое письмо
move to|переместить|перенести|переместить в|move|move to folder
archive|архив|архивировать|архивация|в архив
delete|удалить|удали|удаление|remove
trash|корзина|корзину|recycle bin
select all|выбрать все|выделить все|отметить все
sort|сортировать|сортировка|sort by|упорядочить
date|дата|по дате|сначала новые|newest first
sender|отправитель|по отправителю|отправители
unread|непрочитанные|непрочитанных|unread first|сначала непрочитанные
filter|фильтр|фильтры|filters
spam|спам
important|важные|помеченные
folder|папка|папку|папки
new folder|новая папка|создать папку
login|войти|вход|sign in|log in|авторизация
username|логин|имя пользователя|user name
password|пароль|пароля|код доступа
open|открыть|открытие
file|файл|файла|files|файлы
edit|изменить|правка|редактировать
new|создать|новый|добавить|add|create
copy|копировать|скопировать|копирование
paste|вставить|вставка
download|скачать|загрузить|скачивание
downloads|загрузки|загрузок
history|история|историю
home|главная|домой|начальная страница
start|пуск|начать
address bar|адресная строка|адресную строку|адрес|search or enter web address
profile|профиль|аккаунт|account
menu|меню|главное меню
more|еще|дополнительно|другие действия|more options
notification|уведомление|уведомления|notifications
play|воспроизвести|пуск видео
pause|пауза|приостановить
mute|выключить звук|без звука
volume|громкость|звука
calendar|календарь|календаря
notes|заметки|блокнот|notepad
calculator|калькулятор
explorer|проводник|file explorer
documents|документы|документов
desktop|рабочий стол|рабочего стола
task view|представление задач
taskbar|панель задач
name|имя|имени
message|сообщение|текст сообщения|сообщения
subject|тема|тему|тема письма
to|кому|получатель|адресат
print|печать|распечатать
apply|применить|примени
properties|свойства
fullscreen|на весь экран|полноэкранный режим|full screen
zoom in|увеличить|приблизить
zoom out|уменьшить|отдалить
undo|отменить действие|шаг назад
redo|повторить действие
""".strip()
CONCEPTS = [row.split("|") for row in LEXICON.splitlines()]
ALIASES = {v: row[0] for row in CONCEPTS for v in row}
WORD = re.compile(r"[^\W_]+", re.UNICODE)
QUOTES = re.compile(r'«([^»]+)»|“([^”]+)”|"([^"]+)"')
STOP_WORDS = set(
    "в на над из к по и или с пожалуйста кнопку кнопка поле ссылку значок иконку меню окно вкладку пункт элемент нажми щелкни кликни открой выбери ткни найди перейди press tap click choose open please select the on button icon link field named labeled this window".split()
)
SIDE = {
    "left": ("слева", "левую", "левый", "левое", "left"),
    "right": ("справа", "правую", "правый", "правое", "right"),
    "top": ("сверху", "верхний", "верхнюю", "верхнее", "top"),
    "bottom": ("снизу", "нижний", "нижнюю", "нижнее", "bottom"),
}


@dataclass(frozen=True)
class Element:
    label: str
    role: str = "other"
    box: tuple = (0.0, 0.0, 1.0, 1.0)
    enabled: bool = True
    sensitive: bool = False
    source: str = "uia"

    def json(self):
        return asdict(self)


@dataclass(frozen=True)
class Token:
    op: str
    target: str = ""
    value: str = ""

    def json(self):
        return asdict(self)

    def __post_init__(self):
        if self.op not in OPS:
            raise ValueError("Unknown operation")
        if any(
            not isinstance(x, str) or len(x) > 4096 or "\x00" in x
            for x in [self.target, self.value]
        ):
            raise ValueError("Bad slot")


def clean(s):
    return " ".join(
        WORD.findall(unicodedata.normalize("NFKC", s).casefold().replace("ё", "е"))
    )


def quoted(s):
    return [next(v for v in m.groups() if v is not None) for m in QUOTES.finditer(s)]


def extract(op, s):
    q = quoted(s)
    if op in ("TYPE", "SEARCH"):
        if q:
            tail = QUOTES.sub(" ", s)
            m = re.search(
                r"(?:в поле|в строку|в графу|into|in field)\s+(.+?)\s*$", tail, re.I
            )
            if len(q) >= 2 and re.search(
                r"(?:поле|строку|графу|field)\s*$", s[: QUOTES.search(s).start()], re.I
            ):
                return Token(op, q[0], q[1])
            return Token(
                op,
                q[1]
                if len(q) > 1
                else m[1]
                if m
                else "поиск"
                if op == "SEARCH"
                else "",
                q[0],
            )
        if op == "SEARCH":
            return Token(
                op,
                "поиск",
                re.sub(
                    r"^.*?(?:поищи|найди|ищи|search for|search)\s+", "", s, flags=re.I
                ),
            )
        match = re.search(
            r"(?:введи|напечатай|набери|впиши|вставь|type|enter)\s+(.+?)(?:\s+(?:в поле|в строку|в графу|into|in field)\s+(.+))?$",
            s,
            re.I,
        )
        return Token(op, match[2] or "" if match else "", match[1] if match else "")
    if op == "KEY":
        key = re.search(
            r"(?i)(?:ctrl\s*\+\s*[acfzly]|alt\s*\+\s*(?:tab|left)|enter|escape|esc|tab|f5|ввод|энтер|эскейп)\b",
            s,
        )
        return Token(op, value=re.sub(r"\s+", "", key[0].lower()) if key else "")
    if op == "SORT_MAIL":
        criteria = (
            "отправитель"
            if "отправител" in s.lower() or "sender" in s.lower()
            else "непрочитанные"
            if re.search("непрочит|unread", s, re.I)
            else "дата"
            if re.search("дат[аеыу]|date|новые", s, re.I)
            else ""
        )
        return Token(op, criteria)
    if op in ("REMEMBER", "RECALL", "FORGET", "CHESS", "CHAT"):
        return Token(op, value=s)
    return Token(op, q[0] if q else s if op in ("CLICK", "DOUBLE") else "")


@lru_cache(maxsize=2048)
def words(s):
    plain = clean(s)
    bits = plain.split()
    if plain in ALIASES:
        return (ALIASES[plain],)
    out = []
    i = 0
    while i < len(bits):
        for n in range(min(5, len(bits) - i), 0, -1):
            phrase = " ".join(bits[i : i + n])
            if phrase in ALIASES:
                out.append(ALIASES[phrase])
                i += n
                break
        else:
            if bits[i] not in STOP_WORDS:
                out.append(bits[i])
            i += 1
    return tuple(out)


def ngrams(s, n):
    return {s[i : i + n] for i in range(len(s) - n + 1)}


def overlap(x, y):
    common = len(x & y)
    return common / max(1, len(x)), common / max(1, len(y)), common / max(1, len(x | y))


def hash_ids(text, buckets=4096, limit=72):
    parts = clean(QUOTES.sub(" slot ", text[:512])).split()
    feats = ["w/" + p for p in parts] + ["a/" + p for p in parts[:2]]
    for w in parts:
        pad = "^" + w + "$"
        feats.extend("c/" + pad[i : i + 3] for i in range(len(w)))
    ids = [zlib.crc32(x.encode()) % (buckets - 1) + 1 for x in feats[:limit]]
    return ids + [0] * (limit - len(ids))


@lru_cache(maxsize=2048)
def view(label):
    label = label[:180]
    raw = clean(label)
    w = words(label)
    canon = " ".join(w)
    return raw, set(raw.split()), set(w), canon, ngrams(raw, 3), ngrams(canon, 2)


def features(query, element, command=""):
    a, b, c, d, e, f = view(query)
    u, v, w, z, j, k = view(element.label)
    x1, y1, x2, y2 = element.box
    x = (x1 + x2) / 2
    y = (y1 + y2) / 2
    cmd = clean(command or query).split()
    side = [float(any(s in cmd for s in group)) for group in SIDE.values()]
    role = element.role
    hinted = [
        float(any(wd in cmd for wd in group))
        for group in [
            ("кнопку", "button"),
            ("ссылку", "link"),
            ("поле", "field"),
            ("вкладку", "tab"),
        ]
    ]
    role_flags = [float(role == r) for r in ROLES]
    rf = [
        p * float(role == r) for p, r in zip(hinted, ["button", "link", "entry", "tab"])
    ]
    return [
        float(a == u),
        float(d == z and bool(d)),
        float(bool(u) and u in a),
        float(bool(a) and a in u),
        float(bool(z) and z in d),
        float(bool(d) and d in z),
        *overlap(b, v),
        *overlap(c, w),
        *overlap(e, j),
        *overlap(f, k),
        float(u.startswith(a) and bool(a)),
        float(a.endswith(u) and bool(u)),
        float(element.enabled),
        float(element.sensitive),
        *role_flags,
        *rf,
        *hinted,
        *side,
        *[l * r for l, r in zip(side, [1 - x, x, 1 - y, y])],
        x,
        y,
        x2 - x1,
        y2 - y1,
    ]


FEATURE_COUNT = len(features("x", Element("x")))


def matrix(target, nodes, command=""):
    return np.asarray(
        [features(target, n, command) for n in nodes], np.float32
    ).reshape(-1, FEATURE_COUNT)
