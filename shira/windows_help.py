"""Read-only Russian Windows help. No action, external request or task is created."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .help_intent import aligned
from .reply_match import WIDTH, feature, normalize, view

FILE = "windows_help.npz"
SCOPES = {
    "edge": r"edge|эдж\w*|едж\w*",
    "chrome": r"chrome|хром\w*",
    "word": r"word|ворд\w*",
    "excel": r"excel|эксел\w*|эксэл\w*|ексел\w*",
    "gmail": r"gmail|джим[еэ]йл\w*|гм[еэ]йл\w*|(?:почт\w* (?:гугл\w*|google)|(?:гугл\w*|google) почт\w*)",
    "explorer": r"проводник\w*",
    "browser": r"браузер\w*",
}
APPS = {k: re.compile(r"\b(?:" + s + r")\b") for k, s in SCOPES.items()}
SCOPE = {"word", "excel", "gmail", "windows", "browser", "edge", "explorer"}
BLOCK = re.compile(
    r"\b(?:парол|шифро|деинстал|смен[ауы] владельца|конфиденц|взлом|приватност|слежени|реестр|вирус|сбросить систему|язык интерфейс)\w*\b"
    r"|\b(?:айфон|айпад|смартфон|телефон|андроид|планшет|макбук|макос|линукс|убунту|мак(?:бук|ос|е)?\b|сафари|файрфокс|мозил|либр|опер[аеуы]|яндекс|аутлук|телеграм|вайбер|ватсап|фотошоп|повершелл|терминал|администр|ошибк|запрещ|пропал|сломал|перестал|нельзя|зависл|опасн|отлича|разниц|вместе)\w*\b"
    r"|\b(?:напечатай|удали|сохрани|открой|нажми|переключи|запусти|установи|сделай|пришли|выполни|запомни|отправь|рассортируй)\b"
    r"|\bне (?:запуск|работа|откр|нажим|получа|переключ|включ|помог|видн|уда[её]|отображ|отвеча|наход|устанавл|сохраня|меня(?:ет|ется|ют)|реагир|отправ|загружа|видит)\w*\b"
)
QUESTION = re.compile(
    r"\b(?:где|куд[ау]|откуда|как\w*|чем|можно|нужно|возможно|есть|что|почему|ли|зачем|какой|доступн\w*)\b"
)
LATIN = {
    "edge",
    "google",
    "microsoft",
    "chrome",
    "excel",
    "word",
    "windows",
    "gmail",
    "inprivate",
    "win",
}
NFEAT = 44
HID = 16


@dataclass(frozen=True)
class Card:
    key: str
    source: str
    scope: str
    terms: tuple
    reply: str
    queries: tuple[str, ...]


def checksum(path):
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def read(path):
    cards = []
    seen = set()
    for line in path.read_text("utf8").splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        key, source, scope, groups, reply, queries = line.split("\t")
        terms = tuple(tuple(group.split("|")) for group in groups.split())
        qs = tuple(normalize(q) for q in queries.split("|"))
        if not (
            re.fullmatch("[a-z]{2,32}", key)
            and re.fullmatch("[a-z]+", source)
            and key not in seen
            and scope in SCOPE
            and len(terms) >= 1
            and all(p for group in terms for p in group)
            and 10 <= len(reply) < 350
            and len(qs) == 4
            and all(qs)
        ):
            raise ValueError("malformed Windows help entry")
        cards.append(Card(key, source, scope, terms, reply, qs))
        seen.add(key)
    if (
        len(cards) < 2
        or len(cards) > 384
        or len({q for c in cards for q in c.queries}) != len(cards) * 4
    ):
        raise ValueError("unpaired or duplicate help prompts")
    return cards


CONDITIONAL = re.compile(
    r"\b(?:расписан\w*|списан\w*|таймер\w*|вечером|завтра|регулярн\w*|ежедневн\w*|"
    r"кажды\w*|кто|права|право|доступ\w*|владел\w*|запланир\w*)\b"
)


def restrict(query):
    q = normalize(query)
    words = frozenset(q.split())
    if (
        not 2 <= len(words) <= 21
        or BLOCK.search(q)
        or CONDITIONAL.search(q)
        or not QUESTION.search(q)
        or any(w not in LATIN for w in re.findall(r"[a-z]+", q))
        or set(re.findall(r"\d+", q)) - {"10", "11"}
        or re.search(r"(?:[{}\[\]<>_/\n\\]|[.!?].+\w)", query)
    ):
        return set()
    apps = {k for k, p in APPS.items() if p.search(q)}
    if "edge" in apps or "chrome" in apps:
        apps.discard("browser")
    if len(apps) > 1:
        return set()
    if "edge" in apps:
        return {"browser", "edge"}
    if "chrome" in apps:
        return {"browser"}
    return apps or {"windows", "browser", "explorer"}


# An action can have a different object even when all of its keywords
# are present. These exclusions concern only these named help articles.
EXCLUDE = {
    "rename": (
        "меню",
        "прилож",
        "игр",
        "окн",
        "компьют",
        "учетн",
        "пользова",
        "иконк",
        "панел",
        "диск",
    ),
    "lock": ("автомат", "тайм", "расписан", "через", "минут", "секунд", "час", "сайт"),
    "capture": ("аудио", "видео", "трансляц", "камера", "камеры", "обрез"),
    "startup": (
        "обнов",
        "горяч",
        "клави",
        "заставк",
        "игр",
        "установ",
        "скача",
        "таймер",
        "очеред",
    ),
    "redline": ("печат", "цвет", "автор", "подсветк", "оформ", "остав"),
    "replace": ("вернут", "возвр", "обратн", "исключ", "кроме", "регистр", "формат"),
    "mailfrom": (
        "убра",
        "заблок",
        "спрят",
        "фальшив",
        "провер",
        "отлич",
        "распозн",
        "мошеннич",
        "подозрит",
        "спам",
    ),
    "alltabs": ("закры", "восстан", "настрой", "удал"),
    "downloads": (
        "очист",
        "сброс",
        "поменя",
        "стере",
        "настро",
        "папк",
        "скорост",
        "лимит",
        "огранич",
        "блокир",
    ),
    "tabopen": ("групп", "сохран", "набор", "закрыт", "оставш", "прошл"),
    "tabclose": ("все", "разом", "пакет", "групп"),
    "bookmarks": ("диск", "экспорт", "импорт", "файл", "синхрон", "хран"),
    "closedesk": (
        "удаленн",
        "перекл",
        "выкл",
        "не",
        "ярлык",
        "файл",
        "знач",
        "прилож",
        "папк",
        "фон",
        "иконк",
    ),
    "desktop": ("ярлык", "файл", "знач", "папк", "фон", "иконк"),
    "layout": ("добав", "установ", "кнопку", "назнач"),
    "dictation": (
        "язык",
        "расклад",
        "громк",
        "аудио",
        "запись",
        "микрофон",
        "наушник",
        "гарнитур",
        "устройств",
        "подключ",
        "внешн",
        "источник",
        "несколько",
    ),
    "url": (
        "абсолют",
        "относител",
        "получател",
        "измен",
        "созда",
        "коротк",
        "сократи",
        "рассыл",
        "переда",
        "добав",
        "пересла",
        "заметк",
        "айпи",
    ),
    "browserhistory": (
        "загруз",
        "скачан",
        "очист",
        "стере",
        "выключ",
        "отключ",
        "останов",
        "удал",
    ),
    "settings": ("блокир", "запрет", "доступ", "отключ", "скрыт", "заблок"),
    "findpage": ("все", "разом", "одновремен", "нескольк", "сразу"),
    "bookmark": ("все", "групп"),
    "paragraph": ("коммент", "примечан"),
    "mailsize": ("квот", "свободн", "хран", "лимит"),
    "mailrule": ("вручн", "без", "отключ"),
    "preview": (
        "размер",
        "пут",
        "имя",
        "назван",
        "свойств",
        "количе",
        "число",
        "вес",
        "сумм",
    ),
}


def applicable(card, v, scopes):
    """Check what is being requested, including polarity before similarity."""
    if card.scope not in scopes or not all(
        any(w.startswith(group) for w in v[1]) for group in card.terms
    ):
        return False
    return compatible(card, v)


def compatible(card, v):
    """Reject conflicting operands even when the speech model is confident."""
    q = v[0]
    if not aligned(card, q):
        return False
    if (
        card.key == "clear"
        and re.search(
            r"\bудал\w* (?:\w+ ){0,5}(?:слов|текст|абзац|строк|строч|предлож)\w*\b", q
        )
        and not re.search(r"\bудал\w* (?:вс[её] )?форматирован\w*\b", q)
    ):
        return False
    if card.key == "rename" and "меню" in v[1]:
        return False
    if card.key == "startup" and any(w.startswith("обнов") for w in v[1]):
        return False
    if card.key in EXCLUDE and any(w.startswith(EXCLUDE[card.key]) for w in v[1]):
        return False
    if card.scope == "gmail" and re.search(
        r"\b(?:без|кроме|не|исключ\w*|отключ\w*|удал\w*|очист\w*|стереть|экспорт\w*|скач\w*|перенес\w*)\b",
        q,
    ):
        return False
    if card.key not in {"mailundo", "closedesk", "clear"} and re.search(
        r"\b(?:отмен\w*|удал\w*|восстанов\w*|назнач\w*|переназнач\w*|избав\w*|запрет\w*)\b",
        q,
    ):
        return False
    if card.key in {
        "layout",
        "lock",
        "dictation",
        "history",
        "incognito",
    } and re.search(
        r"\b(?:отключ\w*|деактив\w*|выключ\w*|стере\w*|очист\w*|сброс\w*|поменять клавиш\w*)\b",
        q,
    ):
        return False
    return not (
        card.key == "link"
        and re.search(
            r"\b(?:сноск\w*|оглавлен\w*|перекрест\w*|концев\w*|источник\w*)\b", q
        )
    )


def examples(cards):
    return [[view(q) for q in card.queries] for card in cards]


# Words that change phrasing but typically do not specify a different object.
FUNCTION = (
    "chrome",
    "edge",
    "excel",
    "gmail",
    "microsoft",
    "windows",
    "word",
    "без",
    "брау",
    "быст",
    "вариан",
    "весь",
    "винд",
    "вмес",
    "возмо",
    "ворд",
    "врем",
    "всех",
    "вспомн",
    "вызв",
    "вызыв",
    "где",
    "главн",
    "гмей",
    "горя",
    "гугл",
    "дайт",
    "делат",
    "джим",
    "доку",
    "дост",
    "доста",
    "единич",
    "есть",
    "инстр",
    "иска",
    "использ",
    "как",
    "кака",
    "каким",
    "каку",
    "клав",
    "клави",
    "кноп",
    "когд",
    "комбина",
    "компь",
    "котор",
    "куд",
    "куда",
    "курсор",
    "любо",
    "мене",
    "моего",
    "моей",
    "моем",
    "можн",
    "можно",
    "мои",
    "моим",
    "моих",
    "мыш",
    "над",
    "нажа",
    "найти",
    "напом",
    "настоль",
    "нахо",
    "ноут",
    "нужен",
    "нужн",
    "обыч",
    "один",
    "откр",
    "отку",
    "пожал",
    "покаж",
    "польз",
    "помог",
    "помощью",
    "попа",
    "попасть",
    "после",
    "правиль",
    "програ",
    "прост",
    "прям",
    "прямо",
    "работ",
    "расскажи",
    "реши",
    "само",
    "самои",
    "сделат",
    "скаж",
    "следу",
    "совсе",
    "сочет",
    "спос",
    "способ",
    "сраз",
    "сразу",
    "тако",
    "текущ",
    "тепер",
    "тогда",
    "толь",
    "увиде",
    "удобн",
    "узнать",
    "файл",
    "хоте",
    "хочу",
    "хром",
    "через",
    "чтоб",
    "чтобы",
    "щас",
    "эксе",
    "эксэ",
    "этог",
    "этом",
)


def novelty(a, card, current, order):
    # Evidence available to the client only. Never look at the omitted query.
    allowed = set.union(*(set(current[k][3]) for k in order))
    allowed.update(view(normalize(card.reply))[3])
    anchors = tuple(term for group in card.terms for term in group)
    remaining = [
        w
        for w in a[1]
        if len(w) >= 4
        and w[:4] in a[3]
        and not w.startswith(FUNCTION)
        and w[:4] not in allowed
        and not w.startswith(anchors)
    ]
    verbs = sum(
        w.endswith(
            ("ть", "ться", "чь", "ти", "ется", "утся", "ать", "яется", "ить", "ли")
        )
        for w in remaining
    )
    return [
        min(3, len(remaining)) / 3,
        len(remaining) / max(1, len(a[2])),
        min(2, verbs) / 2,
        max((min(len(w), 13) for w in remaining), default=0) / 13,
        float(not remaining),
    ]


def candidates(a, vector, views, embeddings, cards, scopes, omit=None, training=False):
    sims = (embeddings @ vector).reshape(len(views), -1)
    if omit is not None:
        sims[omit] = -2
    peak = sims.max(1)
    supported = [i for i, c in enumerate(cards) if applicable(c, a, scopes)]
    if not training and not supported:
        return []
    top = [int(k) for k in np.argsort(-peak, kind="stable")[:5]]
    rows = []
    pool = list(dict.fromkeys([*top, *supported])) if training else supported
    for index in pool:
        others = [j for j in top if j != index]
        card = cards[index]
        runners = [j for j in supported if j != index]
        covered = sum(any(w.startswith(group) for w in a[1]) for group in card.terms)
        current = views[index]
        order = [k for k in np.argsort(-sims[index]) if sims[index, k] > -1.5]
        if len(order) < 2:
            continue
        x = np.asarray(
            [feature(a, current[k], sims[index, k]) for k in order], np.float32
        )
        roots = a[3]
        union = set.union(*(set(current[k][3]) for k in order))
        leftover = len(roots - union)
        info = [
            x[1, 0],
            x[:, 0].mean(),
            x[0, 0] - max(peak[others]),
            x[1, 0] - max(peak[others]),
            x[:, 4].max(),
            x[:, 7].max(),
            x[:, 7].mean(),
            x[:, 10].mean(),
            x[:, 13].max(),
            x[:, 19].mean(),
            leftover / max(1, len(roots)),
            min(leftover, 5) / 5.0,
            float(card.scope in scopes),
            float(index in supported),
            covered / len(card.terms),
            x[0, 0] - (max(peak[runners]) if runners else 0.5),
            float(len(supported) == 1),
            *novelty(a, card, current, order),
        ]
        rows.append((index, np.concatenate([x[0], np.asarray(info, np.float32)])))
    return rows


def neural(x, weights):
    mu, sd, w, b, p, c = weights
    return np.tanh(((x - mu) / sd).clip(-5, 5) @ w.T + b) @ p + c[0]


class Help:
    def __init__(self, root, source=Path("data/windows_help.tsv")):
        self.cards = read(source)
        self.views = examples(self.cards)
        self.lookup = {q: i for i, c in enumerate(self.cards) for q in c.queries}
        with np.load(Path(root) / FILE, allow_pickle=False) as z:
            if str(z["digest"].item()) != checksum(source):
                raise ValueError("help and model do not match")
            self.embeddings = z["embeddings"]
            self.weights = tuple(z[f"w{i}"] for i in range(6))
            self.cut = float(z["cut"].item())
        shapes = [
            (4 * len(self.cards), WIDTH),
            (NFEAT,),
            (NFEAT,),
            (HID, NFEAT),
            (HID,),
            (HID,),
            (1,),
        ]
        if (
            not all(
                x.shape == shape and x.dtype == np.float32 and np.isfinite(x).all()
                for x, shape in zip(
                    (self.embeddings, *self.weights), shapes, strict=True
                )
            )
            or np.any(self.weights[1] <= 0)
            or not -20 <= self.cut <= 20
        ):
            raise ValueError("invalid help model")

    def possible(self, q, raw):
        # Only reserve a clearly interrogative, standalone utterance. All
        # matches are rechecked by choose after normal privacy checks.
        scopes = restrict(raw)
        if not scopes:
            return False
        v = view(q)
        return q in self.lookup or any(applicable(c, v, scopes) for c in self.cards)

    def choose(self, a, vector, raw, cut=None):
        scopes = restrict(raw)
        if not scopes:
            return None
        idx = self.lookup.get(a[0])
        if idx is not None and self.cards[idx].scope in scopes:
            return self.cards[idx], 20.0
        rows = candidates(a, vector, self.views, self.embeddings, self.cards, scopes)
        threshold = self.cut if cut is None else cut
        valid = []
        for i, x in rows:
            score = float(neural(x, self.weights))
            if score >= threshold and x[0] > 0.45 and x[22] > 0.32:
                valid.append((score, i))
        valid.sort(reverse=True)
        if not valid or len(valid) > 1 and valid[0][0] - valid[1][0] < 1.0:
            return None
        score, i = valid[0]
        return self.cards[i], score


# The screen keeps copyable operators. Read their meaning instead of a string
# of Latin letters, slashes and colons. Only a verified guide can use this.
SPOKEN = {
    "move": "Зажми Виндоус вместе с ши́фтом и нажми стрелку в сторону другого экрана.",
    "properties": "Выбери файл или папку в проводнике. Нажми а́льт и э́нтер.",
    "lock": "Нажми две клавиши, Виндоус и э́ль. Экран заблокируется, а программы останутся открыты.",
    "switchdesk": "Удерживай Виндоус и контро́л, затем нажимай стрелку влево или вправо.",
    "history": "Нажми Виндоус и ви́. Выбери из списка то, что хочешь вставить. Если история бу́фера была выключена, старых копий там не будет.",
    "capture": "Удерживай Виндоус и шифт, затем нажми э́с. Выбери прямоугольник и выдели мышкой нужную область. Чтобы вставить снимок, нажми контро́л и ви́.",
    "url": "В браузере нажми контро́л и э́ль, чтобы выделить адрес страницы. Для копирования нажми контро́л и си́.",
    "absolute": "В формуле выдели ссылку на ячейку и нажимай эф четыре. Знак доллара перед буквой закрепляет столбец, а перед числом закрепляет строку.",
    "mailunread": "Я вывела запрос для непрочитанных писем. Скопируй его в строку поиска Джимейл. Если нужны только входящие, добавь в начало второй запрос через пробел.",
    "mailfrom": "Вставь в поиск Джимейл команду с экрана и сразу после двоеточия напиши имя или адрес отправителя.",
    "mailattach": "Вставь в поиск Джимейл первую команду с экрана. Чтобы найти вложения определённого типа, через пробел добавь вторую команду с нужным расширением.",
    "mailsize": "Я показала, как найти в Джимейл письма больше десяти мегабайт. Можно подставить другое число.",
    "maildate": "В поиске Джимейл укажи границы по образцу на экране. Сначала год, потом месяц и день через косую черту. Пример найдёт письма до начала две тысячи двадцать пятого года.",
    "mailsubject": "Скопируй в поиск Джимейл команду с экрана. После двоеточия напиши нужное слово. Если ищешь точную фразу в теме, возьми её в кавычки.",
}


# Transliterate a key only in a verified local help answer. Do not replace
# letters in an address, a filename, a copied instruction or user input.
KEYS = {
    "Win": "Виндоус",
    "Ctrl": "контро́л",
    "Shift": "шифт",
    "Alt": "альт",
    "Enter": "э́нтер",
    "Tab": "таб",
    "Fn": "эф э́н",
    "Home": "хо́ум",
    "End": "энд",
    "PageDown": "пейдж да́ун",
    "PageUp": "пейдж ап",
    "F2": "эф два",
    "F3": "эф три",
    "F4": "эф четыре",
    "F11": "эф одиннадцать",
    "0": "ноль",
    "1": "один",
    "8": "восемь",
    "B": "би́",
    "C": "си́",
    "D": "ди́",
    "E": "и́",
    "F": "э́ф",
    "H": "э́йч",
    "I": "а́й",
    "J": "дже́й",
    "K": "ке́й",
    "L": "э́ль",
    "M": "э́м",
    "N": "э́н",
    "O": "о́у",
    "P": "пи́",
    "R": "а́р",
    "S": "э́с",
    "T": "ти́",
    "V": "ви́",
    "W": "да́бл ю",
}
PRODUCTS = {
    "Windows": "Виндоус",
    "Chrome": "Хром",
    "Edge": "Эдж",
    "Gmail": "Джимейл",
    "Word": "Ворд",
    "Excel": "Эксель",
    "Microsoft": "Майкрософт",
}
CHORD = re.compile(r"\b[A-Za-z0-9]+(?:\+[A-Za-z0-9]+)*\b")


def _spoken_key(m):
    item = m.group(0)
    if item in PRODUCTS:
        return PRODUCTS[item]
    parts = item.split("+")
    if any(p not in KEYS for p in parts):
        return item
    sounds = [KEYS[p] for p in parts]
    if len(sounds) == 1:
        return sounds[0]
    return ", ".join(sounds[:-1]) + " и " + sounds[-1]


def narration(key, reply=None):
    if not key.startswith("help."):
        return None
    if key[5:] in SPOKEN:
        return SPOKEN[key[5:]]
    if reply:
        spoken = CHORD.sub(_spoken_key, reply)
        if spoken != reply and len(spoken) <= 350:
            return spoken
    return None
