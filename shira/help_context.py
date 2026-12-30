"""A pairwise verifier for long, read-only computer questions.

The current question and the introduction are encoded separately. Similarity
to a situation alone never suffices. Every result is a local article id.
"""

from __future__ import annotations

import re
from collections import defaultdict
from pathlib import Path

import numpy as np

from .continuation import ASK, FOLLOW, TOPIC
from .memory import sensitive
from .reply_match import WIDTH, matrix, normalize, view
from .windows_help import APPS, BLOCK, LATIN, checksum, compatible, neural

STORIES = Path("data/windows_help_stories.tsv")
FILE = "help_context.npz"
BAD = re.compile(
    r"\b(?:стоп|стой|отмен[аи]|хватит|пауза|закрой|замени|нажми|проверь|напиши|убери|отключи|создай|отметь|скопируй|забудь|найди|удали|останови|установи|обнови|скачай|вставь|пароль|покажи|позвони|пришли|отправь|перешли|запусти|запомни|открой|удаленно|сохрани|уведомляй)\b"
)
OTHER = re.compile(
    r"\b(?:андроид\w*|линукс\w*|инстаграм\w*|телеграм\w*|телефон\w*|админ\w*|айфон\w*|опер[аеуы]|макбук\w*|сафари\w*|скрипт\w*|корпоративн\w*|политик\w*|аутлук\w*|макрос\w*|расширени[еяю] браузер\w*|автоматизац\w*|смартфон\w*|серве[р]\w*|файрфокс\w*|рассылк\w* через|мобильн\w*|яндекс\w*)"
)
SPLIT = re.compile(
    r"\b(?:ка[кч]\w*|где|откуда|куда|чем|зачем|почему|есть ли|можно|может|каким|что|что бы|а как|надо ли|какую|котор\w+ клавиш\w*|какие|подскажи|кто знает|помоги)\b"
)
IGNORED = frozenset(
    (
        "иногда",
        "нужно",
        "вообще",
        "надо",
        "пожалуйста",
        "помоги",
        "подскажи",
        "сейчас",
        "потом",
        "который",
        "этого",
        "того",
        "перед",
        "меня",
        "такой",
        "можно",
        "есть",
        "почему",
        "могу",
        "хочу",
        "сделать",
        "есть",
        "тогда",
        "именно",
        "сразу",
        "только",
        "будет",
        "чтобы",
        "сегодня",
        "снова",
        "клавиши",
        "через",
        "куда",
        "какие",
        "какой",
        "нажать",
        "вопрос",
        "слушай",
        "какую",
        "сказать",
        "скажите",
    )
)
SUGGEST = re.compile(
    r"\b(?:что нажать|что жать|какие кнопки|а где|надо сделать|что делать|где это|что за клавиш\w*|как это|куда нажать|куда жать|как быть|как лучше|сочетание клавиш)\b"
)
KNOWN = re.compile(
    r"\b(?:д[жз]\w?м[еэи]\w*|ж[ыеи]ме\w*|эксе\w*|ксел\w*|ексел\w*|винд\w*|ввинд\w*)"
)
TYPOS = {
    "gmail": r"\b(?:д[жз][ие]м+\w*|джемел\w*|гимейл\w*|гугл\w* почт\w*|почт\w* гугл\w*)",
    "word": r"\b(?:во[рл]т[ае]?|форде|вор[дт]\w*)",
    "excel": r"\b(?:и?ксе[лр]\w*|ексел\w*|э[кг]сел\w*|[ие]ксел\w*)",
}
ALTERNATE = {k: re.compile(p) for k, p in TYPOS.items()}
ROOTS = {
    "gmail": r"письм\w*|писем|тема письма|вложени\w*|почт\w*|архив\w*|отправител\w*",
    "excel": r"столб\w*|лист\w*|ячей\w*|формул\w*|диапазон\w*|итог\w*|книг\w*|шапк\w*|таблиц\w*|колонк\w*",
    "word": r"текст\w*|абзац\w*|отступ\w*|заглавн\w*|знак\w*|документ\w*|строчн\w*|правк\w*|редакти\w*",
    "browser": r"вкладк\w*|вкладо\w*|сайт\w*|закладк\w*|закладо\w*|загрузк\w*|адресн\w*|инкогнито|полноэкран\w*|страниц\w*",
    "explorer": r"файл\w*|папк\w*|папо\w*|каталог\w*|эскиз\w*",
    "windows": r"винд\w*|ноутбук\w*|монитор\w*|экран\w*|буфер\w*|копир\w*|скопир\w*|окон\w*|окн\w*|рабоч\w* стол\w*|компьютер\w*|раскладк\w*|панел\w*",
}
TOPICS = {k: re.compile(r"\b(?:" + p + r")\b") for k, p in ROOTS.items()}


def stories(cards, path=STORIES):
    result = {}
    for line in path.read_text("utf8").splitlines():
        if not line or line.startswith("#"):
            continue
        k, left, right = line.split("\t")
        if k in result or not left or not right:
            raise ValueError("invalid guide context")
        result[k] = (left, right)
    if set(result) != {c.key for c in cards}:
        raise ValueError("wrong story table")
    return [result[c.key] for c in cards]


def question(raw):
    """Return normalized text only for a plausible, bounded, non-command question."""
    if not isinstance(raw, str) or not 32 <= len(raw) <= 272 or sensitive(raw):
        return ""
    if re.search(r"[{\}\[\]<>_/\n\\@=]|[?!].+\w", raw):
        return ""
    q = normalize(raw)
    if not 10 <= len(q.split()) <= 40 or not (
        ASK.search(q)
        or SUGGEST.search(q)
        or "?" in raw
        or ". " in raw
        and FOLLOW.match(normalize(raw.rsplit(". ", 1)[1]))
    ):
        return ""
    if BAD.search(q) or BLOCK.search(q) or OTHER.search(q):
        return ""
    if set(re.findall(r"[a-z]+", q)) - LATIN - {"pdf", "png", "jpg", "xlsx", "docx"}:
        return ""
    if set(re.findall(r"\d+", q)) - {"10", "11"}:
        return ""
    if not (
        TOPIC.search(q) or KNOWN.search(q) or any(p.search(q) for p in APPS.values())
    ):
        return ""
    return q


def segments(q):
    found = list(SPLIT.finditer(q))
    i = next(
        (
            m.start()
            for m in reversed(found)
            if m.start() > len(q) * 0.20
            and len(q) - m.start() > 9
            and m.group() != "что"
        ),
        0,
    )
    return (q[:i].strip(), q[i:]) if i else ("", q)


def scopes(q):
    apps = {k for k, p in APPS.items() if p.search(q)}
    apps.update(k for k, p in ALTERNATE.items() if p.search(q))
    if "chrome" in apps or "edge" in apps:
        apps.discard("browser")
    if len(apps) > 1:
        return {"conflict"}, set()
    named = set(apps)
    if "edge" in named:
        named.add("browser")
    if "chrome" in named:
        named = {"browser"}
    implicit = {k for k, p in TOPICS.items() if p.search(q)}
    return named, implicit


# Distinguish the named operation from neighboring tasks that require
# another answer. No application, task state or clipboard is obtained here.
LIMITS = {
    "freeze": r"печат\w*|распеч\w*|страниц\w*|повтор\w*",
    "absolute": r"цен\w*|сумм\w*|в[ао]лют\w* кроме|курсор\w*|печать|друг\w+ лист\w*",
    "zoom": r"не меняя|не менял\w*|только одн\w*|сохран\w* для|навсегда|разн\w* масштаб\w*",
    "sum": r"по услов\w*|разн\w+ лист\w*|нескольк\w+ лист\w*|часть|лишь|только|в разных|уникал\w*",
    "digits": r"округл\w*|скрыт\w*|дроб\w*|после запят\w*|средн\w*|восстанов\w*|обратн\w*",
    "mailrule": r"недел\w*|месяц\w*|дн\w*|после|врем\w*|таймер\w*",
    "mailundo": r"вчера|час\w*|ранее|позавчера|настро\w*|вход\w*",
    "maildate": r"минут\w*|секунд\w*|час\w*",
    "alltabs": r"текстов\w*|выгруз\w*|на друг\w*|экспорт\w*|из файл\w*|закрыт\w* вклад\w*",
    "mailattach": r"откры\w+ все|пересл\w*|сохрани\w*|удал\w*|не сохран\w*",
    "paragraph": r"интервал\w*|расстоян\w*",
    "selectrow": r"пуст\w*|заполн\w*|цвет\w*|только",
    "selectcol": r"пуст\w*|заполн\w*|цвет\w*|только",
    "rename": r"ярлык\w*|групп\w*|пакет\w*|массов\w*",
    "history": r"печа\w*|очист\w*|удал\w*|скольк\w*|распеч\w*|выключ\w*|запрет\w*",
    "home": r"поверх|навсегда",
    "settings": r"режим\w*|сон|сна|принтер\w*|настроить|найт\w+ потер\w*",
}
EXTRA = {k: re.compile(r"\b(?:" + v + r")\b") for k, v in LIMITS.items()}


def permitted(card, q):
    p = EXTRA.get(card.key)
    return not (p and p.search(q))


def terms(q):
    keep = [w for w in q.split() if len(w) > 2 and w not in IGNORED]
    return frozenset(w[:4] for w in keep), frozenset(
        (w + " ")[i : i + 3] for w in keep for i in range(len(w) - 1)
    )


def similarity(a, b):
    n = len(a & b)
    return n / max(1, len(a)), n / max(1, len(b)), 2 * n / max(1, len(a) + len(b))


def features(q, bases, corpus, drop=None):
    prefix, tail = segments(q)
    semantic = bases @ corpus.embeddings.T
    # Channel one covers the entire question. Channel two omits the preamble.
    semantic = semantic.reshape(2, len(corpus.cards), 7)
    if drop is not None:
        semantic[:, drop[0], drop[1]] = -2
    selected = semantic[:, :, 0:4].max(2)
    direct = semantic[:, :, [4, 5, 6]]
    roots, letters = terms(q)
    tail_roots, tail_letters = terms(tail)
    prefix_roots = terms(prefix)[0]
    names, implicit = scopes(q)
    extra = np.zeros((len(corpus.cards), 6), np.float32)
    for tag, wordset in enumerate((roots, letters, tail_roots, tail_letters)):
        for term in sorted(wordset):
            indices, weight = corpus.postings[tag % 2].get(term, ((), 0))
            if len(indices):
                extra[indices, tag] += weight
    extra[:, 4] = np.max(semantic[0], 1)
    extra[:, 5] = np.max(semantic[1], 1)
    extra[:, 0:4] /= np.maximum(1, extra[:, 0:4].max(axis=0))
    joined = (
        extra[:, 0]
        + extra[:, 1]
        + 0.6 * extra[:, 2]
        + 0.6 * extra[:, 3]
        + extra[:, 4]
        + extra[:, 5]
    )
    order = np.argsort(-joined, kind="stable")[:7]
    bests = np.partition(extra, -2, axis=0)[-2:]
    best_joint = np.partition(joined, -2)[-2:]
    clauses = view(q)
    pairs = []
    for rank, idx in enumerate(order):
        card = corpus.cards[idx]
        exact = card.scope in names
        inferred = card.scope in implicit
        compatible_scope = exact if names else inferred
        if not names and card.scope == "edge":
            compatible_scope = False
        allowed = compatible_scope and compatible(card, clauses) and permitted(card, q)
        c_roots, c_letters = corpus.vocab[idx]
        basic = [float(any(w.startswith(t) for w in q.split())) for t in card.terms]
        allrows = corpus.words[idx]
        cov = []
        for part in (roots, tail_roots, prefix_roots):
            row = np.asarray([similarity(part, v[0]) for v in allrows])
            if drop and drop[0] == idx:
                row[drop[1]] = 0
            cov.extend(row.max(axis=0))
        offset = np.where(extra[idx] >= bests[1], bests[0], bests[1])
        x = [
            float(exact),
            float(inferred),
            float(not names),
            float(bool(names) and not exact),
            float(allowed),
            float(all(basic)),
            float(any(basic)),
            np.mean(basic),
            len(q.split()),
            len(tail.split()),
            float(bool(prefix)),
            float(bool(SUGGEST.search(tail))),
            float(rank == 0),
            rank,
            joined[idx],
            joined[idx] - best_joint[1 if rank else 0],
            *extra[idx],
            *(extra[idx] - offset),
            *selected[:, idx],
            *direct[:, idx].ravel(),
            *cov,
            *similarity(roots, c_roots),
            *similarity(letters, c_letters),
            *similarity(tail_letters, c_letters),
            len(roots & c_roots),
            len(tail_roots & c_roots),
            len(roots - c_roots),
            len(tail_roots - c_roots),
        ]
        pairs.append((int(idx), np.array(x, np.float32), allowed))
    return pairs


class Corpus:
    def __init__(self, cards, entries, vectors):
        self.cards = cards
        self.embeddings = np.asarray(vectors, dtype=np.float32)
        if (
            self.embeddings.shape != (len(cards) * 7, WIDTH)
            or not np.isfinite(self.embeddings).all()
        ):
            raise ValueError("corrupt context vectors")
        self.words = [[terms(t) for t in group] for group in entries]
        self.vocab = [
            tuple(frozenset.union(*(r[j] for r in words)) for j in range(2))
            for words in self.words
        ]
        self.postings = []
        for col in (0, 1):
            index = defaultdict(list)
            for i, v in enumerate(self.vocab):
                for token in v[col]:
                    index[token].append(i)
            self.postings.append(
                {
                    token: (
                        np.asarray(rows),
                        float(np.log((len(cards) + 1) / (len(rows) + 1)) + 1),
                    )
                    for token, rows in index.items()
                }
            )


def examples(cards, path=STORIES):
    return [
        [*card.queries, normalize(s), normalize(q), normalize(s + " " + q)]
        for card, (s, q) in zip(cards, stories(cards, path), strict=True)
    ]


def ranking(pairs, weights):
    if not pairs:
        return []
    scores = neural(np.stack([x for _, x, _ in pairs]), weights)
    return sorted(
        (
            (float(score), idx, allowed)
            for (idx, _, allowed), score in zip(pairs, scores, strict=True)
        ),
        reverse=True,
    )


class Context:
    def __init__(
        self, model, guide, stories_path=STORIES, table=Path("data/windows_help.tsv")
    ):
        with np.load(model, allow_pickle=False) as src:
            if src["guide"].item() != checksum(table) or src[
                "stories"
            ].item() != checksum(stories_path):
                raise ValueError("changed help data")
            self.cut = float(src["cut"].item())
            self.gap = float(src["gap"].item())
            self.weights = tuple(src[f"w{i}"] for i in range(6))
            self.corpus = Corpus(
                guide.cards, examples(guide.cards, stories_path), src["vectors"]
            )
        if (
            not -10 <= self.cut <= 30
            or not 0 <= self.gap <= 25
            or any(
                x.shape != shape or x.dtype != np.float32 or not np.isfinite(x).all()
                for x, shape in zip(
                    self.weights,
                    ((58,), (58,), (16, 58), (16,), (16,), (1,)),
                    strict=True,
                )
            )
            or np.any(self.weights[1] <= 0)
        ):
            raise ValueError("corrupt context verifier")

    def choose(self, raw, encoder):
        q = question(raw)
        if not q or encoder is None:
            return None
        scores = ranking(
            features(q, matrix([q, segments(q)[1]], encoder), self.corpus), self.weights
        )
        if len(scores) < 2:
            return None
        peak, idx, allowed = scores[0]
        if not allowed or peak < self.cut or peak - scores[1][0] < self.gap:
            return None
        return self.corpus.cards[idx], peak
