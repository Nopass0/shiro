"""Сравнение путей CTC в конечном автомате адресов. Никаких файлов, окон и действий."""

from __future__ import annotations

from functools import lru_cache

import numpy as np

from shira.race_ear import ALPHABET, BLANK, edits, trim_outer_spaces

DIGITS = (
    "ноль",
    "один",
    "два",
    "три",
    "четыре",
    "пять",
    "шесть",
    "семь",
    "восемь",
    "девять",
)
KEYS = ("номер", "заявка", "строка")
LABELS = ("столбец", "колонка")
COLUMNS = (
    "итого",
    "итог",
    "сумма",
    "цена",
    "долг",
    "остаток",
    "оплата",
    "к оплате",
    "доход",
    "расход",
    "продажи",
    "выручка",
    "возврат",
    "скидка",
    "налог",
)
# Отдельный контроль созвучных слов этого заголовка только блокирует
# попытку. Клиент не допускает их в поле.
DISTRACTORS = (
    "сцена",
    "стена",
    "сена",
    "цены",
    "цену",
    "сцены",
    "уценка",
    "оплаты",
    "оплате",
    "оплату",
    "оплатить",
)
SLOTS = 11
NEVER = -1e20


def compressed(arcs):
    # Дуги всегда содержат петлю. Ещё одна или две дуги приходят
    # из соседних букв CTC. Отдельная свёртка нужна только на границе слов.
    pair = np.zeros((2, len(arcs)), dtype=np.intp)
    extra = []
    indices = []
    for i, part in enumerate(arcs):
        rest = [p for p in part if p != i]
        pair[:, i] = (rest + [i, i])[:2]
        if len(rest) > 2:
            indices.append(i)
            extra.append(rest[2:])
    left, right = pair
    indices = np.asarray(indices, dtype=np.intp)
    cols = np.asarray([v for tail in extra for v in tail], dtype=np.intp)
    starts = np.r_[0, np.cumsum([len(row) for row in extra[:-1]], dtype=np.intp)]

    def step(scores):
        best = np.maximum(scores[left], scores[right])
        np.maximum(scores, best, out=best)
        if len(indices):
            best[indices] = np.maximum(
                best[indices], np.maximum.reduceat(scores[cols], starts)
            )
        return best

    return step


class Graph:
    """Один путь охватывает обе части запроса. Пути другой длины тоже участвуют."""

    def __init__(self, contrast=False):
        self.columns = COLUMNS + DISTRACTORS if contrast else COLUMNS
        self.tags = {}
        self.tokens = [BLANK]
        self.previous = [[0]]

        def word(prev, spelling, where=None, idx=None):
            for ch in spelling:
                val = ALPHABET.index(ch)
                n = len(self.tokens)
                self.previous.extend(
                    [[n] + [k for k in prev if self.tokens[k] != val], [n, n + 1]]
                )
                self.tokens.extend([val, BLANK])
                prev = [n, n + 1]
            if where is not None:
                self.tags[n] = (where, idx)
            return prev

        def choose(prev, names, slot, space=True):
            if space:
                prev = word(prev, " ")
            return [k for i, s in enumerate(names) for k in word(prev, s, slot, i)]

        def column(prev, space=True):
            return choose(choose(prev, LABELS, -1, space), self.columns, 0)

        def digits(prev, space=True):
            before = choose(prev, KEYS, -2, space)
            ends = []
            for slot in range(1, SLOTS + 1):
                before = choose(before, DIGITS, slot)
                ends.extend(before)
            return ends

        head = digits([0], False)
        self.divider = len(self.tokens)
        end = column(head)
        tail = digits(column([0], False))
        self.ends = np.asarray(end + tail, dtype=np.intp)
        self.shorter = {}
        for length in range(2, SLOTS + 1):
            n = (length - 1) * len(DIGITS) * 2
            self.shorter[length] = (head[:n], tail[:n])
        outgoing = [[] for _ in self.tokens]
        for n, sources in enumerate(self.previous):
            for k in sources:
                outgoing[k].append(n)
        self.into = compressed(self.previous)
        self.after = compressed(outgoing)
        self.tokens = np.asarray(self.tokens, dtype=np.intp)
        self.terminal = np.asarray(list(self.tags), dtype=np.intp)

    def read(self, raw):
        if (
            not isinstance(raw, np.ndarray)
            or raw.ndim != 2
            or not 20 <= len(raw) <= 270
            or raw.shape[1] != BLANK + 1
            or raw.dtype.kind != "f"
            or not np.isfinite(raw).all()
            or float(raw.max()) > 0.01
            or float(raw.min()) < -1e6
        ):
            return None
        n, m = len(raw), len(self.tokens)
        y = trim_outer_spaces(raw.astype("f"))
        if y is None:
            return None
        cost = np.full((n + 1, m), NEVER, np.float32)
        cost[0, 0] = 0.0
        for t, row in enumerate(y):
            cost[t + 1] = self.into(cost[t]) + row[self.tokens]
        s = int(self.ends[cost[-1, self.ends].argmax()])
        best = float(cost[-1, s])
        if best < NEVER / 2:
            return None
        tags = []
        last = -1
        for t in range(n - 1, -1, -1):
            if s in self.tags and s != last:
                tags.append(self.tags[s])
            last = s
            slots = self.previous[s]
            s = slots[int(cost[t, slots].argmax())]
        tags.reverse()
        raw_code = "".join(str(i) for k, i in tags if k > 0)
        target = dict(tags)
        words = [
            (DIGITS if k > 0 else {0: self.columns, -1: LABELS, -2: KEYS}[k])[idx]
            for k, idx in tags
        ]
        y_next = np.full(m, NEVER, dtype=np.float32)
        y_next[self.ends] = 0
        # Лучшие пути, содержащие конкретный символ. Полный подсчёт
        # на том же графе с обратным временем, без перебора всех номеров.
        boundary = np.empty(n, np.float32)
        peak = np.full(len(self.terminal), NEVER, np.float32)
        for t in range(n, 0, -1):
            peak = np.maximum(peak, cost[t, self.terminal] + y_next[self.terminal])
            future = y_next + y[t - 1, self.tokens]
            boundary[t - 1] = future[self.divider]
            y_next = self.after(future)
        margin = field_gap = 1e8
        for (k, idx), v in zip(self.tags.values(), peak, strict=True):
            if k == 0 and idx != target[k]:
                field_gap = min(field_gap, best - float(v))
            elif k > 0 and target.get(k) != idx:
                margin = min(margin, best - float(v))
        # Другой вариант — совпадающее начало с меньшим числом цифр.
        # У первого порядка слов такой путь обязан пройти через границу
        # перед заголовком, у второго заканчивается на последней цифре.
        if len(raw_code) > 1:
            head, tail = self.shorter[len(raw_code)]
            short = max(
                (cost[:-1, head].max(axis=1) + boundary).max(), cost[-1, tail].max()
            )
            margin = min(margin, best - float(short))
        return {
            "code": raw_code,
            "label": self.columns[target[0]],
            "words": " ".join(words),
            "gap": round(margin, 3),
            "title_gap": round(field_gap, 3),
            "loss": round(float(y.max(axis=1).sum()) - best, 3),
        }


@lru_cache(maxsize=2)
def graph(contrast=False):
    return Graph(contrast)


def eligible(heard):
    """Предварительный текстовый фильтр. Заголовки и все цифры, кроме
    возможной опечатки в одной, должны читаться буквально."""
    if not isinstance(heard, str) or len(heard) > 150:
        return None
    raw = heard.lower().strip()
    words = raw.split()
    if not (7 <= len(words) <= 13) or any(not w.isalpha() or len(w) > 8 for w in words):
        return None
    if any(
        w
        in {
            "не",
            "ни",
            "нет",
            "стоп",
            "отмена",
            "или",
            "на",
            "но",
            "до",
            "сто",
            "нуль",
            "пауза",
        }
        for w in words
    ):
        return None
    # Разрешена только одна буква в маркере или числительном, без
    # разбиения и склейки слов. Уже допустимое слово не меняется.
    nouns = {s for name in COLUMNS for s in name.split()}
    if not any(x in nouns for x in words):
        return None
    bad = [
        i
        for i, x in enumerate(words)
        if x not in (*LABELS, *KEYS, *DIGITS) and x not in nouns
    ]
    if len(bad) != 1:
        return None
    i = bad[0]
    if not 3 <= len(words[i]) <= 7:
        return None
    matches = [a for a in (*LABELS, *KEYS, *DIGITS) if edits(a, words[i]) == 1]
    if len(matches) != 1:
        return None
    words[i] = matches[0]
    return " ".join(words)


def agreement(heard, path):
    """При несовпадении предложений и неверном формате нет подсказки.
    Строгий основной разбор исходных слов остаётся в Rust."""
    if (
        not path
        or path["words"] != eligible(heard)
        or not 4 <= len(path["code"]) <= 9
        or path["loss"] > 5.5
        or path["gap"] < 7
        or path["title_gap"] < 7
    ):
        return None
    return path["words"]


def suggest(heard, scores):
    if not eligible(heard):
        return None
    path = graph().read(scores)
    if path is None:
        return None
    # Сопоставляем подпись ровно с той же CTC-трассой, не со словом
    # из предыдущей реплики, другого канала или другого участка речи.
    return agreement(heard, path) if greedy(scores) == heard else None


def greedy(scores):
    indices = scores.argmax(axis=1)
    return "".join(
        ALPHABET[k]
        for t, k in enumerate(indices)
        if k != BLANK and (not t or indices[t - 1] != k)
    ).strip()


def private_vote(heard, scores):
    """Только одна активная диктовка. Возврат False означает переспрос,
    None — исходный разбор, строка — отдельное предложение, не команда."""
    if not isinstance(heard, str) or not 8 <= len(heard) <= 150:
        return False
    if not any(t in heard.split() for t in (*KEYS, *LABELS)):
        return False
    review = eligible(heard)
    # Исходную фразу тоже проверяем. Декодер может съесть один из
    # повторных нулей или передать «сцена» как «цена».
    need_contrast = bool({"цена", "оплата"}.intersection(heard.split()))
    path = graph(need_contrast).read(scores)
    if (
        not path
        or path["label"] not in COLUMNS
        or not 4 <= len(path["code"]) <= 9
        or path["gap"] < 7
        or path["title_gap"] < 4
        or path["loss"] > 5.5
        or greedy(scores) != heard
    ):
        return False
    if review:
        if path["words"] != review:
            return False
        if not need_contrast:
            return agreement(heard, path) or False
        return suggest(heard, scores) or False
    if path["words"] != heard.replace("и того", "итого").replace("нуль", "ноль"):
        return False
    return None
