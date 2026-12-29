"""Выбор подписей по заданию и пикселям. Не видит DOM, метаданные книги или пути."""

from __future__ import annotations

import base64
import copy
import hashlib
import json
import re
import struct
import sys
import unicodedata
from collections import Counter
from dataclasses import dataclass, replace
from pathlib import Path

import cv2
import numpy as np

from shira.printnet import PrintReader
from shira.read_target import Word, bits, lcs


@dataclass(frozen=True)
class Caption:
    x: int
    y: int
    label: str
    confidence: float
    variants: tuple = ()
    checked: bool = False
    bounds: tuple = ()


class CaptionCache:
    """Кэш одного набора надписей в пределах короткой задачи.

    Детектор флажков, границ подписей и состояний запускается на каждом
    кадре. Изменение любого участка требует нового пакетного чтения всех
    подписей. Состав пакета влияет на ширину отступов CTC, поэтому ключ
    учитывает все фрагменты с повторами, даже если их переместили.
    """

    def __init__(self, model):
        self.model = model
        self.reader = getattr(model, "address", None)
        if self.reader is not None and hasattr(self.reader, "scan"):
            self.reader = copy.copy(self.reader)
            self.ocr = self.reader.ocr
            self.reader.ocr = self
        else:
            self.reader = None
        self.clear()

    def clear(self):
        self.previous = None
        self.values = {}

    def labels(self, gray, boxes, cancel):
        if not 1 <= len(boxes) <= 40:
            self.clear()
            return self.ocr.labels(gray, boxes, cancel)
        keys = []
        for x, y, right, bottom in boxes:
            patch = gray[y:bottom, x:right]
            keys.append((patch.shape, hashlib.blake2s(patch.tobytes()).digest()))
        # Более десяти подписей разбиваются по ширине на части. Порядок
        # фрагментов одинаковой ширины на границе пакетов значим.
        batch = tuple(sorted(keys)) if len(keys) <= 10 else tuple(keys)
        if batch == self.previous:
            return [self.values[k] for k in keys]
        result = self.ocr.labels(gray, boxes, cancel)
        self.values = dict(zip(keys, result, strict=True))
        self.previous = (
            batch
            if all(v == self.values[k] for k, v in zip(keys, result, strict=True))
            else None
        )
        return result

    def scan(self, frame):
        if self.reader is None:
            return self.model.scan(frame)
        return captions(self.reader.scan(frame), frame.shape)


def captions(entries, shape):
    return [
        Caption(
            *entry.point,
            entry.text,
            entry.confidence,
            checked=bool(entry.checked),
            bounds=tuple(
                round(v * n)
                for v, n in zip(entry.box, shape[:2][::-1] * 2, strict=True)
            ),
        )
        for entry in entries
        if entry.checked is not None
    ]


def squares(gray):
    """Кандидаты по локальным замкнутым квадратным контурам. Выбрасываем дубликаты."""
    mask = cv2.morphologyEx(
        cv2.Canny(gray, 8, 18), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)
    )
    contours, _ = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    keep = []
    for c in contours:
        x, y, w, h = cv2.boundingRect(c)
        if not (
            10 <= w <= 57
            and 10 <= h <= 57
            and abs(w - h) <= max(2, 0.12 * h)
            and x >= 2
            and y >= 2
        ):
            continue
        solidity = cv2.contourArea(c) / (w * h)
        if solidity < 0.70:
            continue
        if y + h + 2 >= gray.shape[0] or x + w * 2 >= gray.shape[1]:
            continue
        box = gray[y : y + h, x : x + w]
        # Внутри пустого флажка нет чернил. Отмеченные поля оставляем человеку.
        a, b = max(2, h // 4), max(2, w // 4)
        if np.ptp(box[a:-a, b:-b]) > 24:
            continue
        keep.append((-w * h, x, y, w, h))
    result = []
    for _, x, y, w, h in sorted(keep)[:400]:
        if not any(
            abs(x - a) < w * 0.4 and abs(y - b) < h * 0.4 for a, b, _, _ in result
        ):
            result.append((x, y, w, h))
    return sorted(result, key=lambda b: b[1])[:90]


def caption(gray, box):
    """Прочесть горизонтальную подпись у текущего контура до разрыва или смены тона."""
    x, y, w, h = box
    l = x + w + 2
    top = max(0, y - int(0.27 * h))
    bottom = min(gray.shape[0], y + h + int(0.27 * h))
    patch = gray[top:bottom, l : l + min(560, h * 17)]
    if min(patch.shape) < h:
        return None
    bg = float(np.median(patch[: max(1, h // 8)]))
    ink = np.abs(patch.astype("f") - bg)
    marked = ink > 45
    # Линии таблиц могут касаться окна поиска подписи.
    marked[marked.mean(axis=1) > 0.68] = False
    ys, xs = np.nonzero(marked)
    xs = np.unique(xs)
    if len(xs) < 3 or xs[0] > h * 1.9:
        return None
    splits = np.flatnonzero(np.diff(xs) >= max(5, round(h * 0.48)))
    left = int(xs[0])
    right = int(xs[splits[0]] + 1) if len(splits) else int(xs[-1] + 1)
    if right - left < h * 0.80:
        return None
    local = marked[:, left:right]
    ys = np.flatnonzero(local.any(axis=1))
    if not len(ys) or (ys[-1] - ys[0]) < h * 0.33:
        return None
    if abs((ys[0] + ys[-1]) / 2 + top - (y + h / 2)) > h * 0.36:
        return None
    return (
        l + max(left - 2, 0),
        top + max(int(ys[0]) - 2, 0),
        l + right + 2,
        top + int(ys[-1]) + 3,
    )


class Reader:
    def __init__(self, root=Path("models")):
        cv2.setNumThreads(1)
        self.a = PrintReader(root / "display.onnx")
        self.b = PrintReader(root / "glyph_check.onnx")

    def scan(self, frame, *, recheck=False):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        spans = []
        points = []
        for cell in squares(gray):
            box = caption(gray, cell)
            if box:
                spans.append(box)
                x, y, w, h = cell
                points.append((x + w // 2, y + h // 2))
        # Круглые буквы в уже найденной подписи не являются вторым флажком.
        keep = [
            i
            for i, (x, y) in enumerate(points)
            if not any(l <= x < r and t <= y < b for l, t, r, b in spans)
        ]
        spans = [spans[i] for i in keep]
        points = [points[i] for i in keep]
        if not spans:
            return []
        primary = self.a.read(gray, spans)
        secondary = self.b.read(gray, spans)
        extras = [[] for _ in spans]
        if recheck and len(spans) <= 24:
            # Независимые наблюдения тех же штрихов. Точки не меняются.
            for i, (x, y, r, b) in enumerate(spans):
                source = gray[y:b, x:r]
                dark = int(np.median(source[0])) < 126
                bold = (cv2.dilate if dark else cv2.erode)(
                    source, np.ones((2, 2), np.uint8)
                )
                # Пакет из нескольких масштабов читается двумя вызовами CTC.
                samples = [
                    cv2.resize(part, None, fx=scale, fy=1)
                    for scale, part in [
                        (0.7, source),
                        (1.5, source),
                        (2.0, source),
                        (0.8, source),
                        (1.0, bold),
                        (0.8, bold),
                    ]
                ]
                combined = np.hstack(samples)
                local = []
                start = 0
                for sample in samples:
                    local.append((start, 0, start + sample.shape[1], sample.shape[0]))
                    start += sample.shape[1]
                readings = self.a.read(combined, local) + self.b.read(combined, local)
                full = [primary[i], secondary[i], *readings]
                counts = Counter(
                    Word.parse(word).look for word, score in full if score >= 0.77
                )
                for word, confidence in full:
                    agreements = counts[Word.parse(word).look]
                    if agreements >= 2 and confidence >= 0.83:
                        extras[i].append((word, confidence))
        output = []
        for (x, y), p, q, extra in zip(points, primary, secondary, extras, strict=True):
            label, score = max((p, q), key=lambda item: item[1])
            if not label or score < 0.65:
                continue
            if Word.parse(p[0]).look == Word.parse(q[0]).look:
                score = max(score, 0.95)
            output.append(
                Caption(x, y, label, float(score), tuple(dict.fromkeys(extra)))
            )
        return output


# Типы соседних слов относятся к синтаксису просьбы. Набор возможных
# названий колонок ни в словарь, ни в веса не включается.
POSITIVE = {
    "сверь",
    "сравни",
    "проверь",
    "отметь",
    "пометь",
    "возьми",
    "посчитай",
    "пересчитай",
    "сложи",
    "сосчитай",
    "добавь",
    "включи",
    "покажи",
    "выбираю",
    "хочу",
    "дай",
    "нужны",
    "нужен",
    "нужна",
    "нужно",
    "требуется",
    "требуются",
    "выбери",
    "выбирай",
    "добавляй",
    "включай",
    "брать",
    "взять",
    "возьмем",
    "учитывай",
    "учти",
    "сверить",
    "выбрать",
    "посчитать",
    "отметим",
    "выберем",
    "отобрать",
    "выделить",
    "поставить",
    "выдели",
    "берем",
    "включить",
    "бери",
    "выбираем",
}
NEGATIVE = {
    "исключи",
    "исключить",
    "пропусти",
    "пропустить",
    "убери",
    "убирай",
    "игнорируй",
    "исключаем",
    "исключая",
    "без",
    "кроме",
    "отбрось",
    "оставь",
    "вычеркни",
}
NOT = {"не", "ни"}
ACTIONS = {
    "трогай",
    "считай",
    "отмечай",
    "отмечать",
    "проверяй",
    "трогать",
    "включать",
    "выбирать",
    "надо",
    "рассматривай",
    "стоит",
    "оставляй",
    "указывай",
    "показывай",
    "добавлять",
}
IGNORE = {
    "ты",
    "давай",
    "пожалуйста",
    "мне",
    "нам",
    "сегодня",
    "только",
    "эти",
    "столбец",
    "столбцы",
    "столбцов",
    "колонки",
    "колонку",
    "столбика",
    "поля",
    "поле",
    "показатель",
    "показатели",
    "для",
    "отчета",
    "отчёт",
    "в",
    "из",
    "таблицы",
    "таблицу",
    "быстро",
    "сразу",
    "по",
    "строкам",
    "отдельно",
    "сначала",
    "тоже",
    "просто",
    "потом",
    "далее",
    "затем",
    "еще",
    "также",
    "флажки",
    "флажок",
    "галочки",
    "галочку",
    "ставь",
    "два",
    "три",
    "четыре",
    "их",
    "все",
    "все-таки",
    "теперь",
    "вместе",
    "одновременно",
    "на",
    "параметра",
    "параметров",
}
JOIN = {"и", "плюс", "или"}
BREAK = {"но", "а", "зато", ".", ";"}
KINDS = (POSITIVE, NEGATIVE, NOT, ACTIONS, IGNORE, JOIN, BREAK, {","})
SIGNS = "₽€$%"
WORD = re.compile(r"[+-]?\d+(?:[.,/:\-]\d+)*|[a-zа-я]+|[,.;₽€$%]")
INDICES = re.compile(r"[+-]?\d+(?:[.,/:\-]\d+)*")
UNIT_WORDS = (
    (r"\b(?:в\s+рублях|руб|rub)\b", "₽"),
    (r"\b(?:в\s+евро|евро|eur)\b", "€"),
    (r"\b(?:в\s+долларах|usd)\b", "$"),
    (r"\bв\s+процентах\b", "%"),
)
ENDING = [
    "ами",
    "ями",
    "ов",
    "ев",
    "ей",
    "ам",
    "ям",
    "ах",
    "ях",
    "ы",
    "и",
    "а",
    "я",
    "у",
    "е",
    "о",
    "ю",
    "ом",
    "ем",
    "ью",
    "ой",
    "ая",
    "ые",
    "ых",
    "ий",
    "ым",
    "ую",
    "ый",
    "ое",
    "ие",
    "ые",
]
ENDING = sorted(set(ENDING), key=len, reverse=True)


def kind(word):
    return next((j for j, group in enumerate(KINDS, 1) if word in group), 0)


def notation(command):
    text = command.lower().replace("ё", "е").replace("№", " номер ").replace("−", "-")
    for pattern, sign in UNIT_WORDS:
        text = re.sub(pattern, sign, text)
    return re.sub(r",\s*(?=[₽€$%])", " ", text)


def tokens(command):
    return WORD.findall(notation(command))


def signature(text):
    """Цифры разделены на числа. Нули и внутренние разделители значимы."""
    text = notation(text)
    signs = "".join(c for c in text if c == "%" or unicodedata.category(c) == "Sc")
    return tuple(INDICES.findall(text)), signs


def clauses(command):
    seq = tokens(command)
    codes = [kind(w) for w in seq]
    indices = []
    for i, (word, code) in enumerate(zip(seq, codes, strict=True)):
        if code != 0:
            continue
        if indices and indices[-1][-1] == i - 1:
            indices[-1].append(i)
        else:
            indices.append([i])
    return seq, codes, indices


def context(codes, indices):
    a, b = indices[0], indices[-1] + 1
    before = codes[:a][::-1]
    after = codes[b:]

    def strip(seq):
        kept = []
        for index, c in enumerate(seq):
            if c in (5,):
                continue
            if c == 7:  # точка, «а», «но» завершают смысловую часть
                break
            # Обучение кодирует название столбца одной ролью. В соседней
            # группе могут быть несколько слов и номер, но у них один
            # общий предикат. Не сдвигаем его за пределы окна контекста.
            if c == 0 and index and seq[index - 1] == 0:
                continue
            kept.append(c)
        return kept

    before = strip(before)
    after = strip(after)
    # Роли соседних значимых слов и разделителей. До восьми слева и шести справа.
    positions = (before + [9] * 8)[:8] + (after + [9] * 6)[:6]

    # Контекст перед ближайшим глаголом и после следующего не должен
    # определять действие в этом фрагменте просьбы.
    def local(seq, stop_at_target):
        for n, v in enumerate(seq):
            if v in (6, 8) and not stop_at_target:
                continue
            if v == 0 and not stop_at_target:
                continue
            if v in (1, 2, 3, 4):
                return [v, seq[n + 1] if n + 1 < len(seq) else 9]
            break
        return [9, 9]

    left = local(before, False)
    right = local(after, True)
    positions += left + right
    return np.eye(10, dtype=np.float32)[positions].reshape(-1)


def forms(word):
    out = {word}
    for ending in ENDING:
        if len(word) - len(ending) >= 3 and word.endswith(ending):
            out.add(word[: -len(ending)])
    return {Word.parse(w).look for w in out}


def unit(s):
    s = re.sub(r"\s[рp]$", "", s.lower().replace("ё", "е")).strip()
    # Читается как латинская p в конце слова после символа ₽.
    if re.fullmatch(r"[а-я]{4,}p", s):
        s = s[:-1]
    return " ".join(w for w in tokens(s) if w not in {",", ".", ";"} and w not in SIGNS)


def lexeme(text):
    word = Word.parse(text)
    return word, bits(word.look), [forms(part) for part in text.split()]


def pair(a, b):
    return compare(lexeme(a), lexeme(b))


def compare(a, b):
    x, left, aa = a
    y, _, bb = b
    m = max(1, len(x.look))
    n = max(1, len(y.look))
    common = lcs(left, y.look)
    prefix = 0
    for u, v in zip(x.look, y.look):
        if u != v:
            break
        prefix += 1
    same = [bool(u & v) for u, v in zip(aa, bb)]
    return [
        x.look == y.look,
        x.alt == y.alt,
        common / max(m, n),
        common / min(m, n),
        min(m, n) / max(m, n),
        prefix / max(m, n),
        prefix / min(m, n),
        len(x.pairs & y.pairs) / max(1, len(x.pairs | y.pairs)),
        len(aa) == len(bb),
        bool(same) and all(same) and len(aa) == len(bb),
        sum(same) / max(1, len(aa), len(bb)),
        len(x.tokens & y.tokens) / max(1, len(x.tokens | y.tokens)),
        m <= 3,
        n <= 3,
        m == n,
        x.digit == y.digit,
        len(x.digit) > 0,
        abs(m - n) <= 1,
    ]


def predict(w, tag, x):
    x = np.asarray(x, dtype=np.float32)
    for j in range(2):
        x = x @ w[tag + str(j) + "w"] + w[tag + str(j) + "b"]
        if not j:
            x = np.maximum(x, 0)
    return 1 / (1 + np.exp(-np.clip(x.reshape(-1), -40, 40)))


class Policy:
    def __init__(self, path):
        with np.load(path, allow_pickle=False) as d:
            self.weights = {k: d[k] for k in d.files}

    def choose(self, candidates, command, threshold=0.93):
        reject = lambda reason: {"hits": [], "reason": reason}
        if not candidates:
            return reject("empty")
        seq, codes, groups = clauses(command)
        if (
            not groups
            or len(groups) > 10
            or len(seq) > 48
            or set(seq) & {"или", "все", "оставь"}
        ):
            return reject("query")
        direct = [unit(" ".join(seq[i] for i in g)) for g in groups]
        # Название с явно заданной единицей требует именно её в подписи.
        # При отсутствии единицы все совпадения продолжают конкурировать.
        measures = [seq[g[-1]] if seq[g[-1]] in SIGNS else "" for g in groups]
        if not all(direct) or "".join(measures) != signature(command)[1]:
            return reject("query")
        if self.weights["role0w"].shape[0] == 308:
            from .scope import syntax_groups

            roles = predict(self.weights, "role", syntax_groups(seq, codes, groups))
        else:
            roles = predict(self.weights, "role", [context(codes, g) for g in groups])
        if any(threshold > role > 1 - threshold for role in roles):
            return reject("uncertain")
        # Разбор каждой строки и её вариантов делается один раз. Кэш
        # не переживает текущую просьбу и смену открытой таблицы.
        names = [(c.label, c.confidence) for c in candidates]
        names.extend(v for c in candidates for v in c.variants)
        readings = [lexeme(unit(label)) for label, _ in names]
        signatures = {s: signature(s) for s, _ in names}
        features = [compare(q, r) for q in map(lexeme, direct) for r in readings]
        scores = predict(self.weights, "pair", features).reshape(len(groups), -1)
        hits = []
        used = set()
        excluded = set()
        for role, query, measure, row in zip(
            roles, direct, measures, scores, strict=True
        ):
            choices = names[: len(candidates)]
            offset = len(candidates)
            for i, c in enumerate(candidates):
                if c.variants:
                    variants = row[offset : offset + len(c.variants)]
                    offset += len(c.variants)
                    k = int(variants.argmax())
                    if variants[k] > row[i] or (
                        variants[k] > 0.95 and choices[i][1] < 0.82
                    ):
                        row[i] = variants[k]
                        choices[i] = c.variants[k]
            row = row[: len(candidates)]
            # Две одинаковые подписи с разными номерами не конкурируют.
            digits = signature(query)[0]
            for i, (observed, _) in enumerate(choices):
                numbers, signs = signatures[observed]
                if (
                    numbers != digits
                    or len(signs) > 1
                    or signs
                    and signs not in SIGNS
                    or measure
                    and measure != signs
                ):
                    row[i] = 0
            order = np.argsort(-row)
            j = int(order[0])
            if role <= 1 - threshold:
                excluded.update(i for i, v in enumerate(row) if v >= 0.5)
                continue
            if row[j] < threshold or choices[j][1] < 0.82:
                return reject("missing")
            if len(order) > 1 and row[order[1]] >= 0.50:
                return reject("ambiguous")
            if j in used:
                continue
            used.add(j)
            c = candidates[j]
            hits.append(
                {
                    "x": c.x,
                    "y": c.y,
                    "label": choices[j][0],
                    **({"unit": measure} if measure else {}),
                    "score": round(float(min(choices[j][1], role, row[j])), 4),
                }
            )
        if not hits or excluded & used:
            return reject("query")
        return {"hits": hits, "reason": "ok"}


def shortlist(command, rows):
    """Выбрать участки для дорогого OCR. Все строки остаются в классификации."""
    if not command:
        return set(range(len(rows)))
    seq, _, groups = clauses(command)
    if len(groups) > 10 or len(seq) > 48:
        return set()
    terms = [Word.parse(unit(" ".join(seq[i] for i in group))).look for group in groups]
    keys = [(term, bits(term)) for term in terms]
    selected = set()
    for index, row in enumerate(rows):
        label = Word.parse(unit(row.label)).look
        for term, indices in keys:
            common = lcs(indices, label)
            if not common:
                continue
            # Сохраняем похожие подписи и варианты с пропусками. Даже
            # уверенно прочитанный номер рядом с ними остаётся конкурентом.
            length = max(len(term), len(label))
            if 2 * common >= length and (common != length or row.confidence < 0.90):
                selected.add(index)
                break
    return selected


class Choice:
    def __init__(self, root=Path("models")):
        self.root = Path(root)
        self.reader = None
        self.address = None
        self.initial = None
        if (self.root / "office_initial.npz").is_file():
            from .initial import Initial

            self.initial = Initial(self.root / "office_initial.npz")
        if all(
            (self.root / name).is_file()
            for name in ("window_caption.onnx", "window_box.npz")
        ):
            from shira.window_address import WindowAddress

            self.address = WindowAddress(self.root)
        self.policy = Policy(self.root / "office_choice.npz")

    def scan(self, frame):
        if self.address is None:
            raise RuntimeError(
                "Для повторного чтения состояния нужны веса распознавания флажков."
            )
        return captions(self.address.scan(frame), frame.shape)

    def reread(self, frame, options, cache=None, *, command=None):
        """Вторая попытка по штрихам текста без изменения центров и состояния.

        Сглаживание, разные размеры и ширины помогают на шрифтах с засечками
        при низком разрешении GDI. Для каждого варианта основной сети ждём
        одинакового прочтения как минимум на двух проекциях. В кэше одной
        задачи остаётся только ключ участка и короткие результаты OCR.
        """
        from shira.window_address import _reading_box
        from shira.window_box import Box

        if self.address is None or not 1 <= len(options) <= 40:
            return options
        rows = shortlist(command, options)
        if not 1 <= len(rows) <= 16:
            return options
        if cache is None:
            cache = {}
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        pending = {}
        keys = []
        patches = {}
        for i, row in enumerate(options):
            key = None
            if row.bounds and i in rows:
                mark = Box(*row.bounds, "check", row.checked, row.confidence)
                rect = _reading_box(gray, mark, frame)
                if rect:
                    x, y, r, b = rect
                    crop = gray[y:b, x:r]
                    if 4 <= r - x <= 430 and 6 <= b - y <= 64:
                        key = (crop.shape, hashlib.blake2s(crop.tobytes()).digest())
                        patches[key] = crop
                        if key not in cache:
                            tone = int(np.median(crop[0]))
                            pending[key] = cv2.copyMakeBorder(
                                crop, 3, 3, 3, 3, cv2.BORDER_CONSTANT, value=tone
                            )
            keys.append(key)
        if pending:
            readings = {k: [] for k in pending}
            # Разные масштабы по горизонтали различают даже короткие
            # примыкающие штрихи. Тот же CTC работает без словаря ответов.
            views = (
                (1.5, 27, 0.75),
                (1.7, 23, 0.5),
                (1.4, 19, 0),
                (1.8, 19, 0.6),
                (1.6, 27, 1),
                (2, 22, 1),
                (1.4, 25, 0.6),
                (1.8, 19, 0),
                (1.4, 19, 0.5),
                (1.8, 25, 1),
            )
            for width, height, blur in views:
                strips, boxes, left = [], [], 0
                for crop in pending.values():
                    sample = cv2.resize(crop, None, fx=width, fy=2)
                    if blur:
                        sample = cv2.GaussianBlur(sample, (5, 5), blur)
                    strips.append(sample)
                    h, w = sample.shape
                    boxes.append((left, 0, left + w, h))
                    left += w
                canvas = np.zeros((max(im.shape[0] for im in strips), left), np.uint8)
                for (x, _, r, b), patch in zip(boxes, strips, strict=True):
                    canvas[:b, x:r] = patch
                result = self.address.ocr._read(
                    canvas, boxes, lambda: False, height=height
                )
                for k, (label, score) in zip(pending, result, strict=True):
                    if label and score >= 0.82:
                        readings[k].append((label, score))
            if len(cache) + len(readings) > 40:
                cache.clear()
            for k, tally in readings.items():
                votes = Counter(Word.parse(label).look for label, _ in tally)
                cache[k] = tuple(
                    (label, score)
                    for label, score in tally
                    if votes[Word.parse(label).look] >= 2
                )
        enriched = []
        for row, key in zip(options, keys, strict=True):
            variants = tuple(
                dict.fromkeys(
                    (word, prob)
                    for word, prob in cache.get(key, ())
                    if signature(word) == signature(row.label)
                )
            )
            if self.initial is not None and key in patches:
                variants += self.initial.variants(
                    patches[key], row.label, cache.get(key, ())
                )
            enriched.append(replace(row, variants=variants))
        return enriched

    def choose(self, frame, command):
        if command.strip().casefold().startswith("итоги "):
            from .amounts import choose

            return choose(self, frame, command)
        if self.address is not None:
            candidates = self.scan(frame)
            result = self.policy.choose(candidates, command)
            if any(c.checked for c in candidates):
                return {"reason": "query", "hits": []}
            if result["reason"] == "missing":
                result = self.policy.choose(
                    self.reread(frame, candidates, command=command), command
                )
            if result["reason"] not in ("missing", "empty") or signature(command)[1]:
                return result
        # Обратная совместимость со сборками без распознавания состояний
        # и резервное чтение области без отметок в окне сверки.
        if self.reader is None:
            self.reader = Reader(self.root)
        result = self.policy.choose(self.reader.scan(frame), command)
        if result["reason"] == "missing":
            result = self.policy.choose(self.reader.scan(frame, recheck=True), command)
        return result

    def __call__(self, png, command):
        if not (
            isinstance(png, bytes)
            and 24 <= len(png) <= 8 * 1024**2
            and png[:8] == b"\x89PNG\r\n\x1a\n"
            and png[12:16] == b"IHDR"
            and all(8 <= v <= 4096 for v in struct.unpack(">II", png[16:24]))
            and isinstance(command, str)
            and 1 <= len(command) <= 220
        ):
            raise ValueError("input")
        im = cv2.imdecode(
            np.frombuffer(png, np.uint8),
            cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION,
        )
        if im is None:
            raise ValueError("image")
        return self.choose(im, command)


def evaluate(model, line):
    try:
        packet = json.loads(line)
        if not isinstance(packet, dict) or set(packet) != {"png", "query"}:
            raise ValueError("packet")
        return (model or Choice())(
            base64.b64decode(packet["png"], validate=True), packet["query"]
        )
    except (
        ValueError,
        KeyError,
        IndexError,
        TypeError,
        RuntimeError,
        OSError,
        cv2.error,
    ):
        return {"hits": [], "reason": "invalid"}


def session(source, sink):
    """Одна таблица. Между чтениями остаются только модели.

    Клиент закрывает процесс при смене документа, отмене или простое.
    Префикс ответа связывает его с точными байтами запроса до перевода строки.
    """
    cv2.setNumThreads(1)
    weights = Choice()
    for _ in range(32):
        line = source.readline(12 * 1024**2)
        if not line.endswith(b"\n"):
            return
        seq = hashlib.sha256(line[:-1]).hexdigest().encode("ascii")
        result = evaluate(weights, line)
        answer = json.dumps(result, ensure_ascii=False, separators=(",", ":")).encode(
            "utf8"
        )
        sink.write(seq + b" " + answer + b"\n")
        sink.flush()
        if result["reason"] == "invalid":
            return
        if weights.address is not None:
            weights.address.clear()
        del line, result, answer, seq


def main():
    if sys.argv[1:] == ["--session"]:
        return session(sys.stdin.buffer, sys.stdout.buffer)
    line = sys.stdin.buffer.readline(12 * 1024**2)
    result = evaluate(None, line)
    sys.stdout.buffer.write(
        json.dumps(result, ensure_ascii=False).encode("utf8") + b"\n"
    )


if __name__ == "__main__":
    main()
