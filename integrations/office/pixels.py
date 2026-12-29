"""Повторное чтение дат, отрисованных с тонкими вертикальными штрихами."""

from __future__ import annotations

from dataclasses import replace
from itertools import pairwise
from pathlib import Path

import numpy as np

from shira.office_recovery import BADGES, BUTTONS, TRANSITIONS, AdaptiveShift
from shira.office_scan import OfficeSight
from shira.shift import adjacent, center, confirms, key_cells, release, same_line
from shira.sight import plain


def calendar_pieces(patch, reader):
    """Разделить дату по видимым пробелам, затем прочесть три поля независимо.

    В длинных строках CTC может перепутать цифру около пробела или двоеточия.
    Режем по двум широким промежуткам в проекции чернил и утолщаем тонкие
    штрихи на один пиксель. Ожидаемые день, месяц и время сюда не поступают.
    """
    import cv2

    h, w = patch.shape
    if h < 7 or w < 36:
        return None
    ink = np.flatnonzero(patch.min(axis=0) < 185)
    gaps = [(int(j - i), int((j + i) // 2)) for i, j in pairwise(ink) if j - i >= 5]
    if len(gaps) < 2:
        return None
    x, y = sorted(pos for _, pos in sorted(gaps, reverse=True)[:2])
    if not (4 <= x <= w * 0.32 and 0.42 * w <= y <= w * 0.82):
        return None
    boxes = [(0, 0, x, h), (x, 0, y, h), (y, 0, w, h)]
    bold = cv2.erode(patch, np.ones((1, 2), np.uint8))
    parts = reader.read(bold, boxes)
    if len(parts) != 3 or min(score for _, score in parts) < 0.9:
        return None
    day, month, clock = (word for word, _ in parts)
    if not day.isdecimal() or not month.isalpha():
        return None
    value = f"{day} {month} {clock}"
    if not release(value):
        return None
    return value, min(score for _, score in parts)


def thick_date(patch, reader, expected):
    """Перепроверить нечитаемую дату на трёх масштабах после утолщения.

    Масштабирование в одиночку может сохранить искажение тонкой единицы.
    Нужны два уверенных чтения без конфликта, включая день и минуты.
    """
    import cv2

    h, w = patch.shape
    if h < 7 or w < 36 or np.ptp(patch) < 48:
        return None
    bold = cv2.erode(patch, np.ones((1, 2), np.uint8))
    scores = []
    for scale in (1.25, 1.5, 1.75):
        line = cv2.resize(bold, None, fx=scale, fy=1, interpolation=cv2.INTER_CUBIC)
        ((word, score),) = reader.read(line, [(0, 0, line.shape[1], h)])
        actual = release(word)
        if actual and actual != expected:
            return None
        if actual and score >= 0.9:
            scores.append(score)
    return min(scores) if len(scores) >= 2 else None


def dates(gray, nodes, stage, primary, secondary, caption=None):
    """Используются только пиксели, без исходного поручения и ожидаемой даты.

    В Windows на малом кегле вертикальные штрихи «1» тоньше, чем в обучении.
    Оставляем дату второго OCR, если первичный согласился с ним при растяжении
    по горизонтали. Удвоение ширины упрощает повторное выделение штрихов.
    """
    import cv2

    cells = [
        m for m in key_cells(nodes, stage)[:40] if sum(c.isdigit() for c in m.text) >= 4
    ]
    if not cells:
        return nodes
    readings = secondary.read(gray, [(m.x, m.y, m.r, m.b) for m in cells])
    uncertain = [
        (m, word, conf)
        for m, (word, conf) in zip(cells, readings, strict=True)
        if conf >= 0.90 and release(word) and not confirms(m.text, release(word))
    ]
    if not uncertain:
        return nodes
    # Увеличиваем только полосу вокруг спорных строк.
    x = min(m.x for m, _, _ in uncertain)
    r = max(m.r for m, _, _ in uncertain)
    y = min(m.y for m, _, _ in uncertain)
    b = max(m.b for m, _, _ in uncertain)
    patch = gray[y:b, max(0, x - 2) : r + 2]
    scaled = cv2.resize(patch, None, fx=2, fy=1, interpolation=cv2.INTER_CUBIC)
    left = max(0, x - 2)
    boxes = [
        ((m.x - left) * 2, m.y - y, (m.r - left) * 2, m.b - y) for m, _, _ in uncertain
    ]
    reread = primary.read(scaled, boxes)
    fixed = {}
    unresolved = []
    for (m, word, conf), (visual, score) in zip(uncertain, reread, strict=True):
        if score >= 0.9 and confirms(visual, release(word)):
            fixed[m] = replace(m, text=word, conf=min(score, conf))
            continue
        field = gray[m.y : m.b, m.x : m.r]
        pieces = calendar_pieces(field, primary)
        if pieces is not None and release(pieces[0]) == release(word):
            fixed[m] = replace(m, text=word, conf=min(conf, pieces[1]))
        elif pieces is None and not release(m.text) and not release(visual):
            # Не заменяем одну возможную дату другой. Нужна полная
            # календарная дата из второго чтения на исходном снимке.
            agreed = thick_date(field, primary, release(word))
            if agreed is not None:
                fixed[m] = replace(m, text=word, conf=min(conf, agreed))
            elif caption is not None and conf >= 0.95:
                unresolved.append((m, word, conf))
    if unresolved:
        # Нечитаемая дата опаснее пустого результата. Пропуск нового
        # письма незаметно подменяет его похожим старым. Дополнительный
        # OCR с собственной моделью пунктуации читает исходные пиксели.
        readings = caption.read_all(
            gray, [(m.x, m.y, m.r, m.b) for m, _, _ in unresolved], lambda: False
        )
        for (m, word, conf), (raw, score) in zip(unresolved, readings, strict=True):
            if score >= 0.95 and release(raw) == release(word):
                fixed[m] = replace(m, text=word, conf=min(conf, score))
    return [fixed.get(m, m) for m in nodes]


def close_caption(first, second):
    """Разрешена только одна подмена символа, вставка либо удаление."""
    if min(len(first), len(second)) < 4:
        return False
    if len(first) == len(second):
        return sum(a != b for a, b in zip(first, second, strict=True)) == 1
    if abs(len(first) - len(second)) != 1:
        return False
    a, b = sorted((first, second), key=len)
    i = next((i for i, (l, r) in enumerate(zip(a, b)) if l != r), len(a))
    return a[i:] == b[i + 1 :]


def captions(gray, nodes, vocabulary, reader):
    """Выбирать только целую строку, буквально прочитанную одной из сетей."""
    vocabulary = {plain(x) for x in vocabulary}
    cells = []
    for node in nodes:
        if node.below or node.conf < 0.90:
            continue
        text = plain(node.text)
        if text not in vocabulary and any(
            close_caption(text, word) for word in vocabulary
        ):
            cells.append(node)
    if not 1 <= len(cells) <= 32:
        return nodes
    readings = reader.read(gray, [(n.x, n.y, n.r, n.b) for n in cells])
    fixed = {
        n: replace(n, text=word, conf=score)
        for n, (word, score) in zip(cells, readings, strict=True)
        if score >= 0.90
        and plain(word) in vocabulary
        and close_caption(plain(n.text), plain(word))
    }
    return [fixed.get(n, n) for n in nodes]


class PortableShift(AdaptiveShift):
    """Изолированное расширение для платформенных шрифтов браузера."""

    def __init__(self, root=Path("models")):
        from shira.window_units import CaptionReader

        super().__init__(root, sight=PortableSight(root))
        self.sight.secondary = self.reader
        self.sight.caption = CaptionReader(Path(root) / "window_caption.onnx")

    def find_letter(self, goal):
        # Список отсортирован от новых к старым. Если первая подходящая
        # строка видна, но дата не подтверждена, отказ безопаснее перехода
        # к старой редакции. Здесь нет доступа к генератору задания.
        people = self.labels(self.vars["sender"], 0.86)
        topics = self.labels(self.vars["project"], 0.91)
        for status in sorted(self.labels("Согласовано", 0.91), key=center):
            if any(
                same_line(person, status)
                and same_line(topic, status)
                and topic.r < status.x
                and adjacent(person, topic, self.nodes)
                for person in people
                for topic in topics
            ):
                stamps = {
                    release(m.text)
                    for m in self.nodes
                    if same_line(m, status) and status.r < m.x and release(m.text)
                }
                if len(stamps) != 1:
                    return self.stop("uncertain latest release")
                break
        return super().find_letter(goal)

    def one(self, image):
        import cv2

        if self.stage in TRANSITIONS:
            vocabulary = [
                *BUTTONS.values(),
                *(s for pair in BADGES.values() for s in pair),
            ]
            reader = self.reader
        elif self.stage in (6, 13):
            # Основная проверка этапа уже повторно прочитала заголовки вторым
            # OCR. Сверяем с первым, когда во втором пропала точная подпись.
            project = self.vars["project"]
            vocabulary = [
                project,
                project + " Сменный реестр",
                self.vars["sender"],
                "Согласовано",
            ]
            reader = self.sight.index.reader
        elif self.stage == 27:
            vocabulary = ["Сводная таблица", "Сумма", "Итого"]
            reader = self.reader
        else:
            vocabulary = []
        if vocabulary:
            self.sight.nodes = captions(
                cv2.cvtColor(image, cv2.COLOR_BGR2GRAY),
                self.sight.nodes,
                vocabulary,
                reader,
            )
            self.nodes = [m for m in self.sight.nodes if not m.below]
        return super().one(image)

    def __call__(self, png, request=None, *, clarification=""):
        self.sight.stage = self.stage if request is None else 0
        return super().__call__(png, request, clarification=clarification)


class PortableSight(OfficeSight):
    stage = 0

    def scan(self, png):
        import cv2

        image = super().scan(png)
        if self.stage in (6, 13):
            self.nodes = dates(
                cv2.cvtColor(image, cv2.COLOR_BGR2GRAY),
                self.nodes,
                self.stage,
                self.index.reader,
                self.secondary,
                self.caption,
            )
        return image
