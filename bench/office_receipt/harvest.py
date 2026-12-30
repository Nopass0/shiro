"""Временное извлечение обезличенных фрагментов только из открытого train.

В файле обучения только нормированные карты чернил строк «ИТОГ»,
«ИТОГО» и подтверждённой суммы. Нет самого чека, его идентификатора
или места в выборке. Выход исключён из версионного контроля.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from integrations.office.receipt import decode
from integrations.office.receipt_paper import NORMAL, TOTAL, money
from integrations.office.receipt_scan import Reader, lexical, within
from integrations.office.thermal import Thermal, patch

from .public import MODEL, REVISION, SPLITS, documents


def amount_variant(text, expected):
    """Ни знаков минус, ни соседнего слова, ни номера кассира."""
    if not re.fullmatch(r"(?:= ?)?[0-9]{1,7}[.,][0-9]{2}", text):
        return None
    return text.replace(" ", "") if money(text) == expected else None


def bigger(box, size):
    x, t, r, b = box
    pad = max(1, round((b - t) * 0.05))
    h, w = size
    return max(0, x - pad), max(0, t - pad), min(w, r + pad), min(h, b + pad)


def isolated(gray, box):
    """Та же механика выделения краски, что в режиме предсказания."""
    ink = patch(gray, box, 30, 1.0)
    if ink is None:
        return None
    h, w = ink.shape
    if not (15 <= h <= 30 and 18 <= w < 164):
        return None
    if not 0.05 < float(ink.mean()) < 0.70:
        return None
    return np.uint8((ink * 255).round())


def samples(reader, raw, truth):
    screen = within(decode(raw))
    gray = cv2.cvtColor(screen, cv2.COLOR_BGR2GRAY)
    _h, w = gray.shape
    boxes = reader.paddle().detect(screen, side=1024)
    if not 2 <= len(boxes) <= 180:
        return
    # Единицы никогда не распознаются в метаданных. Отбираются короткие
    # слова слева, проходящие раздельное чтение двух OCR.
    headings = [
        (x, t, r, b)
        for x, t, r, b in boxes
        if b - t >= 13 and x < w * 0.66 and 1.10 <= (r - x) / (b - t) <= 5.2
    ]
    if headings:
        words = reader.labels.read(gray, headings)
        thermal = reader.thermal.read(gray, headings)
        probes = [
            i
            for i, (p, calls) in enumerate(zip(words, thermal, strict=True))
            if max(p[1:3]) >= 0.04 or any(s in TOTAL for s, c in calls if c >= 0.26)
        ]
        picked = sorted(probes, key=lambda i: headings[i][1] - headings[i][3])[:10]
        texts = reader.paddle().read(screen, [headings[i] for i in picked])
        for i, (text, conf) in zip(picked, texts, strict=True):
            if lexical(text) not in NORMAL or conf < 0.55:
                continue
            if not re.fullmatch(r"[А-Яа-яA-Za-z]{4,5}:?", text):
                continue
            index = NORMAL.index(lexical(text))
            if not (
                words[i, 2 - index] >= 0.30
                or any(s == TOTAL[index] and c >= 0.42 for s, c in thermal[i])
            ):
                continue
            crop = isolated(gray, headings[i])
            if crop is not None:
                yield TOTAL[index], crop
    # Обучение только на сумме, уже совпавшей с разметкой по копейкам.
    # Вторая вырезка проверяет знак, десятичное место и само число.
    numbers = [
        (x, t, r, b)
        for x, t, r, b in boxes
        if b - t >= 13 and x >= 0.34 * w and 1.45 <= (r - x) / (b - t) <= 8.8
    ]
    numbers = sorted(numbers, key=lambda s: s[1] - s[3])[:14]
    readings = reader.paddle().read(screen, numbers)
    paired = [
        (box, amount_variant(text, truth))
        for box, (text, conf) in zip(numbers, readings, strict=True)
        if conf >= 0.84 and amount_variant(text, truth) is not None
    ]
    checks = reader.paddle().read(
        screen, [bigger(box, gray.shape) for box, _ in paired]
    )
    for (box, target), (text, score) in zip(paired, checks, strict=True):
        if score < 0.80 or amount_variant(text, truth) != target:
            continue
        crop = isolated(gray, box)
        if crop is not None:
            yield target, crop


def harvest(path, teacher, limit):
    if path.exists() or not path.is_absolute() or path.suffix != ".npz":
        raise ValueError("Нужен новый закрытый кэш")
    if os.name != "posix" or Path("/dev/shm") not in path.resolve().parents:
        raise ValueError("Кэш обучения разрешён только в /dev/shm")
    net = Reader()
    net.thermal = Thermal(teacher)
    known = set()
    records = []
    counts = Counter()
    for i, (raw, expected) in enumerate(documents("train", count=limit)):
        counts["documents"] += 1
        if raw is None:
            counts["missing"] += 1
            continue
        try:
            for text, ink in samples(net, raw, expected):
                fingerprint = hashlib.sha256(ink.tobytes()).digest()
                if fingerprint in known:
                    counts["duplicate"] += 1
                    continue
                known.add(fingerprint)
                records.append((text, ink))
                counts["title" if text in TOTAL else "amount"] += 1
        except ValueError:
            counts["unsupported"] += 1
        if i % 20 == 19:
            print(dict(counts), flush=True)
    if not records:
        raise ValueError("Нет подходящих образцов")
    rng = np.random.default_rng(9341759)
    rng.shuffle(records)
    maps = np.zeros((len(records), 30, 164), np.uint8)
    shapes = []
    labels = []
    for idx, (word, item) in enumerate(records):
        h, w = item.shape
        maps[idx, :h, :w] = item
        shapes.append((h, w))
        labels.append(word)
    info = {
        "source": MODEL,
        "revision": REVISION,
        "license": "MIT",
        "split": "train",
        "annotations_sha256": SPLITS["train"],
        "teacher_sha256": hashlib.sha256(teacher.read_bytes()).hexdigest(),
        "counts": dict(counts),
        "limit": limit,
        "originals_kept": False,
    }
    oid = os.open(path, os.O_EXCL | os.O_CREAT | os.O_WRONLY, 0o600)
    with os.fdopen(oid, "wb") as f:
        np.savez_compressed(
            f,
            ink=maps,
            labels=labels,
            shapes=np.array(shapes, np.uint8),
            info=json.dumps(info),
        )
    print(info)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--teacher", type=Path, required=True)
    p.add_argument("--limit", type=int, default=0)
    a = p.parse_args()
    harvest(a.output, a.teacher, a.limit)
