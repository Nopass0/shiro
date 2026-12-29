"""Procedural controls on bilingual screens, independent of WinDeskGround.

No screenshots leave this process. Training and evaluation names are disjoint.
Only procedural examples use PIL. Inference has no font dependency.
"""

from __future__ import annotations

import random
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

TRAIN_NAMES = (
    "Маршрут",
    "События",
    "Каталог",
    "Список задач",
    "Ведомость",
    "Финансы",
    "Встреча",
    "Доставка",
    "Билеты",
    "Расписание",
    "Черновик",
    "Запись",
    "Заметка",
    "Диаграмма",
    "Фото",
    "Слайды",
    "Письма",
    "Участники",
    "Расходы",
    "Показатели",
)
TRAIN_WORDS = (
    ("Save", "Сохранить"),
    ("Cancel", "Отмена"),
    ("Back", "Назад"),
    ("Print", "Печать"),
    ("Next", "Далее"),
    ("Settings", "Настройки"),
    ("Compose", "Написать"),
    ("Delete", "Удалить"),
    ("Downloads", "Загрузки"),
    ("Close", "Закрыть"),
    ("New", "Создать"),
    ("Sort", "Сортировка"),
    ("Archive", "Архив"),
    ("Reply", "Ответить"),
    ("Copy", "Копировать"),
    ("Paste", "Вставить"),
    ("File", "Файл"),
    ("Tools", "Инструменты"),
)
TEST_NAMES = (
    "Бюджет",
    "Итоги",
    "Получатели",
    "Назначения",
    "Курс",
    "Оценки",
    "Заявка на ремонт",
    "Закупка",
    "Выплаты",
    "Сотрудники",
    "Север",
    "Юг",
    "Температура",
    "Справочник",
    "Список гостей",
    "Склад",
)
TEST_WORDS = (
    ("History", "История"),
    ("Favorites", "Избранное"),
    ("Profile", "Профиль"),
    ("Home", "Главная"),
    ("Properties", "Свойства"),
    ("Details", "Подробности"),
    ("Help", "Помощь"),
    ("Import", "Импорт"),
    ("Export", "Экспорт"),
    ("Update", "Обновить"),
    ("Edit", "Правка"),
    ("Search", "Поиск"),
    ("Open", "Открыть"),
    ("View", "Вид"),
    ("Apply", "Применить"),
    ("Account", "Аккаунт"),
    ("Documents", "Документы"),
    ("Network", "Сеть"),
)
FONT = Path("assets/fonts")


def render(seed, part):
    if part not in ("train", "probe"):
        raise ValueError("unknown synthetic split")
    probe = part == "probe"
    rng = random.Random(seed + (98900 if probe else 7100))
    names = TEST_NAMES if probe else TRAIN_NAMES
    words = TEST_WORDS if probe else TRAIN_WORDS
    size = rng.choice((13, 15, 17, 19))
    w, h = 880 + 4 * size, 520 + size * 5
    style = "Bold" if probe and seed % 3 == 1 else "Regular"
    font = ImageFont.truetype(str(FONT / f"NotoSans-{style}.ttf"), size)
    dark = bool(seed % 2)
    palette = (
        ("#1d2534", "#27334a", "#394960", "#e4efff", "#7995bc", "#5da8cd")
        if dark
        else ("#eef3f9", "#ffffff", "#f7f8fb", "#19283a", "#8291a6", "#2079b5")
    )
    bg, panel, fill, fg, line, accent = palette
    canvas = Image.new("RGB", (w, h), bg)
    paint = ImageDraw.Draw(canvas)
    paint.rectangle((13, 12, w - 14, h - 12), fill=panel, outline=line)
    x0 = rng.randint(26, 70)
    y0 = rng.randint(31, 51)
    queries = []

    def record(tag, query, box):
        queries.append((tag, query, tuple(np.asarray(box) / (w, h, w, h))))

    def write(x, y, text, where="lm"):
        paint.text((x, y), text, font=font, fill=fg, anchor=where)

    verbs = ("Нажми на", "Покажи", "Подсвети", "Найди", "Кликни на")
    if probe:
        verbs = ("Где здесь", "Выбери", "Покажи мне", "Укажи", "Открой")
    # New file labels with a same-stem, different-number distractor.
    stem, second, third, other, missing = rng.sample(names, 5)
    extension = rng.choice(("txt", "doc", "csv", "pdf"))
    a, b, c = rng.sample(range(10, 70), 3)
    files = [
        f"{stem} {a}.{extension}",
        f"{stem} {b}.{extension}",
        f"{stem}.{extension}",
        f"{second} {a}.{extension}",
        f"{third} {a}.{extension}",
        f"{other}.{extension}",
    ]
    rng.shuffle(files)
    spacing = size + 15
    for i, text in enumerate(files):
        y = y0 + spacing * (i + 1)
        paint.rectangle((x0, y - 6, x0 + 10, y + 7), outline=accent, fill=fill)
        write(x0 + 19, y, text)
        right = round(x0 + 19 + paint.textlength(text, font=font))
        box = (x0 - 1, y - spacing // 2 + 2, right + 2, y + spacing // 2 - 1)
        request = f"{rng.choice(verbs)} файл " + (
            f"«{text}»" if (i + seed) % 2 else text
        )
        record("file", request, box)
    for text in (f"{stem} {c}.{extension}", f"{missing}.{extension}"):
        queries.append(("absent", f"{rng.choice(verbs)} файл «{text}»", None))
    # Standard controls and toggles. Deliberately use both RU and EN UI.
    phrases = rng.sample(words, 12)
    ui = 1 if seed % 4 in (1, 2) else 0
    for i, (en, ru) in enumerate(phrases[:5]):
        text = (en, ru)[ui]
        y = y0 + spacing * (i + 1)
        x = w // 2 - 50
        box = (x, y - spacing // 2 + 1, w - 38, y + spacing // 2 - 2)
        if i % 2:
            paint.rectangle((x, y - 8, x + 16, y + 8), outline=line, width=2)
            if seed % 3:
                paint.line(
                    (x + 4, y, x + 7, y + 4, x + 13, y - 4), fill=accent, width=2
                )
            write(x + 27, y, text)
            record(
                "check",
                f"{rng.choice(verbs)} флажок «{text}»",
                (x, y - 8, x + 17, y + 9),
            )
        else:
            write(x, y, text)
            sh = rng.choice((9, 11, 13))
            sw = int(sh * rng.uniform(3.1, 4.3))
            left = w - 70 - sw
            top = y - sh
            paint.rounded_rectangle(
                (left, top, left + sw, y + sh), radius=sh, fill=accent
            )
            cx = left + sh if rng.randrange(2) else left + sw - sh
            paint.ellipse(
                (cx - sh + 3, y - sh + 3, cx + sh - 3, y + sh - 3), fill=panel
            )
            record(
                "toggle",
                f"{rng.choice(verbs)} переключатель «{text}»",
                (left, top, left + sw + 1, y + sh + 1),
            )
    y0 = h - 278 + rng.randint(0, 20)
    offset = rng.randint(180, 310)
    limit = rng.randint(165, 430)
    for i, (en, ru) in enumerate(phrases[5:8]):
        y = y0 + 46 * i + 20
        text = (en, ru)[ui]
        write(x0, y, text)
        hh = rng.randint(10, 18)
        box = (x0 + offset, y - hh, w - limit, y + hh)
        paint.rectangle(box, fill=fill, outline=line)
        request = rng.choice(
            (
                f"{rng.choice(verbs)} поле «{text}»",
                f"Покажи поле справа от «{text}»",
                f"Найди поле {text}",
                f"Locate the {text} input field",
            )
        )
        if probe:
            request = rng.choice(
                (
                    f"Где поле «{text}»",
                    f"Покажи мне поле для {text}",
                    f"Выбери поле {text}",
                )
            )
        record("entry", request, box)
    for i, (en, ru) in enumerate(phrases[8:12]):
        x = 43 + i * ((w - 74) // 4)
        y = h - 98
        box = (x, y - 22, x + 184, y + 22)
        paint.rounded_rectangle(box, radius=5, fill=fill, outline=line)
        write(x + 92, y, (en, ru)[ui], "mm")
        record(
            "translated" if not ui else "same", f"{rng.choice(verbs)} кнопку {ru}", box
        )
    queries.append(("absent", f"{rng.choice(verbs)} кнопку «{missing}»", None))
    return cv2.cvtColor(np.asarray(canvas), cv2.COLOR_RGB2BGR), queries
