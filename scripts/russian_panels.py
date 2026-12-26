"""Russian document, spreadsheet and mail controls filmed at a random angle.

Generate groups with confusable names, unseen fonts and an absent label per row.
Content is rendered before running OCR. Queries and controls are written to a
separate file. No reference boxes are passed to detection or recognition.
"""

from __future__ import annotations

import argparse
import gzip
import io
import json
import time
import zipfile
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from scripts.angled_ocr import capture, rough_crop
from shira.ocr import OCR

TRAIN = """
Открыть|Открыть папку|Открыть копию|Свойства|Рабочий стол|Вид|Поделиться|Переименовать
Сортировка|Сортировка по дате|По типу|По имени|По размеру|По убыванию|Имя файла
Вставить|Вставить ссылку|Вставить как текст|Буфер обмена|Копировать|Переместить|Удалить
Сохранить|Сохранить как|Сохранить копию|Сохранить всё|Сохранение|Автосохранение|Правка
Печать|Экспорт|Печатать|Файл|Поиск|Заменить|Отмена|Повторить|Создать
Проверка|Проверка данных|Защита|Формулы|Формат|Процент|Значение|Рецензирование
Отчёт|Отчёт за месяц|Сводный отчёт|Детали|Добавить лист|Вставить строки|Скрыть
Входящие|Исходящие|Отправленные|Отложенные|Избранное|Черновики|Корзина|Спам|Архив
В архив|Новый ярлык|Новая папка|Переместить в|Поставить метку|Написать|Отметить
Ответить|Ответить всем|Переслать|Перенаправить|Загрузить|Получить|Получатель|Отправитель
Главная|Настройки|Помощь|Параметры|Уведомления|Справка|Конфиденциальность|Язык
Вкладка|Новая вкладка|Новое окно|Закрыть вкладку|История|Окна|Закладки|Недавние
Загрузки|Файлы|Документы|Данные|Изображения|Папка|Почта|Письма|Страница
Назад|Далее|Вперёд|Готово|Остановить|Стоп|Закрыть|Применить|Нет|Да|ОК
Поиск|Найти|Найти далее|Найти всё|Поиск по сайту|Искать|Фильтр|Фильтры
Учётная запись|Вход|Выход|Подключение|Сеть|Звук|Питание|Принтеры|Устройства
Операции|Продукт|Количество|Сумма|Всего|Товар|Цена|Склад|Остаток|Позиция
Ссылка|Копировать ссылку|Ссылка на файл|Код|Проекты|Список|Карта|Обзор
"""
RESERVE = """
Добавить правило|Изменить правило|Удалить правило|Применить правило|Показать все
Пометить прочитанным|Непрочитанные|Подписки|Важные|Все письма|Папки поиска
Показывать итог|Убрать итог|Промежуточный итог|Итоги|Объединить ячейки|Поля
Вложения|Скачать вложения|Загрузить вложения|Загрузить из облака|Прикрепить файл
Версия документа|Предыдущая версия|Сравнить версии|Доступ|Разрешения|Копии
Запланировано|Сверка|Сверено|Не сверено|Повторная сверка|Просрочено|Исполнитель
Реестр|Счета|К возврату|Возврат|Без налога|С налогом|Налог|Валюта|Курс
Выделить|Выделить всё|Снять выделение|Обратить выбор|Очистка|Развернуть
"""


def sets(text):
    return [row.split("|") for row in text.strip().splitlines()]


class Canvas:
    def __init__(self, archive):
        with zipfile.ZipFile(archive) as z:
            self.fonts = {
                k: z.read(k) for k in sorted(z.namelist()) if k.endswith(".ttf")
            }
        self.types = [k for k in self.fonts if not k.startswith("NotoSans")]
        self.held = [k for k in self.fonts if k.startswith("NotoSans")]

        self.instances = {}

    def font(self, name, size):
        key = (name, size)
        if key not in self.instances:
            self.instances[key] = ImageFont.truetype(io.BytesIO(self.fonts[name]), size)
        return self.instances[key]

    def draw(self, seed, test=False):
        rng = np.random.default_rng(seed)
        rows = sets(RESERVE if test else TRAIN)
        heading = "Проверка документов" if test else "Обработка файлов"
        dark = rng.random() < 0.36
        if dark:
            bg, ink, rule, face, main, light = (
                "#1f2227",
                "#f2f2fb",
                "#454955",
                "#30353e",
                "#94bfff",
                "#12171a",
            )
        else:
            bg, ink, rule, face, main, light = (
                "#f5f6f9",
                "#1e2534",
                "#d7dce3",
                "#ffffff",
                "#2254b1",
                "#ffffff",
            )
        width, height = 1280, 720
        image = Image.new("RGB", (width, height), bg)
        g = ImageDraw.Draw(image)
        face_name = rng.choice(self.held if test else self.types)
        size = int(rng.integers(12, 23))
        font = self.font(face_name, size)
        g.rectangle((0, 0, width, 65), fill=ink if not dark else "#0b0d11")
        g.text(
            (22, 26),
            heading,
            font=self.font(face_name, 21),
            anchor="lm",
            fill="#ffffff",
        )
        items = []
        choices = list(rng.permutation(len(rows)))
        if test:
            choices *= 2
        neg = []
        used = set()
        cols = int(rng.integers(3, 6))
        for i in range(11):
            y = 80 + i * 56
            if i in [2, 5, 8]:
                g.line((16, y - 8, width - 16, y - 8), rule, 1)
            words = [v for v in rows[choices[i]] if v not in used]
            if len(words) < 3 or rng.random() < 0.2:
                prefix = str(
                    rng.choice(
                        ["Акт", "Счёт", "Бланк", "Платёж"]
                        if test
                        else ["Файл", "Заявка", "Договор", "Каталог", "Таблица"]
                    )
                )
                start = int(rng.integers(10, 988))
                words = [f"{prefix} {start + j}" for j in range(cols + 2)]
            n = min(cols, len(words) - 1)
            rng.shuffle(words)
            neg.append(words[n])
            used.add(words[n])
            for j, word in enumerate(words[:n]):
                x = 22 + int(j * (width - 32) / n)
                f = font
                while f.getlength(word) > (width - 32) / n - 40 and f.size > 11:
                    f = self.font(face_name, f.size - 1)
                if f.getlength(word) > (width - 32) / n - 34:
                    continue
                w = int(f.getlength(word) + rng.integers(26, 38))
                style = int(rng.integers(0, 7))
                if style <= 3:
                    g.rounded_rectangle(
                        (x, y, x + w, y + 39),
                        int(rng.integers(0, 8)),
                        fill=main if style == 0 else face,
                        outline=rule if style in (1, 2) else None,
                    )
                color = light if style == 0 else main if style == 6 else ink
                g.text((x + w // 2, y + 18), word, font=f, anchor="mm", fill=color)
                used.add(word)
                items.append(
                    {
                        "instruction": word,
                        "bbox": [
                            x / width,
                            y / height,
                            (x + w) / width,
                            (y + 39) / height,
                        ],
                    }
                )
        return (
            np.array(image)[:, :, ::-1].copy(),
            items,
            [s for s in neg if s not in {p["instruction"] for p in items}],
            size,
            face_name,
        )


def run(a):
    cv2.setNumThreads(1)
    if a.cuda:
        import onnxruntime as ort
        import torch

        from shira import ocr

        assert torch.cuda.is_available()

        def session(path, threads):
            opt = ort.SessionOptions()
            opt.intra_op_num_threads = 1
            sess = ort.InferenceSession(
                str(path),
                sess_options=opt,
                providers=[
                    ("CUDAExecutionProvider", {"cudnn_conv_algo_search": "HEURISTIC"}),
                    "CPUExecutionProvider",
                ],
            )
            if sess.get_providers()[0] != "CUDAExecutionProvider":
                raise RuntimeError("CUDA unavailable")
            return sess

        ocr.session = session
    net = OCR(a.models, threads=a.threads)
    painter = Canvas(a.fonts)
    start = time.perf_counter()
    a.out.parent.mkdir(exist_ok=True, parents=True)
    total = 0
    labels = {}
    with gzip.open(a.out, "wt", encoding="utf8") as output:
        for i in range(a.count):
            split = ["test", "dev"][(i // 10) % 2] if i % 10 == 0 else "train"
            seed = 130590 + i
            source, items, negs, size, font = painter.draw(seed, split == "test")
            image, p = capture(source, seed + 230317, near=i % 3 != 1)
            crop = rough_crop(image, p, source.shape, seed + 1)
            boxes = net.detect(crop, 1280)
            lines = [
                [x, y, r, b, s, round(c, 3)]
                for (x, y, r, b), (s, c) in zip(boxes, net.read(crop, boxes))
                if s and c >= 0.34
            ]
            name = f"{split}-{seed}"
            labels[name] = [items, negs, size, font]
            output.write(
                json.dumps([name, 1280, 720, lines], ensure_ascii=False) + "\n"
            )
            total += len(lines)
            if (i + 1) % 50 == 0:
                output.flush()
                print(i + 1, total, round(time.perf_counter() - start, 2), flush=True)
    a.out.with_suffix(".json").write_text(
        json.dumps(labels, ensure_ascii=False), "utf8"
    )
    print(
        "finished",
        len(labels),
        total,
        round(time.perf_counter() - start, 2),
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--cuda", action="store_true")
    p.add_argument("--threads", default=1, type=int)
    p.add_argument("--count", type=int, default=1400)
    p.add_argument("--models", type=Path, default=Path(".local/models"))
    p.add_argument("--fonts", type=Path, default=Path("data/raw/voice/fontru.npz"))
    p.add_argument("--out", type=Path, default=Path("runs/atlas/ru.npz"))
    run(p.parse_args())
