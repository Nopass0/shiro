"""Отдельная подборка вымышленных документов для проверки Ши́ро на Windows."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from integrations.office.receipt import Reader
from integrations.office.receipt import verify as recognize

from .client import GROUP, LEAF, MAP, MARK, require, source, verify
from .paper import synthetic

HELP = """Сверка по снимку   /   Ши́ро для Windows 10 и 11

Тренировка на вымышленных документах. Здесь нет данных от реальной кассы.
Открывать почту, устанавливать Excel или подключать камеру не нужно.

1. Распакуй этот архив в новую локальную папку, куда можно записывать файлы.
   Запусти Shiro.exe. На странице «Задачи» выбери «Сверить таблицу».
   Нажми «Из папки» и укажи распакованный каталог «Проверка».
2. Открой «Склад.xlsx». Введи «Итоги ₽ не меньше 750,50».
   Нажми «Открыть и сверить по окну». Проверь выбранные столбцы
   «Доход, ₽» и «Возврат, ₽». При необходимости поправь выбор вручную.
3. Нажми «Сохранить новый XLSX». Получится новая книга с доходом
   750,50 ₽ и возвратом 900 ₽. В исходнике остались прежние числа.
4. Нажми «Сверить со снимком». Выбери столбец «Доход, ₽».
   Для каждой пробы укажи режим и «Выбрать PNG или JPEG». Файлы
   лежат в соседней папке «Снимки». Подпись по умолчанию «Итого».

Пробы

01   Фото монитора   /   01 Монитор.jpg
     Угол обзора и помехи смоделированы. Ожидается совпадение 750,50 ₽.
02   Прямой снимок   /   02 Два итога.png
     Сумма не подтверждается. На одном листе есть две строки «Итого».
03   Кассовый чек   /   03 Касса.png
     Напечатано 750.50 без обозначения валюты. Даже если число прочиталось,
     валюту нужно проверить вручную.
04   Прямой снимок   /   04 На копейку больше.png
     В строке «Итого» стоит 750,51 ₽. «Подытог» не подходит.
     Нажми «К книге и письму». Не отмечай ручное подтверждение.
     Ши́ро не должна подготовить письмо. Вернись в «Сверить со снимком».
05   Прямой снимок   /   05 Совпадение.png
     Теперь в строке «Итого» стоит 750,50 ₽. Кнопка «К книге и письму»
     вернёт к сводке. При желании выбери «Подготовить письмо», проверь
     вложение и нажми «Сохранить черновик EML». Отправки нет.

Проверяй показанные фрагменты глазами. Если значение или подпись
не подтвердились, не соглашайся с непроверенным результатом.
F9 останавливает текущую операцию. Уже записанные файлы сохраняются.
"""
ENTRIES = (
    ("monitor.jpg", "01 Монитор.jpg", "monitor", 75050),
    ("duplicate.png", "02 Два итога.png", "image", None),
    ("till.png", "03 Касса.png", "receipt", 75050),
    ("changed.png", "04 На копейку больше.png", "image", 75051),
    ("matched.png", "05 Совпадение.png", "image", 75050),
)


def practice(folder: Path, output: Path):
    # Эта команда не принимает произвольные пользовательские снимки.
    # Сверяем стенд, режим, побайтный список и содержимое отрисовки.
    import cv2

    from .client import statement

    run = json.loads((folder / "verified.json").read_bytes())
    seed = run["seed"]
    require((folder / "fixture").read_bytes() == MARK, "Нет учебного комплекта")
    require(run == verify(folder, seed), "Сеанс не подтверждён")
    data = {
        "00 Как проверить.txt": HELP.replace("\n", "\r\n").encode("utf-8-sig"),
        f"{GROUP}/{LEAF}": source(),
    }
    reader = Reader()
    for file, title, mode, expected in ENTRIES:
        raw = (folder / file).read_bytes()
        if mode == "receipt":
            page, _ = synthetic(seed, "clear", value=75050)
            ref = cv2.imencode(".png", page)[1].tobytes()
        else:
            ref = statement(seed, MAP[file])
        require(ref == raw, "Учебное изображение не воспроизведено")
        tag = "Итог чека" if mode == "receipt" else "Итого"
        reply = recognize(raw, mode, tag, reader=reader)
        require(reply["cents"] == expected, "Не подтверждено число")
        unit = "₽" if expected is not None and mode != "receipt" else ""
        require(reply["unit"] == unit, "Не подтверждена валюта")
        data["Снимки/" + title] = ref
    with ZipFile(output, "x") as pack:
        for name, body in data.items():
            item = ZipInfo(name)
            item.compress_type = ZIP_DEFLATED
            pack.writestr(item, body)
    with ZipFile(output) as pack:
        require(
            pack.testzip() is None
            and data == {s: pack.read(s) for s in pack.namelist()},
            "Ошибка упаковки",
        )
    return {
        "seed": seed,
        "files": len(data),
        "sha256": hashlib.sha256(output.read_bytes()).hexdigest(),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    print(practice(a.folder, a.output))
