"""Кадры Edge и дочернего Win32 с отметками. Повтор двух эпизодов в замедлении."""

from __future__ import annotations

import argparse
import bisect
import json
import math
import wave
from functools import lru_cache
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
from PIL import Image, ImageDraw

from bench.office_clarify_movie import clock, line_block
from bench.office_request_movie import (
    BG,
    FPS,
    GREEN,
    GREY,
    LINE,
    PEACH,
    RATE,
    VIOLET,
    WHITE,
    H,
    W,
    place,
    save_video,
    write,
)

from . import papers
from .replay import replay
from .voice import samples

PHASES = (
    ("intro", 0, 0, 0, 5.4),
    ("web", 0, 0, 7, 3.4),
    ("web", 0, 8, 8, 2.4),
    ("web", 0, 9, 17, 3.3),
    ("web", 0, 18, 18, 2.2),
    ("native", 0, 0, 2, 1.5),
    ("native", 0, 3, 5, 3.1),
    ("native", 0, 6, 8, 1.6),
    ("native", 0, 9, 11, 3.2),
    ("native", 0, 12, 39, 5.1),
    ("saved", 0, 0, 0, 3.8),
    ("web", 2, 0, 4, 2.4),
    ("native", 2, 0, 3, 1.8),
    ("native", 2, 4, 5, 5.0),
)
COUNTS = [round(t * FPS) for *_, t in PHASES]
SEGMENTS = {
    0: (
        "Заявка № 42",
        "Ши́ро получает вымышленную команду. Звук проходит через детектор речи и локальное распознавание T-One.",
        "Команда синтезирована голосом cl15.",
    ),
    1: (
        "Поиск в очереди",
        "Требуется принятая заявка на возврат. Ши́ро проверяет весь список, чтобы исключить второй подходящий номер.",
        "Круг отмечает точку нажатия.",
    ),
    2: (
        "Неверная карточка",
        "Страница подменила заявку после перехода. Ши́ро замечает несовпадение с командой и нажимает «Назад».",
        "Вложение пока не загружено.",
    ),
    3: (
        "Второй поиск",
        "Изменились тема, шрифт и порядок столбцов. Ши́ро находит строку по её содержимому.",
        "Доступны только снимки вкладки.",
    ),
    4: (
        "Получить таблицу",
        "Тип, номер, статус и позиция совпали. Ши́ро скачивает CSV и сверяет его с вложением учебного письма.",
        "Получен один локальный файл.",
    ),
    5: (
        "Одинаковые суммы",
        "Строка 5980. На экране 4 673,66 рубля в книге и в заявке. Ши́ро переносит номер на «Сходится».",
        "Оранжевые линии рисует сама программа.",
    ),
    6: (
        "Перенос потерян",
        "Карточка осталась вверху. Ши́ро повторяет движение и только после проверки нажимает «Далее».",
        "Пропуск движения задан тестом.",
    ),
    7: (
        "Новая строка",
        "Строка 3091. В заявке на 44,68 рубля больше, чем в книге. Ши́ро выбирает «Избыток».",
        "Суммы сравниваются в целых копейках.",
    ),
    8: (
        "Чужая колонка",
        "Стенд положил карточку в «Недостачу». Ши́ро видит её там, переносит в «Избыток» и проверяет результат.",
        "Направление стрелки взято из журнала.",
    ),
    9: (
        "Ещё семь строк",
        "У каждой строки свой номер. Перед каждым ходом заново читаются обе суммы и положение карточки.",
        "Среди разниц есть плюс и минус одна копейка.",
    ),
    10: (
        "Три локальных файла",
        "Сверены все девять строк, затем проверены сохранённые XLSX, DOCX и EML. Вложение черновика совпало с проверенной книгой.",
        "Адресатов нет. Отправки нет.",
    ),
    11: (
        "Другая задача",
        "Поступила текстовая команда по поставкам. Ши́ро ищет заявку № 35 и получает новую таблицу.",
        "Отдельный сеанс с пятью строками.",
    ),
    12: (
        "Первая строка",
        "Обе суммы подтверждены по документам. Ши́ро переносит карточку в «Недостачу».",
        "Следующая задача появится после нажатия.",
    ),
    13: (
        "Стоп на копейке",
        "Вложение содержит 5 410,34. На экране 5 410,35. Действие с этой карточкой отменено.",
        "Ни одного выходного файла. Исходники целы.",
    ),
}
NOTE = (
    "Учебный сценарий. Голос cl15 подготовлен заранее, реплики запускаются по событиям."
)


def sound(_unused, file):
    from scipy.signal import resample_poly

    data = np.zeros(round(sum(COUNTS) * RATE / FPS), np.int16)
    for i, clip in (
        (0, "returns"),
        (6, "lost"),
        (8, "repair"),
        (10, "ready"),
        (13, "stop"),
    ):
        pos = round((sum(COUNTS[:i]) / FPS + 0.28) * RATE)
        signal = resample_poly(samples(clip).astype("f"), 3, 2)
        if pos + len(signal) > sum(COUNTS[: i + 1]) * RATE / FPS:
            raise ValueError("Голос не помещается в эпизод")
        data[pos : pos + len(signal)] = np.rint(signal.clip(-32767, 32767)).astype(
            "<i2"
        )
    with wave.open(str(file), "wb") as f:
        f.setparams((1, 2, RATE, 0, "NONE", "not compressed"))
        f.writeframes(data.tobytes())


def arrow(canvas, p, q):
    d = ImageDraw.Draw(canvas)
    a = math.atan2(q[1] - p[1], q[0] - p[0])
    start = (p[0] + 25 * math.cos(a), p[1] + 25 * math.sin(a))
    point = (q[0] - 26 * math.cos(a), q[1] - 26 * math.sin(a))
    for color, w in ((BG, 10), ("#ee7046", 5)):
        d.line([start, point], fill=color, width=w)
        for k in (-0.55, 0.55):
            d.line(
                [
                    point,
                    (point[0] - 22 * math.cos(a + k), point[1] - 22 * math.sin(a + k)),
                ],
                fill=color,
                width=w,
            )


def panel(draw, tag, badge, phase):
    draw.line((52, 92, 1548, 92), fill=LINE, width=2)
    write(draw, 52, 32, "ШИ́РО    /    СКЛАД И ВОЗВРАТЫ", 26, GREEN)
    write(draw, 745, 37, tag, 22, GREY, False)
    write(draw, 1320, 35, badge, 21, VIOLET)
    write(draw, 52, 816, NOTE, 20, GREY, False)
    write(
        draw,
        52,
        856,
        "Windows Server 2025   ·   Edge 159   ·   Win32   ·   Фрагменты замедлены. Метки вверху показывают исходное время.",
        18,
        GREY,
        False,
    )
    base = sum(COUNTS[:phase]) / sum(COUNTS)
    draw.line((52, 787, 1548, 787), fill=LINE, width=3)
    draw.line((52, 787, 52 + round(1496 * base), 787), fill=GREEN, width=4)


def left_info(draw, i, record):
    head, desc, footer = SEGMENTS[i]
    color = PEACH if i in (2, 6, 8, 13) else GREEN
    write(draw, 52, 140, head, 33, color)
    y = line_block(draw, 52, 215, desc, 466, 25, WHITE, False)
    if i == 13:
        write(draw, 52, 490, "Вложение   5 410,34", 26, GREEN)
        write(draw, 52, 540, "На экране  5 410,35", 26, PEACH)
    elif record and "number" in record and i != 13:
        write(draw, 52, 517, f"Строка   {record['number']}", 22, VIOLET)
        write(draw, 52, 560, "Книга   " + papers.money(record["expected"]), 24, WHITE)
        write(draw, 52, 599, "Заявка   " + papers.money(record["actual"]), 24, WHITE)
    elif record and "state" in record and record["state"]["phase"] == "queue":
        count = record["state"]["seen"]
        write(draw, 52, max(y + 20, 535), f"Подходящих строк   {count}", 21, VIOLET)
    line_block(draw, 52, 676, footer, 470, 22, color, False)


def front(draw):
    draw.rounded_rectangle((500, 136, 1546, 744), radius=24, fill="#152239")
    write(draw, 559, 207, "ЗВУКОВОЙ ВХОД   /   4,29 С", 22, GREEN)
    line_block(
        draw,
        559,
        285,
        "«Проверь возвраты по заявке сорок два. Сделай сводку и черновик».",
        1470,
        41,
        WHITE,
        True,
    )
    wave_data = samples("returns").astype(np.float32)
    for j, block in enumerate(np.array_split(wave_data, 184)):
        h = max(2, round(90 * float(np.max(np.abs(block))) / 32767))
        x = 560 + 5 * j
        draw.line((x, 551 - h, x, 551 + h), fill=VIOLET, width=3)
    write(draw, 559, 669, "Возвраты    /    42    /    Сводка + черновик", 26, GREEN)


def completed(draw, rows):
    draw.rounded_rectangle((500, 132, 1546, 749), radius=22, fill="#152239")
    write(
        draw,
        539,
        166,
        "Итоги.xlsx     ·     Сводка.docx     ·     Черновик.eml",
        26,
        GREEN,
    )
    for j, row in enumerate(rows):
        y = 231 + j * 40
        if j in (0, 3, 8):
            draw.rounded_rectangle((530, y - 8, 1512, y + 29), 7, fill="#223551")
        for k, value in enumerate(row):
            write(
                draw,
                (550, 790, 1045, 1284)[k],
                y,
                value,
                22,
                VIOLET if not j else WHITE,
                not j or k == 0,
            )
    write(draw, 542, 672, "Общая разница    -107,94 ₽", 27, PEACH)
    write(draw, 1104, 676, "По данным DOCX", 20, GREY, False)


@lru_cache(maxsize=3)
def render_one(root, i, k):
    path = Path(root)
    lane, n, _, _, _ = PHASES[i]
    case = path / f"task-{n:02}"
    t = json.loads((case / "trace.json").read_bytes())
    canvas = Image.new("RGB", (W, H), BG)
    draw = ImageDraw.Draw(canvas)
    item = None
    if lane == "intro":
        front(draw)
        label = "Входной WAV"
    elif lane == "saved":
        memo = papers.read_document((case / papers.RESULT / papers.REPORT).read_bytes())
        completed(draw, memo[1][0])
        label = "Сверка документов   ·   " + clock(t["saved_ms"])
    else:
        rows = t[lane]
        item = rows[k]
        label = (
            ("Вкладка Edge" if lane == "web" else "Окно Win32")
            + "   ·   "
            + clock(item["ms"])
        )
        image = case / item["frame"]
        with Image.open(image) as photo:
            w, h = photo.size
        point = item.get("point")
        points = item.get("points", [])
        if points:
            point = points[0]
        if item.get("action") == "mark":
            point = None
        zone = (1054, 624)
        place(canvas, 488, 132, image, (0, 0, w, h), point, "#ef7440", zone)
        if item.get("action") in ("less", "same", "more"):
            scale = min(zone[0] / w, zone[1] / h)
            x = 488 + (zone[0] - round(w * scale)) // 2
            y = 132 + (zone[1] - round(h * scale)) // 2
            arrow(canvas, *[(x + a * scale, y + b * scale) for a, b in points])
        if item.get("role") == "drag":
            item = rows[k - 1]
    left_info(draw, i, item)
    panel(draw, label, "01    /    Возвраты" if n == 0 else "02    /    Поставки", i)
    return canvas


def movie(payload, i, p):
    root, traces = payload
    lane, n, start, stop, _ = PHASES[i]
    k = start
    if start != stop:
        frames = traces[n][lane]
        times = [frames[j]["ms"] for j in range(start, stop + 1)]
        # Задержка в конце фрагмента нужна, чтобы можно было прочитать действие.
        now = times[0] + p * (
            times[-1] - times[0] + min(180, (times[-1] - times[0]) * 0.35)
        )
        k = start + bisect.bisect_right(times, now) - 1
    return render_one(root, i, k)


def issue(root, prefix, *, dry=False):
    replay(root)
    traces = {
        n: json.loads((root / f"task-{n:02}" / "trace.json").read_bytes())
        for n in (0, 2)
    }
    if traces[0]["seed"] != 675078869 or any(
        t["browser"] != "Edg/159.0.4402.55" for t in traces.values()
    ):
        raise ValueError("Требуется проверенная серия 52719597517")
    for i, (_, _, a, b, _) in enumerate(PHASES):
        for k in range(a, b + 1):
            render_one(root, i, k)
    for mark, i, k in (
        ("click", 1, 7),
        ("repair", 8, 9),
        ("result", 10, 0),
        ("stop", 13, 5),
    ):
        render_one(root, i, k).save(prefix.with_name(prefix.name + "-" + mark + ".png"))
    if dry:
        return
    save_video((root, traces), None, prefix, audio=sound, sizes=COUNTS, render=movie)
    with ZipFile(prefix.with_suffix(".zip"), "x", compression=ZIP_DEFLATED) as z:
        for i, folder in ((0, "Заявка 42"), (2, "Заявка 35")):
            task = root / f"task-{i:02}"
            for sub in ("Материалы", papers.RESULT):
                if (task / sub).exists():
                    for file in (task / sub).iterdir():
                        z.write(file, f"{folder}/{sub}/{file.name}")
            z.write(task / "trace.json", f"{folder}/trace.json")
        z.writestr(
            "О примере.txt",
            (
                "Учебные копии из Windows Server 2025, запуск 52719597517.\r\n"
                "Заявка 42 завершена. Вложение черновика совпало с Итоги.xlsx. Ничего не отправлялось.\r\n"
                "Заявка 35 остановлена. В строке 6187 на экране было на одну копейку больше, чем во вложении.\r\n"
                "В журнале указаны пути к кадрам, сами кадры в эту подборку не включены.\r\n"
            ).encode("utf-8-sig"),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("prefix", type=Path)
    p.add_argument("--dry", action="store_true")
    a = p.parse_args()
    issue(a.root, a.prefix, dry=a.dry)
