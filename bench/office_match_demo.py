"""Покадровый повтор выбора полей клиентом Windows по журналу двух сеансов."""

import argparse
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from PIL import Image

from bench.office_counts_demo import panel, stamp
from bench.office_envelope_demo import seconds
from bench.office_mail_demo import AMBER, LILAC, MINT, MUTE, WHITE, put
from bench.office_match_verify import BOOK, CASES, FIRST, MESSAGE, OUT, SECOND, verify
from bench.office_timed_demo import render, side

SPEED = 3
INTRO = 4200
OUTRO = 5000
TAIL = 730
PAUSE = 1850
STRIP = "Снимки Windows  ·  Воспроизведение в темпе ⅓× с паузами  ·  Кольцо отмечает нажатие тестового драйвера  ·  Учебные файлы"
CAPTIONS = {
    "overview": (
        "Открыть сверку",
        "В клиенте есть отдельный режим для сравнения двух выгрузок. Драйвер выбирает его в окне «Задачи».",
        518,
    ),
    "open": (
        "Передать CSV",
        "Сначала Ши́ро получает «Приёмка.csv». Группа повторяется, а номер пломбы различается у всех десяти строк.",
        365,
    ),
    "first": (
        "Передать XLSX",
        "В «Контроль.xlsx» у столбцов другие названия. Строки идут в обратном порядке.",
        454,
    ),
    "second": (
        "Нужен выбор полей",
        "Заголовков для обычной подсказки недостаточно. Драйвер нажимает одну кнопку. Индексы полей модели не передаются.",
        515,
    ),
    "chosen": (
        "Поле к полю",
        "В «Пломбе» и «Пакете» одни и те же коды. Для сравнения сеть выбрала «Приход» и «По факту». Теперь нужно подтвердить единицы.",
        593,
    ),
    "approved": (
        "Единицы проверены",
        "Оператор может изменить подсказку перед расчётом. Здесь подтверждение даёт тестовый драйвер.",
        593,
    ),
    "compared": (
        "Разница в 18 единиц",
        "В строке Ф-0005 ожидалось 19, получено 1. Всего 175 в первой таблице и 157 во второй. Девять других записей совпадают.",
        858,
    ),
    "book": (
        "Книга сохранена",
        "В отдельной папке создана сверка с ключами, значениями и номерами строк. Оригиналы не изменились.",
        339,
    ),
    "preview": (
        "Проверить письмо",
        "В тексте и вложении только причина и число расхождений. Суммы, коды и исходные таблицы в письмо не включены.",
        603,
    ),
    "complete": (
        "Черновик сохранён",
        "Файл .eml лежит рядом с книгой. В нём нет адресата. Письмо никуда не отправлено.",
        348,
    ),
}
SAVES = {
    ("reordered", "chosen"): "chosen",
    ("reordered", "compared"): "compared",
    ("reordered", "preview"): "letter",
    ("ambiguous", "chosen"): "refused",
}


def words(case, stage):
    if case == "ambiguous":
        if stage == "first":
            return (
                "Вторая проверка",
                "В обеих копиях появилась «Отметка». В ней ровно те же числа, что и в сравниваемых полях.",
                454,
            )
        if stage == "second":
            return (
                "Две одинаковые пары",
                "Снова даём Ши́ро выбрать поля. По совпадениям в строках обе колонки подходят одинаково хорошо.",
                515,
            )
        if stage == "chosen":
            return (
                "Выбор за человеком",
                "Ши́ро попросила выбрать поля вручную. Выбранных полей, расчёта, записи книги и письма в этом сеансе нет.",
                560,
            )
    return CAPTIONS[stage]


def slide(report, final):
    title = (
        "Что подтвердилось при повторной проверке"
        if final
        else "Может ли Ши́ро сопоставить столбцы без подсказки?"
    )
    canvas, d = panel("ПОДБОР ПОЛЕЙ    /    CSV + XLSX", title, STRIP)
    if final:
        rows = [
            ("4 поля", "Назначены моделью без выбора в списках"),
            ("9 из 10", "Записей совпало по коду и значению"),
            ("1 запись", "Найдена разница в 18 единиц"),
            ("1 черновик", "Сверен состав и отсутствие получателей"),
            ("2-й случай", "При неоднозначности файлов не создано"),
        ]
        total = sum(report[case]["ms"] for case in CASES)
        side(
            d,
            "Два сеанса Windows",
            seconds(total),
            "Время по журналу вместе с записью файлов и захватом кадров. Проверка повторена по выгрузкам, книге и письму.",
            MINT,
        )
    else:
        rows = [
            ("Приёмка.csv", "Группа     ·     Пломба     ·     Приход"),
            ("Контроль.xlsx", "По факту     ·     Пакет     ·     Станция"),
            ("01    Сверка", "Найти ключ, показатель и расхождение"),
            ("02    Дубль", "Что, если два столбца равноценны?"),
            ("Подтверждение", "Выбор можно изменить перед расчётом"),
        ]
        side(
            d,
            "Как устроен опыт",
            "Две локальные сети",
            "Модель видит данные таблиц. Кнопки нажимает тестовый драйвер. Он не отмечает столбцы и не подсказывает модели ответ.",
            LILAC,
        )
    for i, (key, value) in enumerate(rows):
        y = 203 + i * 117
        d.rounded_rectangle((40, y, 1086, y + 93), radius=14, fill="#1B253D")
        put(d, (67, y + 28), key, 28, [MINT, LILAC, MINT, AMBER, MINT][i], True)
        put(d, (384, y + 31), value, 23, WHITE)
    return canvas


def play(folder, report):
    yield 0, slide(report, False), None, None, None
    offset = INTRO
    for index, name in enumerate(CASES, 1):
        events = json.loads((folder / name / "route.json").read_bytes())["events"]
        for i, row in enumerate(events):
            if row["kind"] != "frame":
                continue
            stage = row["detail"]["stage"]
            title = (
                "Разные названия и обратный порядок строк"
                if index == 1
                else "В каждой таблице есть дублирующий столбец"
            )
            canvas, d = panel(f"ПОДБОР ПОЛЕЙ    /    {index:02} ИЗ 02", title, STRIP)
            detail, note, end = words(name, stage)
            y = 36 if stage == "overview" else 62
            if stage == "compared":
                y = 285
            with Image.open(folder / name / row["detail"]["file"]) as src:
                transform = stamp(
                    canvas,
                    src.convert("RGB").crop((213, y, 1105, end)),
                    (40, 182, 1098, 815),
                )
            point = when = None
            nxt = events[i + 1]
            if nxt["kind"] == "driver":
                x1 = nxt["detail"]["x"] - 213
                y1 = nxt["detail"]["y"] - y
                if not (0 <= x1 < 892 and 0 <= y1 < end - y):
                    raise ValueError((stage, x1, y1))
                point = transform(x1, y1)
                when = offset + SPEED * nxt["ms"]
            key = SAVES.get((name, stage))
            color = AMBER if key == "refused" else MINT if key else LILAC
            side(d, "В сеансе   /   " + seconds(row["ms"]), detail, note, color)
            put(d, (1135, 777), "Сверху — время ролика", 19, MUTE)
            yield offset + SPEED * row["ms"], canvas, point, when, key
            if key:
                offset += PAUSE
        offset += SPEED * events[-1]["ms"] + TAIL
    yield offset, slide(report, True), None, None, "final"


def movie(folder, prefix):
    report = verify(folder)
    if any(not report[name]["transport"].startswith("Win32") for name in CASES):
        raise ValueError("Нужны снимки Windows")
    end = (
        INTRO
        + OUTRO
        + len(SAVES) * PAUSE
        + sum(SPEED * report[case]["ms"] + TAIL for case in CASES)
    )
    render(prefix, end, play(folder, report), 16, set(SAVES.values()) | {"final"})
    with ZipFile(prefix.with_suffix(".zip"), "x", compression=ZIP_DEFLATED) as z:
        z.writestr(
            "Учебные файлы.txt",
            "Синтетические примеры. Данные и имена вымышлены. Никому ничего не отправлено.\nВ первой папке входные копии, локальная сверка и черновик без адресата. Во второй Ши́ро воздержалась от выбора. В обеих остались исходные файлы.\n",
        )
        z.writestr(
            "Проверка.json", json.dumps(report, ensure_ascii=False, indent=2) + "\n"
        )
        for name, title in zip(
            CASES, ("01 — Перестановка", "02 — Повтор"), strict=True
        ):
            root = folder / name
            for path in (
                Path(FIRST),
                Path(SECOND),
                Path(OUT) / BOOK,
                Path(OUT) / MESSAGE,
            ):
                if (root / path).is_file():
                    z.writestr(f"{title}/{path.as_posix()}", (root / path).read_bytes())


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("prefix", type=Path)
    args = cli.parse_args()
    movie(args.folder, args.prefix)
