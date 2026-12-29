"""Повторить пять сеансов Windows по снимкам и координатам тестового драйвера."""

import argparse
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from PIL import Image

from bench.office_counts_demo import panel, stamp
from bench.office_envelope_demo import seconds
from bench.office_mail_demo import AMBER, LILAC, MINT, MUTE, WHITE, put
from bench.office_pair_verify import BOOK, MESSAGE, OUT, SOURCE, verify
from bench.office_timed_demo import render, side

LABELS = {
    "balanced": (
        "Равные итоги, разные платежи",
        "В обеих таблицах по 2 225,00 ₽. У операции ОП-003 не хватает 75 ₽, у ОП-004 лишние 75 ₽.",
    ),
    "duplicates": (
        "Что делать с повторами",
        "Один код встретился трижды. Есть пропуски ключа и значения. Ши́ро оставила спорные строки отдельно.",
    ),
    "choices": (
        "Вместо обложки нужен второй лист",
        "Номер 00094 сохранил нули в начале. На складе 40 штук, в реестре 37. Нужно проверить разницу в три штуки.",
    ),
    "clean": (
        "Другая очерёдность строк",
        "Все четыре операции совпадают по коду и сумме. Сохранена книга. Повода писать о расхождениях нет.",
    ),
    "blocked": (
        "У столбцов разные валюты",
        "В левой таблице рубли, в правой доллары. Ши́ро не выбрала курс сама. Сравнение и сохранение заблокированы.",
    ),
}
STAGES = {
    "overview": "Открыть сравнение",
    "open": "Передать первый файл",
    "account": "Уточнить разделитель",
    "delimiters": "Выбрать точку с запятой",
    "parsed": "Передать книгу XLSX",
    "ledger": "Сопоставить по коду",
    "tabs": "Перейти на «Выдачи»",
    "table": "Подтвердить единицы",
    "accepted": "Сравнить количество",
    "comparison": "Сохранить книгу",
    "created": "Подготовить письмо",
    "draft": "Сохранить черновик",
    "written": "Два файла готовы",
}
SNAPSHOTS = {
    ("balanced", "comparison"): "same",
    ("duplicates", "draft"): "counts",
    ("choices", "comparison"): "code",
    ("blocked", "ledger"): "blocked",
}
STRIP = "Реальные снимки Windows  ·  Кольцо отмечает нажатие драйвера  ·  Темп ½× с паузами  ·  Учебные копии  ·  Отправки нет"


def caption(name, stage):
    title = STAGES[stage]
    if name == "choices" and stage in ("account", "ledger"):
        title = "Передать книгу XLSX" if stage == "account" else "Проверить лист"
    if name == "blocked" and stage == "ledger":
        title = "Сравнение остановлено"
    if name == "clean" and stage == "created":
        title = "Только книга"
    text = LABELS[name][1]
    if stage in ("draft", "written"):
        text = "В письмо попали причины и число записей. В нём нет сумм, ключей или получателя. Клиент сохраняет локальную копию."
    elif name == "duplicates" and stage == "comparison":
        text = "Второй итог скрыт из-за пропуска. Из 11 исходных строк получено 9 записей. Восемь требуют проверки."
    elif name == "choices" and stage in ("tabs", "table", "accepted"):
        text = "В книге два листа. На первом только название. После смены листа нужно подтвердить, что оба столбца измеряются в штуках."
    return title, text


def summary(report, intro):
    canvas, draw = panel(
        "ДВЕ ВЫГРУЗКИ    /    CSV + XLSX",
        "Как Ши́ро ищет расхождения"
        if intro
        else "Сверка результатов с исходными строками",
        STRIP,
    )
    colors = [MINT, LILAC, AMBER, MINT, AMBER]
    lines = (
        [
            ("01    Платежи", "Почему равных итогов недостаточно"),
            ("02    Повторы", "Пропуски, дубли и черновик"),
            ("03    Склад", "Рабочая таблица на втором листе"),
            ("04    Порядок", "Строки перемешаны"),
            ("05    Валюты", "Когда нельзя сравнивать суммы"),
        ]
        if intro
        else [
            ("10 из 10", "Копии исходных файлов не изменились"),
            ("21 запись", "10 совпадений и 11 замечаний"),
            ("4 книги", "Сверены ключи, статусы и числа"),
            ("3 черновика", "Нет получателей и исходных строк"),
            ("1 отказ", "Не создано файлов с разными валютами"),
        ]
    )
    for j, (name, label) in enumerate(lines):
        y = 201 + j * 119
        draw.rounded_rectangle((40, y, 1082, y + 95), radius=15, fill="#1B253D")
        put(draw, (67, y + 28), name, 29, colors[j], True)
        put(draw, (387, y + 30), label, 23, WHITE)
    if intro:
        side(
            draw,
            "Пять случаев",
            "Клиент Windows",
            "Тест выбирает файлы и нажимает кнопки подтверждения. Ши́ро сопоставляет строки по ключу и пересчитывает результаты. В этой версии поля предложены по заголовкам.",
            LILAC,
        )
    else:
        side(
            draw,
            "По журналу Windows",
            seconds(report["totals"]["elapsed_ms"]),
            "Время пяти сеансов, включая запись 45 кадров. Воспроизведение замедлено. Все четыре книги и три черновика открыты и проверены повторно.",
            MINT,
        )
    return canvas


def play(folder, report):
    yield 0, summary(report, True), None, None, None
    offset = 3200
    for index, (name, (title, _)) in enumerate(LABELS.items(), 1):
        events = json.loads((folder / name / "route.json").read_bytes())["events"]
        for n, row in enumerate(events):
            if row["kind"] != "frame":
                continue
            stage = row["detail"]["stage"]
            chapter = seconds(row["ms"])
            canvas, d = panel(f"ДВЕ ВЫГРУЗКИ    /    {index:02} ИЗ 05", title, STRIP)
            y = 35 if stage == "overview" else 62
            end = {
                "overview": 501,
                "open": 388,
                "account": 513,
                "delimiters": 507,
                "parsed": 501,
                "ledger": 595,
                "tabs": 578,
                "table": 574,
                "accepted": 588,
                "comparison": 863,
                "created": 454,
                "draft": 686,
                "written": 467,
            }[stage]
            with Image.open(folder / name / row["detail"]["file"]) as src:
                transform = stamp(
                    canvas,
                    src.convert("RGB").crop((213, y, 1105, end)),
                    (40, 182, 1098, 815),
                )
            pos = when = None
            nxt = events[n + 1]
            if nxt["kind"] == "driver":
                x1 = nxt["detail"]["x"] - 213
                y1 = nxt["detail"]["y"] - y
                if not (0 <= x1 < 892 and 0 <= y1 < end - y):
                    raise ValueError((stage, x1, y1))
                pos = transform(x1, y1)
                when = offset + 2 * nxt["ms"]
            detail, note = caption(name, stage)
            side(
                d,
                "В сеансе   /   " + chapter,
                detail,
                note,
                AMBER
                if name == "blocked"
                else MINT
                if stage in ("written", "created", "comparison", "draft")
                else LILAC,
            )
            put(d, (1135, 763), "Сверху — время ролика", 19, MUTE)
            yield (
                offset + 2 * row["ms"],
                canvas,
                pos,
                when,
                SNAPSHOTS.get((name, stage)),
            )
            if (name, stage) in SNAPSHOTS:
                offset += 2000
            elif stage == "comparison":
                offset += 750
        offset += 2 * events[-1]["ms"] + 350
    yield offset, summary(report, False), None, None, "summary"


def movie(folder, prefix):
    report = verify(folder)
    if any(
        not row["transport"].startswith("Win32") for row in report["cases"].values()
    ):
        raise ValueError("Жду снимки Windows")
    last = (
        3200
        + 2 * report["totals"]["elapsed_ms"]
        + 350 * len(LABELS)
        + 2000 * len(SNAPSHOTS)
        + 750 * 2
    )
    render(
        prefix,
        last + 4000,
        play(folder, report),
        report["totals"]["frames"] + 1,
        set(SNAPSHOTS.values()) | {"summary"},
    )
    with ZipFile(prefix.with_suffix(".zip"), "x", ZIP_DEFLATED) as z:
        z.writestr(
            "Перед открытием.txt",
            "Вымышленные данные для пяти сценариев клиента. Исходные копии CSV и XLSX лежат в папках каждого опыта. Итоги в отдельной папке «Сверка Shiro». Черновики без получателей. Отправка не выполнялась.",
        )
        for i, (name, (title, _)) in enumerate(LABELS.items(), 1):
            root = folder / name
            for path in (
                Path(SOURCE[0]),
                Path(SOURCE[1]),
                Path(OUT) / BOOK,
                Path(OUT) / MESSAGE,
            ):
                if (root / path).is_file():
                    z.writestr(
                        f"{i:02} — {title}/{path.as_posix()}",
                        (root / path).read_bytes(),
                    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("prefix", type=Path)
    args = cli.parse_args()
    movie(args.folder, args.prefix)
