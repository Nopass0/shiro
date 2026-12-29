"""Показать выбор действий в клиенте по проверенной записи Windows."""

import argparse
import hashlib
import json
from email import policy
from email.parser import BytesParser
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from PIL import Image

from bench.office_app_verify import verify
from bench.office_counts_demo import panel, stamp
from bench.office_envelope_demo import ACTION, seconds
from bench.office_mail_demo import AMBER, LILAC, MINT, MUTE, WHITE, put
from bench.office_portable_movie import frames
from bench.office_timed_demo import STRIP, render, side

STEPS = {
    1: (
        "Проверка сводки",
        "Открыть документ",
        "В начале отмечены три поля. По заданию нужно сверить документ и оставить два показателя.",
    ),
    2: (
        "Сводка из вложения",
        "Вернуться к таблице",
        "Сводка открыта. Вложение прочитано в клиенте, без запуска офисных приложений.",
    ),
    4: (
        "Выбор двух показателей",
        "Снять отметку «Объём»",
        "В задании нужны заказы и сумма. Точка на флажке найдена по подписи на снимке.",
    ),
    6: (
        "Сохранение копии",
        "Записать книгу",
        "Ши́ро проверила отметки. Книга содержит обработанный лист и сводку. Исходник остаётся без изменений.",
    ),
    7: (
        "Сохранённая книга проверена",
        "Подготовить ответ",
        "Требуется ещё и черновик. Ши́ро находит кнопку на новом снимке.",
    ),
    8: (
        "Ответ без получателя",
        "Сохранить письмо",
        "Вложение содержит сводку двух столбцов. Исходных строк в нём нет. Письмо остаётся на диске.",
    ),
    0: (
        "Проверка результата",
        "Завершить",
        "Книга и черновик записаны. Для завершения Ши́ро возвращает команду без точки нажатия.",
    ),
}
PICTURES = {"search", "correction", "selection", "draft"}


def story(folder, info):
    events = json.loads((folder / "route.json").read_bytes())["events"]
    ticket = events[0]["detail"]
    stamps = ticket["steps_ms"]
    canvas, d = panel(
        "ТЕМП 1×   /   ЗАДАНИЕ", "Ши́ро выбирает действия по снимкам", STRIP
    )
    put(d, (41, 260), "01    Найти письмо и восстановить вложение", 37, WHITE, True)
    put(d, (41, 370), "02    Сверить заказы и сумму с документом", 37, WHITE, True)
    put(d, (41, 480), "03    Сохранить книгу и черновик ответа", 37, WHITE, True)
    put(
        d, (41, 718), "Запускается отдельный профиль Edge для учебного сайта.", 22, MUTE
    )
    side(
        d,
        "Длительность",
        seconds(info["elapsed_ms"]),
        "Стенд запускает сеанс с заданной целью. После этого кнопки выбирает Ши́ро. Кольца отмечают точки по журналу.",
        MINT,
    )
    yield 0, canvas, None, None, None
    for i, (_, path, row, project, caption, _) in enumerate(frames(folder), 1):
        title = f"Почта, вложения и отчёт   /   «{project}»"
        canvas, d = panel("ТЕМП 1×   /   EDGE", title, STRIP)
        with Image.open(path) as src:
            position = stamp(canvas, src.convert("RGB"), (40, 182, 1098, 814))
        kind = row["action"]
        if kind == "stop":
            side(d, "Все 10 проверок", "Черновик проверен", caption, MINT)
            yield ticket["elapsed_ms"], canvas, None, None, None
            continue
        key = None
        if caption.startswith("Выбрано согласованное"):
            key = "search"
        if kind == "key":
            key = "correction"
        point = position(row["x"], row["y"]) if kind in ("click", "scroll") else None
        side(d, f"Действие {i} из {len(stamps)}", ACTION[kind], caption, AMBER)
        yield stamps[i - 1], canvas, point, stamps[i - 1], key
    start = ticket["elapsed_ms"] + ticket["handoff_ms"]
    count = 0
    for i, event in enumerate(events):
        if event["kind"] != "frame":
            continue
        key = None
        if event["detail"]["stage"] == "finished":
            title = "Готово   /   Книга и письмо на диске"
            number = "Исходник сохранён"
            action = "Итоги сверены"
            note = "В новом письме нет адресатов и нет исходных строк. Отправка не выполнялась."
        else:
            count += 1
            item = events[i - 1]["detail"]
            title, action, note = STEPS[item["action"]]
            number = f"Решение {count} из {info['observations']}"
            key = {4: "selection", 8: "draft"}.get(item["action"])
        canvas, d = panel("ТЕМП 1×   /   КЛИЕНТ SHIRO", title, STRIP)
        with Image.open(folder / event["detail"]["file"]) as src:
            # Журнал содержит всю область Win32. Показываем рабочую часть.
            image = src.convert("RGB").crop((216, 64, 1100, 765))
            stamp(canvas, image, (40, 182, 1098, 814))
        side(d, number, action, note, LILAC)
        yield start + event["ms"], canvas, None, None, key


def numbers(value):
    return format(value, ",").replace(",", " ")


def summary(prefix, info):
    source, browser = info["source"], info["browser"]
    canvas, d = panel(
        "ИТОГ   /   УЧЕБНЫЕ ДАННЫЕ",
        "Что проверено после последнего действия",
        "Локальный сайт в Edge   ·   Окно приложения в Windows   ·   Штатная панель в режиме практики   ·   Отправки нет",
    )
    put(d, (40, 213), "Edge", 24, MUTE, True)
    put(d, (449, 213), "Передача", 24, MUTE, True)
    put(d, (807, 213), "Клиент", 24, MUTE, True)
    put(d, (1179, 213), "Весь сеанс", 24, MINT, True)
    for x, value in (
        (40, browser["elapsed_ms"]),
        (449, browser["handoff_ms"]),
        (807, info["desktop_ms"]),
        (1179, info["elapsed_ms"]),
    ):
        put(d, (x, 271), seconds(value), 49, WHITE, True)
    d.line((40, 381, 1560, 381), fill="#334664", width=2)
    put(d, (40, 440), "Действий в Edge", 26, MUTE)
    put(d, (449, 440), "Решений в клиенте", 26, MUTE)
    put(d, (807, 440), "Заказов", 26, MUTE)
    put(d, (1179, 440), "Сумма", 26, MUTE)
    put(d, (40, 507), str(sum(browser["actions"].values())), 51, AMBER, True)
    put(d, (449, 507), str(info["observations"]), 51, LILAC, True)
    put(d, (807, 507), numbers(source["orders"]), 51, MINT, True)
    put(d, (1179, 507), numbers(source["rubles"]) + " ₽", 51, MINT, True)
    put(
        d,
        (40, 666),
        "Исходное письмо и вложения совпали с контрольными копиями.",
        32,
        WHITE,
        True,
    )
    put(
        d,
        (40, 745),
        "В ответе только итоги выбранных столбцов. Получателей нет.",
        29,
        WHITE,
    )
    with prefix.with_name(prefix.name + "-result.png").open("xb") as stream:
        canvas.save(stream, "PNG")


def package(folder, prefix, info):
    # Перечисляем разрешённые файлы явно. Полный архив CI не публикуем.
    msg = (folder / "Новый черновик.eml").read_bytes()
    parsed = BytesParser(policy=policy.default).parsebytes(msg)
    (item,) = parsed.iter_attachments()
    payloads = [
        (
            "Таблица.xlsx",
            info["source"]["book_sha256"],
            (folder / "Таблица.xlsx").read_bytes(),
        ),
        (
            "Новая книга.xlsx",
            info["result"]["book_sha256"],
            (folder / "Новая книга.xlsx").read_bytes(),
        ),
        ("Новый черновик.eml", info["result"]["eml_sha256"], msg),
        (
            "Сверка.xlsx",
            info["result"]["attachment_sha256"],
            item.get_payload(decode=True),
        ),
    ]
    if any(hashlib.sha256(blob).hexdigest() != digest for _, digest, blob in payloads):
        raise ValueError("Файлы изменились после проверки.")
    note = (
        "Учебные материалы Ши́ро. Все данные вымышлены.\n\n"
        "Таблица.xlsx — исходный лист из учебного письма.\n"
        "Новая книга.xlsx — обработанный лист и сводка по двум выбранным столбцам.\n"
        "Новый черновик.eml — результат без адресата. Отправка не выполнялась.\n"
        "Сверка.xlsx — та же сводка, которая вложена в черновик. Исходных строк нет.\n"
        "Проверка.json — длительность сеанса и контрольные суммы SHA-256.\n\n"
        "Съёмка по журналу Windows. Браузер работает с местным учебным сайтом. "
        "Тест задаёт цель и включает режим практики. Выбор кнопок после этого "
        "выполняется локально в приложении. Ответственность за открытие и передачу "
        "итогового файла остаётся у пользователя.\n"
    )
    with ZipFile(prefix.with_suffix(".zip"), "x", ZIP_DEFLATED) as z:
        z.writestr("Об этом опыте.txt", note.encode("utf-8-sig"))
        z.writestr("Проверка.json", json.dumps(info, ensure_ascii=False, indent=2))
        for name, _, blob in payloads:
            z.writestr(name, blob)


def playback(folder, prefix):
    info = verify(folder)
    if (
        info["browser"]["system"] != "Windows"
        or not info["browser"]["browser"].startswith("Edg/")
        or not info["transport"].startswith("Win32")
    ):
        raise ValueError("Нужен проверенный запуск практики в Windows с Edge.")
    count = info["browser"]["frames"] + info["visible_frames"]
    render(prefix, info["elapsed_ms"], story(folder, info), count, PICTURES)
    summary(prefix, info)
    package(folder, prefix, info)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("prefix", type=Path)
    args = cli.parse_args()
    playback(args.folder, args.prefix)
