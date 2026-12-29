"""Показать четыре разные цели по проверенным снимкам учебного окна Windows."""

import argparse
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from PIL import Image

from bench.office_counts_demo import panel, stamp
from bench.office_envelope_demo import seconds
from bench.office_goals_verify import verify
from bench.office_mail_demo import LILAC, MINT, MUTE, WHITE, put
from bench.office_timed_demo import render, side

PROFILES = {
    8: (
        "Только заказы",
        "Сначала прочитать документ. Сохранить итог по заказам и подготовить черновик.",
        "orders",
        6,
    ),
    20: (
        "Только объём",
        "Теперь нужен объём. Ши́ро меняет набор флажков и сохраняет другое поле в ответе.",
        "volume",
        6,
    ),
    14: (
        "Заказы и сумма",
        "Прочитать документ и сохранить книгу без черновика. Этой пары полей в обучении не было.",
        "book",
        0,
    ),
    21: (
        "Заказы и сумма",
        "Та же пара полей. Задача изменилась. Пропустить чтение документа, подготовить черновик.",
        "draft",
        8,
    ),
}
ACTIONS = {
    1: "Открыть сводку",
    2: "Вернуться к таблице",
    3: "Снять отметку «Заказов»",
    4: "Снять отметку «Объём»",
    5: "Снять отметку «Сумма»",
    6: "Сохранить книгу",
    7: "Подготовить письмо",
    8: "Сохранить черновик",
    0: "Завершить работу",
}
STRIP = "Снимки окна Windows по журналу  ·  Темп ½×  ·  Счётчик показывает время ролика  ·  Учебные письма  ·  Без отправки"


def numbers(report, final):
    s = report["totals"]
    title = (
        "Что получилось на 28 заданиях"
        if final
        else "Одна модель, четыре разных решения"
    )
    canvas, draw = panel("ЦЕЛИ И ДЕЙСТВИЯ", title, STRIP)
    if final:
        lines = [
            ("28 из 28", "Книги прошли независимую проверку"),
            ("14 из 28", "Книга и письмо без получателей"),
            ("4 из 4", "Новая пара полей в разных сценариях"),
            ("120 кликов", "Ещё 28 решений завершили сеансы"),
        ]
        side(
            draw,
            "Медианы по журналу",
            seconds(round(s["median_choice_to_file_ms"])).replace(".", ",")
            + " на задание",
            "Включены выбор цели, ввод и проверка файлов. Чтение кадра заняло 57 мс, выбор действия по признакам — 125 мкс. Это один навык в одном окне.",
            MINT,
        )
    else:
        lines = [
            ("01    Заказы", "Прочитать документ и ответить"),
            ("02    Объём", "Выбрать другой показатель"),
            ("03    Два поля", "Сохранить только книгу"),
            ("04    Два поля", "Добавить черновик без чтения"),
        ]
        side(
            draw,
            "Как устроен опыт",
            "Цель задаёт тест",
            "Затем Ши́ро читает снимки своего окна и выбирает действия. Кольцо показывает точку нажатия. Каждое задание начинается с нового письма.",
            LILAC,
        )
    for i, (label, detail) in enumerate(lines):
        y = 206 + i * 151
        draw.rounded_rectangle((40, y, 1084, y + 116), radius=16, fill="#1b253d")
        put(draw, (69, y + 35), label, 30, [MINT, MINT, LILAC, LILAC][i], True)
        put(draw, (401, y + 40), detail, 23, WHITE)
    return canvas


def scenes(folder, report):
    yield 0, numbers(report, False), None
    offset = 2500
    for ix, (slot, (title, prompt, key, highlight)) in enumerate(PROFILES.items(), 1):
        record = report["cases"][slot]
        directory = folder / f"{slot:02}"
        rows = json.loads((directory / "route.json").read_bytes())["events"]
        expected = record["actions"]
        step = 0
        for i, event in enumerate(rows):
            if event["kind"] != "frame":
                continue
            stage = event["detail"]["stage"]
            photo = None
            color = MINT if ix < 3 else LILAC
            if stage == "choice":
                label = "Выбор цели"
                detail = "Настройки задания"
            elif stage == "finished":
                label = "Файлы проверены"
                detail = "Книга и черновик" if record["goal"][2] else "Только книга"
                color = MINT
            else:
                action = rows[i - 1]["detail"]["action"]
                if action != expected[step]:
                    raise ValueError("Журнал изменился")
                step += 1
                label = f"Шаг {step} из {len(expected)}"
                detail = ACTIONS[action]
                if action == highlight:
                    photo = key
            label += f"    /    {seconds(event['ms'])}"
            result = "книга и черновик" if record["goal"][2] else "только книга"
            canvas, draw = panel(
                f"ЦЕЛЬ {ix:02} ИЗ 04    •    УЧЕБНОЕ ПИСЬМО {slot:02}",
                title + "   ·   " + result,
                STRIP,
            )
            with Image.open(directory / event["detail"]["file"]) as shot:
                stamp(
                    canvas,
                    shot.convert("RGB").crop((216, 58, 1088, 709)),
                    (40, 182, 1098, 814),
                )
            side(draw, label, detail, prompt, color)
            put(draw, (1135, 759), "Время шага на исходной шкале", 19, MUTE)
            yield offset + 2 * event["ms"], canvas, photo
        offset += 2 * rows[-1]["ms"] + 700
    yield offset, numbers(report, True), "result"


def movie(folder, prefix):
    report = verify(folder, 1287135431)
    ends = [report["cases"][i]["choice_to_file_ms"] for i in PROFILES]
    for i in PROFILES:
        if not report["cases"][i]["transport"].startswith("Win32"):
            raise ValueError("Нужна запись Windows")
    if report["totals"]["presses"] != 120:
        raise ValueError("Другая серия действий")
    stream = ((ms, image, None, None, key) for ms, image, key in scenes(folder, report))
    expected = sum(len(report["cases"][i]["actions"]) + 2 for i in PROFILES) + 1
    keys = {p[2] for p in PROFILES.values()} | {"result"}
    render(prefix, 5500 + 2 * sum(ends) + 700 * len(ends), stream, expected, keys)
    with ZipFile(prefix.with_suffix(".zip"), "x", ZIP_DEFLATED) as z:
        z.writestr(
            "Об опыте.txt",
            "Учебные данные. Четыре результата из 28 проверенных заданий. Входные письма в архив не включены. В черновиках нет получателей. Отправка не выполнялась.",
        )
        for i in PROFILES:
            case = report["cases"][i]
            name = f"{i:02} — {PROFILES[i][0]}"
            files = ["Новая книга.xlsx"]
            if case["goal"][2]:
                files.append("Новый черновик.eml")
            for file in files:
                z.writestr(f"{name}/{file}", (folder / f"{i:02}" / file).read_bytes())


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("prefix", type=Path)
    args = cli.parse_args()
    movie(args.folder, args.prefix)
