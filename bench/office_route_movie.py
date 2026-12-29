"""Независимый повтор связного задания с передачей итогов по кадрам."""

from __future__ import annotations

import argparse
import csv
import io
import itertools
import json
import subprocess
import tempfile
import zipfile
from collections import Counter
from datetime import datetime
from email import policy
from email.parser import BytesParser
from pathlib import Path

import cv2
from PIL import Image, ImageDraw

from bench.office_calc import imported
from bench.office_calc_movie import (
    INK,
    LIGHT,
    RATE,
    SEA,
    H,
    W,
    draw_frame,
    encoding,
    font,
    replay,
)
from bench.office_portable import matches_book, read
from bench.office_route import Handoff, Relay, digest, interrupted_copy, require
from bench.office_web.artifacts import document, workbook
from bench.office_web.loop import FINISH
from bench.office_web.records import BOOK, REPORT
from bench.office_web.session import Session
from bench.office_web.verify import truth
from shira.calc_plan import COLUMNS, Planner
from shira.calc_view import NativePlanner


def verified(root):
    status = json.loads(read(root / "Проверка.json"))
    require(
        status["ok"]
        and len(status["base_checks"]) == 10
        and all(status["base_checks"].values())
        and len(status["checks"]) == 6
        and all(status["checks"].values()),
        "Нужна успешная запись.",
    )
    with tempfile.TemporaryDirectory(prefix="route-check-") as tmp:
        session = Session(Path(tmp), status["seed"], defer_review=True)
        _, rows = truth(session.case, session.files)
        case = session.case
    original = workbook(case.group, rows[1:-1])
    if status.get("transport") == "window":
        actual = source_book(root)
        require(
            digest(actual) == status["book_sha256"] and matches_book(actual, original),
            "Проверь исходную выгрузку браузера.",
        )
        for name in ("display.onnx", "calc_win.npz"):
            require(
                digest(Path("models", name).read_bytes())
                == status["model_sha256"][name],
                "Изменились веса зрительной модели.",
            )
    directory = root / "Calc"
    prepared = read(directory / "Исходный.xlsx")
    require(
        matches_book(prepared, interrupted_copy(original)), "Проверь учебную копию."
    )
    linked = read(directory / "Результат.xlsx")
    letter = read(root / "Проверенный ответ.eml")
    require(
        digest(letter) == status["draft_sha256"]
        and digest(linked) == status["calc_sha256"],
        "Проверь контрольные суммы черновика и XLSX.",
    )
    msg = BytesParser(policy=policy.default).parsebytes(letter)
    contents = list(msg.iter_attachments())
    fields = (case.heading, rows[1][0], rows[-1][3], True, True)
    expected = {
        f"{c}{i}": v
        for i, row in enumerate(rows, 1)
        for c, v in zip("ABCD", row, strict=True)
    }
    require(
        imported(linked) == expected
        and len(contents) == 2
        and {p.get_filename(): p.get_payload(decode=True) for p in contents}
        == {BOOK: linked, REPORT: document(case.group, rows[1:-1], fields)}
        and msg["To"] == case.last_approved().address
        and msg["Subject"] == "Re: " + case.last_approved().title
        and msg["In-Reply-To"] == case.last_approved().ref,
        "Не совпадают данные приложенной таблицы или отчёта.",
    )
    controls = json.loads(read(directory / "Действия.json"))
    require(
        controls["source_sha256"] == digest(prepared)
        and controls["output_sha256"] == digest(linked)
        and controls["corrections"] == status["calc_corrections"] == 1
        and controls["injected"]
        and not controls["reason"]
        and len(controls["commands"])
        == len(controls["decision_ms"])
        == status["calc_steps"],
        "Не та копия XLSX.",
    )
    handoff = Handoff(prepared, controls["scale"])
    planner = NativePlanner() if controls.get("transport") == "window" else Planner()
    controls.update(
        seed=case.seed,
        requested=handoff.requested,
        mode="route",
        saved_cells=len(expected),
        os=status["platform"].split("-")[0],
        rows=len(rows) - 2,
    )
    calc = replay(directory, planner, handoff, controls)
    reopen = cv2.imread(str(directory / "Повторное открытие.png"))
    plan = planner.page(reopen, COLUMNS)
    require(
        plan.observed == rows[-1][1:]
        and list(plan.observed) == status["observed"]
        and not plan.edits,
        "После открытия итоги изменились.",
    )
    actor = Relay()
    actions = read(root / "Браузер" / "actions.jsonl").splitlines()
    require(len(actions) == status["browser_frames"], "Неполный журнал.")
    timeline = []
    counts = Counter()
    transfers = 0
    for n, item in enumerate(actions, 1):
        action = json.loads(item)
        image = action.pop("image")
        require(image == f"{n:04}.png", "Некомплект снимков.")
        filename = root / "Браузер" / image
        if actor.waiting:
            require(
                n - 1 == status["after_browser_step"]
                and not any(k in actor.vars for k in ("amount", "answer")),
                "Проверь момент передачи.",
            )
            timeline.extend(("calc", controls, f, i) for i, f in enumerate(calc))
            timeline.append(
                ("reopen", controls, (reopen, {"action": "stop"}, None), len(calc) - 1)
            )
            actor.accept_totals(plan)
            transfers += 1
        event = actor(
            read(filename, 12 * 1024**2), case.brief + FINISH if n == 1 else None
        )
        require(event == action, f"Решение поменялось на кадре {n}.")
        if event["action"] != "stop":
            counts[event["action"]] += 1
        timeline.append(
            ("web", filename, event, (actor.notes[-1][0], actor.last_goal, n))
        )
    require(
        transfers == 1
        and dict(counts) == status["browser_actions"]
        and sum(counts.values()) + 1 == len(actions)
        and timeline[-1][2]["action"] == "stop"
        and actor.vars["answer"] == msg.get_body(("plain",)).get_content().strip(),
        "Не совпал текст ответа.",
    )
    if "frame_ms" in status:
        journal(status, len(timeline))
    return status, timeline


def journal(status, length):
    times = status["frame_ms"]
    decisions = status["browser_decision_ms"]
    require(
        len(times) == length
        and len(decisions) == status["browser_frames"]
        and all(0 < t <= status["wall_ms"] for t in times + decisions)
        and all(b > a for a, b in itertools.pairwise(times)),
        "Нарушена временная последовательность.",
    )
    return [(t - times[0]) / 1000 for t in times]


def source_book(root):
    books = list(root.glob("office-web-*/Итоги/Таблица.xlsx"))
    if (root / "Выгрузка.xlsx").exists():
        books.append(root / "Выгрузка.xlsx")
    require(len(books) == 1, "Нужна единственная выгруженная книга.")
    return read(books[0])


def frame_paths(root, timeline):
    for app, context, _, details in timeline:
        if app == "web":
            yield context.relative_to(root)
        elif app == "calc":
            yield Path(f"Calc/{details:02}.png")
        else:
            yield Path("Calc/Повторное открытие.png")


def zip_stamps(root, source, paths):
    """Оценка времени от первого снимка по исходному ZIP, шаг в две секунды."""
    with zipfile.ZipFile(source) as z:
        times = []
        for path in paths:
            item = z.getinfo(f"route/{path.as_posix()}")
            raw = read(root / path, 12 * 1024**2)
            require(
                item.file_size == len(raw) and z.read(item) == raw,
                "ZIP не соответствует просмотренным кадрам.",
            )
            times.append(datetime(*item.date_time))
    elapsed = [(t - times[0]).total_seconds() for t in times]
    require(
        elapsed == sorted(elapsed) and elapsed[-1] <= 244,
        "Нарушена временная последовательность.",
    )
    return elapsed


def mark(canvas, stamp, precise=False):
    """Отдельная полоса разметки. Изображение приложения не закрывается."""
    draw = ImageDraw.Draw(canvas)
    draw.rectangle((0, 829, W, H), fill=INK)
    text = "Темп изменён. Щелчки отмечены. Время решения без снимка и ввода."
    draw.text((32, 850), text, fill="white", font=font(20))
    mm, ss = divmod(round(stamp), 60)
    detail = "по журналу" if precise else "по ZIP, шаг 2 с"
    draw.text(
        (W - 32, 849),
        f"От первого снимка  {mm:02}:{ss:02}  ·  {detail}",
        fill="#ADDFD8",
        font=font(21, True),
        anchor="ra",
    )


def source_intervals(status):
    """Округляем абсолютные границы, без накопления ошибки отрезков."""
    first = status["frame_ms"][0]
    periods = [
        round((v - first) * RATE / 1000)
        for v in (*status["frame_ms"], status["wall_ms"])
    ]
    lengths = [b - a for a, b in itertools.pairwise(periods)]
    require(min(lengths) > 0, "Для точного повтора требуется большая частота кадров.")
    return lengths


def clock_frame(canvas, status, i, app, context, details, hold, stream):
    t = status["frame_ms"][i - 1]
    if app == "web":
        ms = status["browser_decision_ms"][details[2] - 1]
        message = f"Снимок Edge  ·  Решение за {ms:.1f} мс".replace(".", ",")
    elif app == "calc":
        ms = context["decision_ms"][details]
        message = f"Снимок Calc  ·  Решение за {ms:.1f} мс".replace(".", ",")
    else:
        message = "Прочитан повторно открытый файл"
    if hold > 2 * RATE:
        if app == "web" and i == status["after_browser_step"]:
            message = "Ожидание снимка Calc  ·  Открытие рабочей копии"
        elif app == "calc" and details + 1 == status["calc_steps"]:
            message = "Ожидание снимка Calc  ·  Сохранение и повторное открытие"
    total = status["wall_ms"]
    last = status["frame_ms"][i] if i < len(status["frame_ms"]) else total
    draw = ImageDraw.Draw(canvas)
    label = font(18)
    title = font(19, True)
    for n in range(hold):
        observed = t + (last - t) * n / hold
        draw.rectangle((0, 829, W, H), fill=INK)
        draw.text((38, 836), message, font=title, fill="white")
        draw.text(
            (38, 862),
            "Повтор по времени снимков  ·  Метки добавлены. До первого снимка "
            + f"{status['frame_ms'][0] / 1000:.2f} с.".replace(".", ",", 1),
            font=label,
            fill="#B4CEDF",
        )
        timing = f"Кадр {i}/{len(status['frame_ms'])}   ·   {observed / 1000:05.2f} / {total / 1000:05.2f} с"
        draw.text(
            (W - 35, 844),
            timing.replace(".", ","),
            font=font(23, True),
            anchor="ra",
            fill="#ADDFD8",
        )
        draw.rectangle((0, H - 6, round(W * observed / total), H), fill="#50D7C7")
        stream.write(canvas.tobytes())


def bundle(root, status, z, paths, stamps, precise):
    note = (
        "Ши́ро. Учебная смена в Edge и Calc. Все сведения вымышлены. Письмо не отправлялось.\n\n"
        "1. «Выгрузка.xlsx» — исходная сводная таблица из локальной страницы.\n"
        "2. В «Calc/Исходный.xlsx» стенд удалил два итога и изменил третий. "
        "При наборе первой суммы стенд специально заменил последнюю цифру.\n"
        "3. «Calc/Результат.xlsx» — книга, которую исправила и сохранила Ши́ро. "
        "Все итоги перечитаны после повторного открытия в Calc.\n"
        "4. «Проверенный ответ.eml» — скачанный черновик с этой книгой и отчётом. "
        "Для просмотра отчёта без почтового приложения есть копия вложения «Сводка.html».\n\n"
        "В папках «Браузер» и «Calc» лежат исходные снимки и журналы действий. "
        "В «Проверка.json» есть контрольные суммы, версии и результаты независимой проверки. "
        "Переход между программами выполнял стенд.\n"
    )
    if stamps is not None:
        note += "Время в таблице отсчитывается от первого снимка и получено из " + (
            "монотонного таймера опыта.\n"
            if precise
            else "меток ZIP с шагом две секунды. Приблизительные значения не измеряют время реакции.\n"
        )
        csv_text = io.StringIO()
        table = csv.writer(csv_text, delimiter=";")
        table.writerow(("Кадр", "Файл", "Секунды от первого снимка"))
        for i, (name, stamp) in enumerate(zip(paths, stamps, strict=True), 1):
            table.writerow((i, name.as_posix(), f"{stamp:.3f}".replace(".", ",")))
        z.writestr("Хронология.csv", csv_text.getvalue().encode("utf-8-sig"))
    note += f"Длительность всего опыта {status['wall_ms'] / 1000:.3f} с.\n".replace(
        ".", ",", 1
    )
    z.writestr("Прочти меня.txt", note.encode("utf-8-sig"))
    z.writestr("Выгрузка.xlsx", source_book(root))
    msg = BytesParser(policy=policy.default).parsebytes(
        read(root / "Проверенный ответ.eml")
    )
    (report,) = [
        p.get_payload(decode=True)
        for p in msg.iter_attachments()
        if p.get_filename() == REPORT
    ]
    z.writestr(REPORT, report)
    z.writestr("Браузер/actions.jsonl", read(root / "Браузер/actions.jsonl"))
    for name in paths:
        if name.name != "Повторное открытие.png":
            z.writestr(name.as_posix(), read(root / name, 12 * 1024**2))


def render_web(status, path, event, data):
    stage, goal, n = data
    label = {
        "click": "Щелчок",
        "type": "Ввод",
        "scroll": "Прокрутка",
        "stop": "Готово",
        "key": "Клавиши",
    }[event["action"]]
    hold = 4 if event["action"] == "scroll" else 6
    if n == 1:
        goal, hold = (
            "Найти нужное письмо, сверить книгу в Calc и подготовить локальный ответ.",
            25,
        )
    elif event["action"] == "type":
        goal = event["text"]
        if stage == 38:
            goal = "Ввожу ответ с тремя итогами, прочитанными в Calc."
        hold = 11
    elif event["action"] == "stop":
        goal, hold = (
            "Скачанный черновик содержит проверенную книгу Calc и отчёт. Письмо не отправлено.",
            30,
        )
    elif stage == 27 and event["action"] == "click":
        goal, hold = (
            "Книга сохранена. Стенд передаёт в Calc копию с двумя пропусками и неверным итогом.",
            28,
        )
    elif stage == 28:
        goal, hold = (
            "Возврат в браузер. Итоги из повторно открытой книги войдут в отчёт и письмо.",
            24,
        )
    elif stage == 39:
        goal, hold = (
            "В тексте ответа видны итоги из Calc. Выбираю книгу и отчёт для вложения.",
            22,
        )
    elif stage == 44:
        goal, hold = (
            "Скачиваю черновик. Проверяющий сверит все ячейки и содержимое двух вложений.",
            20,
        )
    elif stage in (10, 16, 20):
        hold = 13
    canvas = Image.new("RGB", (W, H), INK)
    draw = ImageDraw.Draw(canvas)
    origin = "Edge" if status["browser"].startswith("Edg/") else "Chromium"
    os_name = status["platform"].split("-")[0]
    with Image.open(path) as img:
        require(
            img.size == (status["width"], status["height"]), "Проверь размеры кадра."
        )
        k = min((W - 80) / img.width, (H - 180) / img.height)
        thumb = img.resize(
            (round(k * img.width), round(k * img.height)), Image.Resampling.LANCZOS
        )
        x0, y0 = (W - thumb.width) // 2, 70
        canvas.paste(thumb, (x0, y0))
    draw.text(
        (40, 14),
        f"ШИ́РО  /  {origin}   ·   Calc   ·   {origin}",
        fill="white",
        font=font(26, True),
    )
    draw.text(
        (W - 40, 15),
        f"{os_name}   ·   Учебная смена   ·   Кадр {n}/{status['browser_frames']}",
        fill="#ADDFD8",
        anchor="ra",
        font=font(23),
    )
    if "x" in event:
        x, y = x0 + round(event["x"] * k), y0 + round(event["y"] * k)
        color = "#ED521B" if label == "Щелчок" else "#2860C8"
        for r, stroke, line in [
            (16, INK, 6),
            (15, "white", 4),
            (13, color, 3),
            (4, "white", 4),
            (3, color, 3),
        ]:
            draw.ellipse((x - r, y - r, x + r, y + r), outline=stroke, width=line)
    require(
        draw.textlength(goal, font=font(24, True)) < W - 80,
        "Слишком длинная подпись для ролика.",
    )
    draw.text((40, 797), goal, font=font(24, True), fill=LIGHT)
    subtitle = f"{label}    ·    Повтор по снимкам с переменным темпом. Отметки щелчков добавлены для показа."
    draw.text((40, 852), subtitle, font=font(20), fill="#ADDFD8")
    return canvas, hold


def render(root, video, save, archive, source=None, source_clock=False):
    status, timeline = verified(root)
    paths = list(frame_paths(root, timeline))
    stamps = zip_stamps(root, source, paths) if source else None
    precise = "frame_ms" in status
    if precise:
        stamps = journal(status, len(timeline))
    if source_clock:
        require(precise, "Нужны монотонные отметки из журнала этого опыта.")
        durations = source_intervals(status)
    print(f"Подтверждено кадров {len(timeline)}", flush=True)
    if video is None:
        return
    require(
        not video.exists() and (archive is None or not archive.exists()),
        "Нужен новый путь.",
    )
    with subprocess.Popen(encoding(video), stdin=subprocess.PIPE) as proc:
        for i, (app, context, event, details) in enumerate(timeline, 1):
            if app == "web":
                canvas, hold = render_web(status, context, event, details)
            elif app == "reopen" and context.get("transport") == "window":
                from bench.office_calc_native_movie import draw_native

                canvas, hold = draw_native(
                    context, event, details, 1, 1, reopened=status["observed"]
                )
            else:
                canvas, hold = draw_frame(context, event, details, 1, 1)
                if app == "reopen":
                    draw = ImageDraw.Draw(canvas)
                    draw.rectangle((0, 705, W, 831), fill="white")
                    draw.text(
                        (48, 721),
                        "Повторное открытие XLSX",
                        font=font(29, True),
                        fill=SEA,
                    )
                    a, b, c = status["observed"]
                    draw.text(
                        (48, 773),
                        f"Снимок подтверждает итоги. Заказов — {a}. Объём — {b}. Сумма — {c} ₽.",
                        font=font(26),
                        fill=INK,
                    )
                    hold = 29
            if source_clock:
                clock_frame(
                    canvas,
                    status,
                    i,
                    app,
                    context,
                    details,
                    durations[i - 1],
                    proc.stdin,
                )
            elif stamps is not None:
                mark(canvas, stamps[i - 1], precise)
            if i in save:
                with video.with_name(f"{video.stem}-{i:02}.png").open("xb") as f:
                    canvas.save(f, format="PNG")
            if not source_clock:
                raw = canvas.tobytes()
                for _ in range(hold):
                    proc.stdin.write(raw)
        proc.stdin.close()
        require(proc.wait(timeout=60) == 0, "Ошибка кодирования повтора.")
    if archive is not None:
        with zipfile.ZipFile(archive, "x", compression=zipfile.ZIP_DEFLATED) as z:
            if status.get("transport") == "window":
                bundle(root, status, z, paths, stamps, precise)
            for name in (
                "Проверенный ответ.eml",
                "Проверка.json",
                "Calc/Действия.json",
                "Calc/Исходный.xlsx",
                "Calc/Результат.xlsx",
                "Calc/Повторное открытие.png",
            ):
                z.writestr(name, read(root / name))
        with zipfile.ZipFile(archive) as z:
            require(z.testzip() is None, "Ошибка архива примеров.")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--video", type=Path)
    p.add_argument("--save", nargs="*", type=int, default=[])
    p.add_argument("--archive", type=Path)
    p.add_argument(
        "--source-clock",
        action="store_true",
        help="Показывать в темпе исходных снимков с первого кадра",
    )
    p.add_argument(
        "--timestamps", type=Path, help="Исходный ZIP с временем записи снимков"
    )
    args = p.parse_args()
    render(
        args.root,
        args.video,
        args.save,
        args.archive,
        args.timestamps,
        args.source_clock,
    )


if __name__ == "__main__":
    main()
