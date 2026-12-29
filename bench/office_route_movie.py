"""Независимый повтор связного задания с передачей итогов по кадрам."""

from __future__ import annotations

import argparse
import json
import subprocess
import tempfile
import zipfile
from email import policy
from email.parser import BytesParser
from pathlib import Path

import cv2
from PIL import Image, ImageDraw

from bench.office_calc import imported
from bench.office_calc_movie import (
    INK,
    LIGHT,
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
    require(status["ok"] and all(status["checks"].values()), "Нужна успешная запись.")
    with tempfile.TemporaryDirectory(prefix="route-check-") as tmp:
        session = Session(Path(tmp), status["seed"], defer_review=True)
        _, rows = truth(session.case, session.files)
        case = session.case
    original = workbook(case.group, rows[1:-1])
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
        and msg["In-Reply-To"] == case.last_approved().ref,
        "Не совпадают данные приложенной таблицы или отчёта.",
    )
    controls = json.loads(read(directory / "Действия.json"))
    require(
        controls["source_sha256"] == digest(prepared)
        and controls["output_sha256"] == digest(linked),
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
        plan.observed == rows[-1][1:] and not plan.edits,
        "После открытия итоги изменились.",
    )
    actor = Relay()
    actions = read(root / "Браузер" / "actions.jsonl").splitlines()
    require(len(actions) == status["browser_frames"], "Неполный журнал.")
    timeline = []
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
        timeline.append(
            ("web", filename, event, (actor.notes[-1][0], actor.last_goal, n))
        )
    require(
        transfers == 1
        and actor.vars["answer"] == msg.get_body(("plain",)).get_content().strip(),
        "Не совпал текст ответа.",
    )
    return status, timeline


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
    draw.text((40, 803), goal, font=font(24, True), fill=LIGHT)
    subtitle = f"{label}    ·    Повтор по снимкам с переменным темпом. Отметки щелчков добавлены для показа."
    draw.text((40, 852), subtitle, font=font(20), fill="#ADDFD8")
    return canvas, hold


def render(root, video, save, archive):
    status, timeline = verified(root)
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
            if i in save:
                with video.with_name(f"{video.stem}-{i:02}.png").open("xb") as f:
                    canvas.save(f, format="PNG")
            raw = canvas.tobytes()
            for _ in range(hold):
                proc.stdin.write(raw)
        proc.stdin.close()
        require(proc.wait(timeout=60) == 0, "Ошибка кодирования повтора.")
    if archive is not None:
        with zipfile.ZipFile(archive, "x", compression=zipfile.ZIP_DEFLATED) as z:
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
    args = p.parse_args()
    render(args.root, args.video, args.save, args.archive)


if __name__ == "__main__":
    main()
