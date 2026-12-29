"""Покадровое воспроизведение полной учебной смены в исходном темпе."""

import argparse
import json
import math
import subprocess
from pathlib import Path

from PIL import Image, ImageDraw

from bench.office_counts_demo import panel, stamp
from bench.office_envelope_demo import ACTION, GUIDED, PHASE, seconds
from bench.office_mail_demo import AMBER, HEIGHT, LILAC, MINT, MUTE, WHITE, WIDTH, put
from bench.office_pacing import sample
from bench.office_portable_movie import frames
from bench.office_scope_demo import lines, mark

FPS = 25
STRIP = "Исходный темп   ·   Воспроизведение по снимкам Windows и меткам событий   ·   Учебные данные   ·   Без отправки"
SHORT = {
    "scan": "Чтение по снимку",
    "initial": "Выбраны 3 поля",
    "document": "Сводка из письма",
    "before": "Снять один флажок",
    "corrected": "Разрешить обучение",
    "learned": "Правка запомнена",
    "cleared": "Новый выбор",
    "suggested": "Жду подтверждения",
    "selected": "Оставлены 2 поля",
    "forgotten": "Правка удалена",
    "saved": "Книга сохранена",
    "draft": "Письмо без адресата",
    "finished": "Готово",
}


def side(draw, title, detail, note, color):
    put(draw, (1135, 266), title, 23, MUTE)
    if lines(draw, 1135, 335, detail, 408, 32, color) > 461:
        raise ValueError(detail)
    if lines(draw, 1135, 484, note, 401, 24, WHITE) > 789:
        raise ValueError(note)


def story(folder, timing):
    route = json.loads((folder / "route.json").read_bytes())
    ticket = route["events"][0]["detail"]
    stamps = ticket["steps_ms"]
    if len(stamps) != 48:
        raise ValueError("Нужна 48-шаговая запись")
    canvas, d = panel("ТЕМП 1×   /   ЗАПУСК", "Ши́ро сверяет таблицу из почты", STRIP)
    put(d, (41, 260), "01    Разобрать письма и восстановить вложение", 37, WHITE, True)
    put(d, (41, 370), "02    Найти опечатку и пересчитать итог", 37, WHITE, True)
    put(d, (41, 480), "03    Учесть правку и подготовить ответ", 37, WHITE, True)
    put(
        d,
        (41, 718),
        "Открывается отдельный профиль Edge. Личная почта не используется.",
        22,
        MUTE,
    )
    side(
        d,
        "Длительность",
        seconds(timing["total_ms"]),
        "Кольца отмечают точки по журналу. В клиенте согласия и правку имитирует тест.",
        MINT,
    )
    yield 0, canvas, None, None, "intro"
    for i, (_, path, row, _, _, _) in enumerate(frames(folder), 1):
        label = next(caption for end, caption in PHASE if i <= end)
        canvas, d = panel("ТЕМП 1×   /   EDGE", label, STRIP)
        with Image.open(path) as src:
            position = stamp(canvas, src.convert("RGB"), (40, 182, 1098, 814))
        kind = row["action"]
        point = position(row["x"], row["y"]) if kind in ("click", "scroll") else None
        if i == 49:
            side(
                d,
                "Все 10 проверок",
                "Черновик проверен",
                "Сверены книга и отчёт в письме.",
                MINT,
            )
            yield ticket["elapsed_ms"], canvas, None, None, "verified"
        else:
            note = "Предложение Ши́ро по снимку страницы. Ввод разрешает клиент."
            if i in (35, 36, 37, 38):
                note = "Стенд изменил последнюю цифру суммы. Ши́ро проверяет и исправляет ввод."
            side(d, f"Действие {i} из 48", ACTION[kind], note, AMBER)
            yield stamps[i - 1], canvas, point, stamps[i - 1], f"web{i}"
    start = ticket["elapsed_ms"] + ticket["handoff_ms"]
    seq = iter(GUIDED)
    for i, event in enumerate(route["events"]):
        if event["kind"] != "frame":
            continue
        info = event["detail"]
        stage, y, b, title, _, _ = next(seq)
        if stage != info["stage"]:
            raise ValueError("Нарушен порядок съёмки")
        canvas, d = panel("ТЕМП 1×   /   ОКНО WIN32", title, STRIP)
        with Image.open(folder / info["file"]) as src:
            left, right = (190, 940) if stage == "document" else (216, 1100)
            if stage == "draft":
                b = 705
            image = src.convert("RGB").crop((left, y, right, b))
            if stage == "draft":
                ImageDraw.Draw(image).rectangle(
                    (0, 622 - y, image.width, 650 - y), fill="#192236"
                )
            position = stamp(canvas, image, (40, 182, 1098, 814))
        follow = route["events"][i + 1]
        point = None
        at = None
        if follow["kind"] == "driver":
            click = follow["detail"]
            if not left <= click["x"] < right or not y <= click["y"] < b:
                raise ValueError("Щелчок вне просмотра")
            point = position(click["x"] - left, click["y"] - y)
            at = start + follow["ms"]
        side(
            d,
            "Сверка в клиенте",
            SHORT[stage],
            "Тест нажимает кнопки и даёт согласие. Ши́ро читает и выбирает подписанные поля.",
            LILAC,
        )
        yield start + event["ms"], canvas, point, at, stage


def playback(folder, prefix):
    info, timing = sample(folder)
    if (
        info["system"] != "Windows"
        or not info["browser"].startswith("Edg/")
        or timing["mode"] != "rapid"
    ):
        raise ValueError("Нужна быстрая запись Edge в Windows")
    render(
        prefix,
        timing["total_ms"],
        story(folder, timing),
        65,
        {"web9", "web36", "suggested", "draft"},
    )


def render(prefix, end, stream, expected, pictures):
    """Показать снимки по отметкам исходного журнала с точностью до кадра."""
    n = math.ceil(end * FPS / 1000)
    src = iter(stream)
    current = next(src)
    future = next(src)
    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-n",
        "-f",
        "rawvideo",
        "-pixel_format",
        "rgb24",
        "-video_size",
        f"{WIDTH}x{HEIGHT}",
        "-framerate",
        str(FPS),
        "-i",
        "pipe:0",
        "-an",
        "-threads",
        "1",
        "-filter_threads",
        "1",
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "16",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(prefix.with_suffix(".mp4")),
    ]
    total = 0
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
        for j in range(n):
            t = 1000 * j // FPS
            while future and t >= future[0]:
                current = future
                future = next(src, None)
                total += 1
            _, frame, point, click, key = current
            marked = point is not None and t >= click
            canvas = mark(frame, point, 21) if marked else frame.copy()
            draw = ImageDraw.Draw(canvas)
            put(draw, (1135, 185), seconds(t), 39, MINT, True)
            draw.line((40, 829, 1560, 829), fill="#334664", width=4)
            draw.line((40, 829, 40 + round(1520 * t / end), 829), fill=MINT, width=4)
            if key in pictures and (point is None or marked):
                p = prefix.with_name(prefix.name + "-" + key + ".png")
                if not p.exists():
                    with p.open("xb") as f:
                        canvas.save(f, "PNG")
            proc.stdin.write(canvas.tobytes())
        proc.stdin.close()
        if proc.wait(timeout=30) or total != expected:
            raise ValueError("Не удалось вывести всю запись")
    print(f"{total} снимков, {end} мс, {n} кадров")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("prefix", type=Path)
    args = cli.parse_args()
    playback(args.folder, args.prefix)
