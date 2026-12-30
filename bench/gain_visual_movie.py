"""Recreate paired blind slalom runs and check their full telemetry before publishing."""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import tempfile
from contextlib import ExitStack
from itertools import groupby
from pathlib import Path

from PIL import Image, ImageDraw

from bench.gain_movie import BG, DEAD, FG, GOLD, GRID, MINT, MUTED, PANEL, RED, font
from bench.gain_visual_report import (
    GROUP,
    METHODS,
    WEIGHTS,
    assess,
    digest,
    prefix,
    rows,
)

WIDTH, HEIGHT = 1344, 840
NAMES = {
    "Raw": "Обычный прыжок",
    "Fixed": "Пауза 100 мс",
    "Fixed3": "Пауза 150 мс",
    "Time": "Прогноз по кадрам",
    "Visual": "Прогноз с проверкой риска",
    "Echo": "С обратной связью от клавиш",
}
ORDERS = (
    "Держи исходный цвет",
    "Чередуй цвета",
    "Держи текущий цвет",
    "Смени цвет после ворот",
)
PIXELS = 384 * 216 * 3


def tracks(log, key, methods, cutoff):
    selected = {}
    for k, packet in groupby(
        rows(log), lambda r: tuple(r[f] for f in (*GROUP, "method"))
    ):
        if k[:-1] == key and k[-1] in methods:
            if k[-1] in selected:
                raise ValueError("Repeated run")
            seq = list(packet)
            assess(seq, cutoff)
            selected[k[-1]] = seq
    if set(selected) != set(methods):
        raise ValueError("Selected routes not present")
    a, b = (selected[m] for m in methods)
    prefix(a, b)
    return [a, b]


def label_text(value):
    return str(value).replace(".", ",")


def hud(pair, last):
    """Draw the simulator instruments from logged decisions, not ground truth geometry."""
    tick = max(r["tick"] for r in last)
    top = pair[0][0]
    start, end, loss = top["start"], top["end"], top["loss"]
    length = max(map(len, pair))
    active = start <= tick < end and loss > 0
    command = next(
        (
            row["order"]
            for row in reversed(max(pair, key=len)[: tick + 1])
            if row["order"]
        ),
        0,
    )
    canvas = Image.new("RGB", (WIDTH, HEIGHT), BG)
    draw = ImageDraw.Draw(canvas)

    def put(x, y, text, size=17, color=FG, emph=False, anchor="lm"):
        draw.text((x, y), text, fill=color, font=font(size, emph), anchor=anchor)

    put(32, 39, "ШИ́РО", 28, MINT, True)
    put(
        150,
        39,
        "Слалом   /   Если пропал бег" if loss else "Слалом   /   Бег без перебоев",
        28,
        FG,
        True,
    )
    put(
        1312,
        39,
        f"Трасса {top['seed']}   ·   Ввод +{top['lag'] * 50} мс   ·   1×",
        17,
        MUTED,
        anchor="rm",
    )
    draw.line((32, 75, 1312, 75), GRID)
    put(32, 104, ORDERS[command], 19, FG, True)
    if active:
        center = "Бег отключён" if loss == 3 else f"Бег недоступен в {loss} из 3 тактов"
    elif loss and tick >= end:
        center = "Бег восстановлен"
    else:
        center = "Бег доступен"
    put(672, 104, center, 20, GOLD if active else MINT, True, "mm")
    gain = top["gain"] if tick >= top["shift"] else 1
    put(
        1312,
        104,
        label_text(f"Чувствительность ×{gain:g}   ·   {(tick + 1) * 0.05:05.2f} с"),
        18,
        MUTED,
        anchor="rm",
    )

    for side, (seq, row) in enumerate(zip(pair, last, strict=True)):
        x = 32 + side * 652
        i = row["tick"]
        done = row["state"] != "Running"
        failure = row["state"] in DEAD or row["faults"] > 0
        color = RED if failure else MINT if side or done else FG
        draw.rounded_rectangle((x, 137, x + 628, 729), 16, fill=PANEL)
        put(x + 16, 165, NAMES[row["method"]], 21, color, True)
        put(x + 611, 165, f"Ворота  {row['done']} / 6", 18, FG, True, "rm")
        # The game RGB surface is composed here by the video renderer.
        put(x + 16, 552, "Цель", 15, MUTED)
        target = GOLD if row["goal"] else MINT
        draw.ellipse((x + 60, 546, x + 72, 558), fill=target)
        put(x + 80, 552, "Янтарные" if row["goal"] else "Бирюзовые", 15, target, True)
        if done:
            status = DEAD.get(
                row["state"], "Финиш с касанием" if failure else "Чистый финиш"
            )
        else:
            status = "Новый кадр" if row["fresh"] else "По памяти"
        put(x + 611, 552, status, 16, color if done else MUTED, done, "rm")
        dx = x + 16
        for bit, name, width in (
            (1, "W", 42),
            (4, "A", 42),
            (2, "S", 42),
            (8, "D", 42),
            (32, "Бег", 68),
            (16, "Прыжок", 116),
        ):
            off = bit == 32 and not row["mask"] & bit and row["raw"] & bit
            lit = row["mask"] & bit
            dim = GOLD if off else GRID
            draw.rounded_rectangle(
                (dx, 578, dx + width, 616),
                7,
                fill=MINT if lit else BG,
                outline=MINT if lit else dim,
            )
            put(
                dx + width // 2,
                596,
                name,
                17,
                BG if lit else GOLD if off else MUTED,
                True,
                "mm",
            )
            if off:
                draw.line((dx + 10, 607, dx + width - 10, 587), GOLD, 2)
            dx += width + 8
        put(
            x + 611, 597, label_text(f"Поворот  {row['yaw']:+.1f}°"), 17, FG, True, "rm"
        )

        recent = next((r for r in reversed(seq[: i + 1]) if r["wait"] >= 0), None)
        if recent is not None:
            text = (
                "Прыжок без паузы"
                if not recent["wait"]
                else f"Пауза перед прыжком  {recent['wait'] * 50} мс"
            )
            if recent["eta"] >= 0:
                text += label_text(
                    f"     ·     Оценка при запросе  {recent['eta'] * 0.05:.2f} с"
                )
        else:
            text = "Пилот ещё не запрашивал прыжок"
        put(x + 16, 651, text, 17, FG, False)
        put(
            x + 16,
            697,
            f"Прыжки  {row['jumps']}     ·     Касания  {row['faults']}",
            17,
            RED if row["faults"] else MUTED,
        )
        put(x + 611, 697, label_text(f"{(i + 1) * 0.05:.2f} с"), 16, MUTED, False, "rm")

    def progress(at):
        return 32 + round(1280 * min(at, length) / length)

    draw.rounded_rectangle((32, 754, 1312, 766), 5, fill=GRID)
    if loss:
        draw.rounded_rectangle((progress(start), 754, progress(end), 766), 5, fill=GOLD)
    dx = progress(tick + 1)
    draw.line((dx, 747, dx, 773), FG, 4)
    put(32, 801, "20 тактов/с симуляции   ·   Кнопки после обработки средой", 17, MUTED)
    put(
        1312,
        801,
        "Оранжевый участок — сбой бега" if loss else "Бег доступен всю трассу",
        17,
        GOLD if loss else MUTED,
        False,
        "rm",
    )
    return canvas


def encode(binary, source, report, output, key, methods, working, weights=WEIGHTS):
    data = json.loads(report.read_bytes())
    if data["trials_sha256"] != digest(source):
        raise ValueError("Mismatched trial log")
    pair = tracks(source, key, methods, data["cutoff_pct"] / 100.0)
    output = output.resolve()
    if output.exists():
        raise FileExistsError(output)
    target = working / "movie.mp4"
    # The upper part of the raw stream is the instrumentation. The two
    # unaltered simulator surfaces occupy adjacent cells in a separate strip.
    filters = (
        "[0:v]split=3[base][l][r];"
        f"[base]crop={WIDTH}:{HEIGHT}:0:0[background];"
        f"[l]crop=384:216:0:{HEIGHT},scale=600:338:flags=neighbor[left];"
        f"[r]crop=384:216:384:{HEIGHT},scale=600:338:flags=neighbor[right];"
        "[background][left]overlay=46:188[partial];"
        "[partial][right]overlay=698:188,format=yuv420p"
    )
    args = [
        "ffmpeg",
        "-v",
        "error",
        "-filter_complex_threads",
        "1",
        "-threads",
        "1",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{WIDTH}x{HEIGHT + 216}",
        "-framerate",
        "20",
        "-i",
        "pipe:0",
        "-filter_complex",
        filters,
        "-an",
        "-c:v",
        "libx264",
        "-threads",
        "1",
        "-preset",
        "veryfast",
        "-crf",
        "16",
        "-movflags",
        "+faststart",
        str(target),
    ]
    seed, init, lag, loss = key
    with ExitStack() as stack:
        workers = []
        for method in methods:
            command = [
                str(binary.resolve()),
                str(weights),
                str(data["cutoff_pct"]),
                str(seed),
                "1",
                str(working / f"{method}.csv"),
                str(init),
                str(lag),
                str(loss),
                method,
            ]
            workers.append(
                stack.enter_context(subprocess.Popen(command, stdout=subprocess.PIPE))
            )
        film = stack.enter_context(subprocess.Popen(args, stdin=subprocess.PIPE))
        frame = [None, None]
        for tick in range(max(map(len, pair))):
            last = []
            for k, seq in enumerate(pair):
                if tick < len(seq):
                    pixel = workers[k].stdout.read(PIXELS)
                    if len(pixel) != PIXELS:
                        raise ValueError("No RGB frame")
                    if not seq[tick]["fresh"] and pixel != frame[k]:
                        raise ValueError("Invented intermediate camera image")
                    frame[k] = pixel
                last.append(seq[min(tick, len(seq) - 1)])
            film.stdin.write(hud(pair, last).tobytes())
            strip = bytearray(WIDTH * 216 * 3)
            for side, buf in enumerate(frame):
                for i in range(216):
                    x = (i * WIDTH + 384 * side) * 3
                    strip[x : x + 1152] = buf[i * 1152 : i * 1152 + 1152]
            film.stdin.write(strip)
        film.stdin.close()
        for index, child in enumerate(workers):
            if child.stdout.read(1) or child.wait(timeout=15):
                raise ValueError("Unexpected frame count or replay failure")
            if list(rows(working / f"{methods[index]}.csv")) != pair[index]:
                raise ValueError("Frame actions do not match logged trial")
        if film.wait(timeout=120):
            raise RuntimeError("Video encoding failed")
    with target.open("rb") as src, output.open("xb") as dst:
        shutil.copyfileobj(src, dst)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("binary", type=Path)
    p.add_argument("log", type=Path)
    p.add_argument("report", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("seed", type=int)
    p.add_argument("initial", type=int, choices=[0, 1])
    p.add_argument("lag", type=int, choices=[0, 2])
    p.add_argument("loss", type=int, choices=range(4))
    p.add_argument("--methods", choices=METHODS, nargs=2, default=("Raw", "Time"))
    a = p.parse_args()
    if len(set(a.methods)) != 2:
        p.error("supply two different controllers")
    with tempfile.TemporaryDirectory() as tmp:
        encode(
            a.binary,
            a.log,
            a.report,
            a.output,
            (a.seed, a.initial, a.lag, a.loss),
            a.methods,
            Path(tmp),
        )


if __name__ == "__main__":
    main()
