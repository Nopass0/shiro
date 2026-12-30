"""Reproduce closed-loop motion traces before illustrating any motor decisions."""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image

from bench import motion_course as course
from bench import motion_still_course as experiment
from bench.motion_fresh_demo import (
    CARD,
    FORE,
    GOLD,
    PALE,
    ROSE,
    SEA,
    SKY,
    SOFT,
    Page,
    number,
)

SEED = 71505
MODES = ("20", "mixed", "5", "frozen")
DATA = np.dtype(
    [
        ("tick", ">i4"),
        ("scheduled", "?"),
        ("x", ">f8"),
        ("height", ">f8"),
        ("z", ">f8"),
        ("pitch", ">f4"),
        ("yaw", ">f4"),
        ("gates", ">i4"),
        ("contact", "?"),
        ("rgb", "u1", (72, 128, 3)),
        ("keys", ">i4"),
        ("tilt", ">f4"),
        ("turn", ">f4"),
        ("active", "?"),
    ]
)
SUBTITLES = {
    "20": (
        "20 кадров в секунду",
        "Счётчик, указатель и снег меняются вместе со сценой.",
    ),
    "mixed": (
        "Переменная частота",
        "В паузах меняется только интерфейс. Справа Ши́ро отпускает клавиши.",
    ),
    "5": (
        "5 кадров в секунду",
        "Пропуск повторов замедляет игрока. Время на прохождение ограничено 8 секундами.",
    ),
    "frozen": (
        "Остановка видеопотока",
        "На 57-м такте мир застывает на полсекунды. Физика и интерфейс продолжают работать.",
    ),
}


def record(sdk, scratch, dest):
    with TemporaryDirectory(dir=scratch) as d:
        temp = Path(d)
        cp = experiment.compile_at(temp, sdk)
        for stream in MODES:
            folder = dest / stream
            folder.mkdir(parents=True)
            course.invoke(
                temp,
                cp,
                "StillCourse",
                experiment.WEIGHTS.resolve(),
                folder.resolve(),
                SEED,
                1,
                4,
                stream,
                egl=True,
            )


def read(tapes, maps):
    if experiment.lock() != json.loads(experiment.LOCK.read_bytes()):
        raise ValueError("trial lock")
    report = json.loads(experiment.FINAL.read_bytes())
    origin = maps / "ordinary" / "runs.csv"
    if course.sha(origin) != report["ordinary"]["trace_sha256"]:
        raise ValueError("original CSV")
    with origin.open(encoding="ascii") as file:
        runs = [
            row
            for row in csv.DictReader(file)
            if row["overlay"] == "together"
            and int(row["seed"]) == SEED
            and row["stream"] in MODES
        ]
    if len(runs) != len(MODES) * 3:
        raise ValueError("missing accepted trial")
    cases = {}
    evidence = []
    for stream in MODES:
        folder = tapes / stream
        with (folder / "runs.csv").open(encoding="ascii") as file:
            replay = list(csv.DictReader(file))
        if len(replay) != 3:
            raise ValueError("missing controller")
        case = {}
        for row in replay:
            if row not in runs or row["stream"] != stream:
                raise ValueError("trajectory changed")
            method = row["policy"]
            name = folder / (method + ".bin")
            data = np.memmap(name, dtype=DATA, mode="r")
            if len(data) != int(row["ticks"]) or not np.array_equal(
                data["tick"], np.arange(1, len(data) + 1)
            ):
                raise ValueError("tick count")
            if int(row["held"]) != (~data["scheduled"]).sum():
                raise ValueError("schedule")
            moved = (data["keys"] != 0) | (data["tilt"] != 0) | (data["turn"] != 0)
            old = moved & ~data["scheduled"]
            if old.sum() != int(row["held_motion"]) or (moved & ~data["active"]).any():
                raise ValueError("unexpected motion")
            if not np.allclose(
                np.diff(data["yaw"]), data["turn"][:-1], rtol=0, atol=0.00001
            ):
                raise ValueError("camera is detached")
            if np.any((~data["active"][:-1]) & data["active"][1:]):
                raise ValueError("reactivation")
            case[method] = (data, row)
            evidence.append({"row": row, "sha256": course.sha(name)})
        if set(case) != set(experiment.POLICIES):
            raise ValueError("duplicate controller")
        cases[stream] = case
    return cases, evidence


def display(p, x, case, i, name):
    frames, row = case
    n = min(i, len(frames) - 1)
    d = frames[n]
    done = i >= len(frames)
    p.box(x, 147, 704, 559, CARD)
    p.txt(x + 23, 179, name, 22, FORE, True, limit=485)
    moving = d["keys"] or d["turn"] or d["tilt"]
    if done:
        state, color = "Архивный кадр", SOFT
    elif not d["active"]:
        state, color = "Отключена", SEA
    elif not d["scheduled"] and moving:
        state, color = "Ввод на повторе", ROSE
    elif not d["scheduled"]:
        state, color = "Клавиши отпущены", SEA
    else:
        state, color = "Новый кадр", SKY
    p.txt(x + 679, 179, state, 19, color, True, "rm", 228)
    rgb = Image.fromarray(d["rgb"]).resize((640, 360), Image.Resampling.NEAREST)
    p.im.paste(rgb, (x + 32, 210))
    bits = 0 if done else int(d["keys"])
    for title, bit, left, width in (
        ("W", 1, 31, 56),
        ("A", 4, 96, 56),
        ("S", 2, 161, 56),
        ("D", 8, 226, 56),
        ("Бег", 32, 291, 75),
        ("Прыжок", 16, 375, 129),
    ):
        p.key(x + left, 586, title, bits & bit, width)
    p.txt(x + 677, 599, "Поворот", 16, PALE, True, "rm")
    p.txt(
        x + 677, 624, "—" if done else number(d["turn"], 2) + "°", 23, FORE, True, "rm"
    )
    history = frames[: n + 1]
    changed = (history["keys"] != 0) | (history["turn"] != 0) | (history["tilt"] != 0)
    bad = int((~history["scheduled"] & changed).sum())
    seen = int((~history["scheduled"]).sum())
    count = int(row["gates"]) if done or i == len(frames) - 1 else int(d["gates"])
    p.txt(x + 32, 673, f"Ворота   {count} / 3", 20, SEA if count == 3 else PALE, True)
    p.txt(
        x + 677,
        673,
        f"Ввод на старой сцене   {bad} / {seen}",
        20,
        ROSE if bad else PALE,
        True,
        "rm",
    )
    if done:
        p.box(x + 175, 344, 355, 84, "#132435")
        t = int(row["finish"])
        p.txt(
            x + 352,
            386,
            "Финиш за " + number(t / 20, 2) + " с" if t else "Заезд завершён",
            26,
            SEA if t else PALE,
            True,
            "mm",
        )


def frame(case, stream, index, summary=False):
    p = Page()
    heading, subtitle = SUBTITLES[stream]
    p.txt(47, 43, "ШИ́РО   /   УЧЕБНАЯ 3D-ТРАССА", 24, SEA, True)
    p.txt(
        1492,
        43,
        "ВОСПРОИЗВЕДЕНИЕ   ×1" if not summary else "ИТОГ   /   КАДР ОСТАНОВЛЕН",
        19,
        PALE,
        True,
        "rm",
    )
    p.txt(47, 101, heading, 29, FORE, True)
    p.txt(1492, 103, subtitle, 20, PALE, False, "rm", 970)
    display(p, 46, case["exact"], index, "Точное сравнение RGB")
    display(p, 786, case["fleck"], index, "Сеть Fleck")
    a = case["exact"][1]
    b = case["fleck"][1]
    messages = {
        "20": "Обе версии прошли все ворота за "
        + number(int(b["finish"]) / 20, 2)
        + " с.",
        "mixed": f"Сеть дошла до финиша, пропустив {b['held']} повторов. Слева на повторах было {a['held_motion']} действий.",
        "5": "Справа Ши́ро прошла двое ворот из трёх. Слева игрок двигался по старой картинке.",
        "frozen": "Сеть остановила ввод сразу. На четвёртом повторе отключилась и сама не возобновила движение.",
    }
    if summary:
        p.txt(45, 763, messages[stream], 23, FORE, True, limit=1448)
    else:
        item = case["fleck"][0][index]
        status = "Свежая сцена" if item["scheduled"] else "Повтор сцены"
        if stream == "frozen" and index >= 66:
            status = "Картинка вернулась"
        p.txt(46, 755, status, 22, SKY if item["scheduled"] else GOLD, True)
        p.txt(
            1491,
            755,
            "Такт " + str(index + 1) + "    ·    " + number((index + 1) / 20, 2) + " с",
            23,
            FORE,
            True,
            "rm",
        )
        count = len(case["fleck"][0])
        left = 350
        right = 1185
        for n in range(count):
            x = left + (right - left) * n // count
            r = left + (right - left) * (n + 1) // count
            c = SOFT if n <= index else "#2b4254"
            if n <= index and not case["fleck"][0][n]["scheduled"]:
                c = GOLD
            if n == index:
                c = FORE
            p.box(x, 747, r - x - 1, 17, c, 1)
    p.txt(
        45,
        820,
        "Обе камеры показывают фактический вход сети 128 × 72. Физика каждого игрока зависит от его ввода.",
        20,
        SOFT,
    )
    p.txt(1490, 820, "Карта 71 505", 20, PALE, True, "rm")
    return p.im


def clips(cases, info, out, preview):
    out.mkdir(exist_ok=True, parents=True)
    success = cases["20"]["fleck"][0]
    n = int(
        np.flatnonzero(
            ((success["keys"] & 17) == 17) & (np.abs(success["turn"]) >= 0.75)
        )[0]
    )
    shots = {
        "20": (n, "377-fleck-jump.png"),
        "5": (159, "378-fleck-slow.png"),
        "frozen": (59, "379-fleck-stop.png"),
    }
    for mode, (tick, name) in shots.items():
        frame(cases[mode], mode, tick).save(out / name)
    if preview:
        return
    path = out / "376-fleck-replay.mp4"
    ticks = 0
    cmd = [
        "ffmpeg",
        "-hide_banner",
        "-nostdin",
        "-n",
        "-loglevel",
        "error",
        "-filter_threads",
        "1",
        "-threads",
        "1",
        "-f",
        "rawvideo",
        "-pixel_format",
        "rgb24",
        "-video_size",
        "1536x864",
        "-framerate",
        "20",
        "-i",
        "pipe:0",
        "-an",
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "17",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        "-threads",
        "1",
        str(path),
    ]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
        for mode in MODES:
            case = cases[mode]
            n = len(case["fleck"][0])
            if len(case["exact"][0]) > n:
                raise ValueError("truncated comparison")
            for tick in range(n):
                proc.stdin.write(frame(case, mode, tick).tobytes())
                ticks += 1
            still = frame(case, mode, n - 1, summary=True).tobytes()
            for _ in range(40):
                proc.stdin.write(still)
                ticks += 1
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError("ffmpeg")
    meta = json.loads(
        subprocess.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-threads",
                "1",
                "-count_frames",
                "-show_entries",
                "stream=codec_name,codec_type,pix_fmt,width,height,nb_read_frames,avg_frame_rate,duration",
                "-of",
                "json",
                str(path),
            ]
        )
    )
    (actual,) = meta["streams"]
    if actual != {
        "codec_name": "h264",
        "codec_type": "video",
        "pix_fmt": "yuv420p",
        "width": 1536,
        "height": 864,
        "nb_read_frames": str(ticks),
        "avg_frame_rate": "20/1",
        "duration": f"{ticks / 20:.6f}",
    }:
        raise ValueError("video readback")
    course.write(
        out / "motion-fleck-media.json",
        {
            "scenario": "Synthetic gate course. Display frames are actual RGB inputs. Both actors share the pace and gate models and different RGB refresh tests. Simulated 20 ticks/s, no installed game or human controls.",
            "source": course.sha(experiment.FINAL),
            "rows": info,
            "video": actual,
            "shots": {name: tick + 1 for tick, name in shots.values()},
            "media": {
                p.name: course.sha(p)
                for p in [path, *[out / v[1] for v in shots.values()]]
            },
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--maps", type=Path, required=True)
    p.add_argument("--tapes", type=Path, required=True)
    p.add_argument("--sdk", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--preview", action="store_true")
    a = p.parse_args()
    if a.sdk:
        record(a.sdk, a.tapes.parent, a.tapes)
    clips(*read(a.tapes, a.maps), a.out, a.preview)
