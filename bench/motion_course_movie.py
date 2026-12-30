"""Inspector replay of the sealed closed-loop benchmark, including a failure and interruption."""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image

from bench.motion_course import compile_course, invoke, sha, write
from bench.motion_course_report import EXTRA, WEIGHTS, verify_lock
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

TAPE = Path("bench/CourseTape.java")
RESULT = Path("reports/motion-course-held.json")
META = np.dtype(
    [
        ("tick", ">i4"),
        ("x", ">f8"),
        ("height", ">f8"),
        ("z", ">f8"),
        ("pitch", ">f4"),
        ("yaw", ">f4"),
        ("gate", ">i4"),
        ("contact", "?"),
        ("updated", "?"),
        ("view", "u1", (252, 448, 3)),
        ("rgb", "u1", (72, 128, 3)),
        ("keys", ">i4"),
        ("tilt", ">f4"),
        ("turn", ">f4"),
        ("active", "?"),
    ]
)


def replay(root, cp, record, output):
    folder = root / (
        "clip" + str(record["seed"]) + "-" + record["policy"] + "-" + record["stream"]
    )
    folder.mkdir()
    invoke(
        root,
        cp,
        "CourseTape",
        WEIGHTS.resolve(),
        folder,
        record["seed"],
        record["start"],
        record["stream"],
        record["policy"],
        egl=True,
    )
    with (folder / "runs.csv").open(encoding="ascii") as f:
        (step,) = csv.DictReader(f)
        if step != record:
            raise ValueError("closed-loop trajectory changed on replay")
    tape = folder / "motion.bin"
    geometry = np.fromfile(tape, dtype=">f8", count=10)
    frames = np.memmap(tape, dtype=META, mode="r", offset=80)
    if len(frames) != int(record["ticks"]):
        raise ValueError("unmatched record count")
    if not np.array_equal(frames["tick"], np.arange(1, len(frames) + 1)):
        raise ValueError("nonconsecutive tape")
    if not np.allclose(
        np.diff(frames["yaw"]), frames["turn"][:-1], rtol=0, atol=0.00001
    ):
        raise ValueError("camera is not connected to output")
    previous = frames["rgb"][:-1]
    current = frames["rgb"][1:]
    same = ~np.any(previous != current, axis=(1, 2, 3))
    if record["policy"] == "gates" and (
        np.any(frames["keys"][1:][same]) or np.any(frames["turn"][1:][same])
    ):
        raise ValueError("stale action")
    output["tapes"].append({"row": record, "sha256": sha(tape)})
    return tape, frames, geometry


def map_position(x, z):
    return int(666 + z * 16), int(737 - x * 14)


def layout(record, geometry, frames, i, note, results):
    t = frames[i]
    p = Page()
    p.txt(46, 45, "ШИ́РО   /   ЗАМКНУТЫЙ КОНТУР", 25, SEA, True)
    p.txt(575, 45, "ОТДЕЛЬНЫЙ 3D-СТЕНД", 20, PALE, True)
    p.d.polygon([(1051, 34), (1051, 56), (1068, 45)], fill=SEA)
    p.txt(1084, 45, "ВОСПРОИЗВЕДЕНИЕ   ×1", 19, FORE, True)
    p.txt(1493, 45, number(i / 20, 2) + " с", 20, SKY, True, "rm")
    view = Image.fromarray(t["view"]).resize((896, 504), Image.Resampling.BILINEAR)
    p.im.paste(view, (46, 90))
    p.box(966, 90, 526, 504)
    p.txt(994, 126, "Вход сети", 19, PALE, True)
    p.txt(1459, 126, "128 × 72  RGB", 19, PALE, True, "rm")
    p.im.paste(
        Image.fromarray(t["rgb"]).resize((256, 144), Image.Resampling.NEAREST),
        (993, 155),
    )
    bits = int(t["keys"])
    for x, y, title, b, w in [
        (1334, 159, "W", 1, 64),
        (1260, 221, "A", 4, 64),
        (1334, 221, "S", 2, 64),
        (1408, 221, "D", 8, 64),
        (994, 319, "Бег", 32, 114),
        (1121, 319, "Присесть", 64, 132),
        (1266, 319, "Прыжок", 16, 196),
    ]:
        p.key(x, y, title, bits & b, w)
    p.txt(994, 412, "Поворот", 19, PALE)
    p.txt(1231, 412, number(t["turn"], 2) + "°", 21, FORE, True, "rm")
    p.txt(1263, 412, "Наклон", 19, PALE)
    p.txt(1465, 412, number(t["tilt"], 2) + "°", 21, FORE, True, "rm")
    p.line(994, 446, 1462, 446)
    armed = t["active"]
    state, color = (
        ("Нет ввода", ROSE)
        if not armed
        else (("Новый кадр", SEA) if t["updated"] else ("Повтор кадра", GOLD))
    )
    p.txt(994, 488, state, 23, color, True)
    p.txt(1465, 488, "Такт " + str(i + 1), 21, PALE, False, "rm")
    message = (
        "Упор в препятствие"
        if t["contact"]
        else "В воздухе"
        if t["height"] > 0.01
        else "На земле"
    )
    if int(record["finish"]) and i + 1 == int(record["finish"]):
        message = "Финиш"
    p.txt(994, 548, message, 23, ROSE if t["contact"] else PALE, True)
    p.txt(1463, 548, f"{int(t['gate'])} / 3 ворот", 23, FORE, True, "rm")
    seed = record["seed"]
    p.txt(46, 652, caption(record), 30, FORE, True, limit=566)
    p.txt(46, 704, note[0], 21, PALE, limit=565)
    p.txt(46, 743, note[1], 21, PALE, limit=565)
    p.txt(660, 632, "ТРАЕКТОРИЯ  ·  ВИД СВЕРХУ", 17, SOFT, True)
    p.txt(1049, 632, f"№ {seed}", 17, SOFT, False, "rm")
    p.box(649, 667, 406, 140, CARD, 8)
    for gate, (x, z, w) in enumerate(geometry[1:].reshape(3, 3)):
        xpos, ymin = map_position(x + w, z)
        _, ymax = map_position(x - w, z)
        shade = SEA if t["gate"] > gate else GOLD
        p.line(xpos, 677, xpos, ymin, SOFT, 4)
        p.line(xpos, ymax, xpos, 797, SOFT, 4)
        p.line(xpos, ymin, xpos, ymax, shade, 4)
    xx, _ = map_position(0, geometry[0])
    p.line(xx, 677, xx, 797, FORE, 2)
    coords = [map_position(a["x"], a["z"]) for a in frames[: i + 1]]
    if len(coords) > 1:
        p.d.line(coords, fill=SKY, width=4)
    x0, y0 = coords[-1]
    p.d.ellipse([x0 - 7, y0 - 7, x0 + 7, y0 + 7], fill=SEA)
    p.txt(1143, 632, "ВСЯ ПРОВЕРКА", 17, SOFT, True)
    p.txt(1480, 632, "финиши", 17, SOFT, False, "rm")
    for j, (title, n, total) in enumerate(results):
        p.txt(1143, 679 + 43 * j, title, 20, PALE)
        p.txt(1480, 679 + 43 * j, f"{n} / {total}", 20, FORE, True, "rm")
    p.txt(
        46,
        825,
        "Камера и движение зависят от команд. Слева вид с камеры, справа фактический вход и клавиши. Игра не запущена.",
        20,
        SOFT,
    )
    return p.im


def caption(record):
    return {
        "20": "01   /   20 кадров в секунду",
        "10": "02   /   10 кадров в секунду",
        "frozen": "03   /   Потеря изображения",
    }[record["stream"]]


def words(stream, t):
    if stream == "20":
        return "Прыжок, поворот и смещение", "модель выбирает по картинке."
    if stream == "10":
        return "Каждый второй кадр повторяется.", "На повторах все клавиши отпущены."
    if t < 57:
        return "Чуть позже стенд заморозит кадр.", "Проверяем, когда прекратится ввод."
    if t < 60:
        return "Пошли повторы. Клавиши отпущены.", "Игрок ещё движется по инерции."
    if t < 67:
        return "200 мс без обновления.", "Проба автоматически прервана."
    return "Кадры снова поступают.", "Проба сама не возобновляется."


def outcome(record, summary):
    p = Page()
    ok = bool(int(record["finish"]))
    stream = record["stream"]
    frozen = stream == "frozen"
    tone = SKY if frozen else SEA if ok else ROSE
    if frozen:
        title = "Проба прервана"
        note = "После первого повтора новых команд не было."
        facts = [
            ("Стоп через", "200 мс"),
            ("Тактов без ввода", str(int(record["ticks"]) - 56)),
            ("Самозапуск", "Нет"),
        ]
    else:
        title = "Маршрут пройден" if ok else "Не хватило времени"
        note = (
            "Все ворота позади. Финишная линия пересечена."
            if ok
            else "К моменту отключения третьи ворота ещё впереди."
        )
        facts = [
            ("Время", number(int(record["ticks"]) / 20, 2) + " с"),
            ("Ворота", record["gates"] + " / 3"),
            ("Доля пути", number(float(record["progress"]) * 100, 1) + " %"),
        ]
    p.txt(64, 86, "ШИ́РО   /   3D-СТЕНД     •     ИТОГ ПОВТОРА", 24, PALE, True)
    p.txt(1470, 86, "№ " + record["seed"], 23, PALE, False, "rm")
    p.txt(60, 213, title, 65, tone, True, limit=1380)
    p.txt(63, 313, note, 31, FORE, False, limit=1380)
    for i, (label, value) in enumerate(facts):
        x = 64 + i * 476
        p.box(x, 403, 454, 172)
        p.txt(x + 37, 452, label, 23, PALE)
        p.txt(x + 37, 517, value, 41, tone, True)
    if frozen:
        count = summary["interruptions"]["gates"]["frozen"]
        stats = f"Заморозка остановила {count['cancelled_by_deadline']} из {count['trials']} проб на разных картах."
    else:
        count = summary["rollouts"]["gates"][stream]
        stats = f"При {stream} кадрах/с пройдено {count['finishes']} из {count['trials']} маршрутов."
    p.txt(64, 691, stats, 28, PALE, False, limit=1390)
    p.txt(
        64,
        791,
        "Модель обучалась на цветных воротах. Она видит 128 × 72 пикселя и помнит свои недавние команды.",
        22,
        SOFT,
        limit=1400,
    )
    return p.im


def encode(root, cp, records, summary, output):
    out = output / "356-motion-course.mp4"
    pictures = {
        s: output / (name + ".png")
        for s, name in zip(
            ("20", "10", "frozen"),
            ("357-motion-course", "358-motion-repeat", "359-motion-freeze"),
            strict=True,
        )
    }
    files = [out, *pictures.values()]
    report = output / "motion-course-media.json"
    if any(p.exists() for p in [*files, report]):
        raise ValueError("refusing to overwrite")
    info = {
        "evaluation_sha256": sha(RESULT),
        "model_sha256": sha(WEIGHTS),
        "note": "Illustrative deterministic replays selected from one held course including one finish, one timeout and one capture loss. Keys sampled during the actual tick. Large view rerendered from the exact same pose. The small RGB input is the submitted texture. Distinct starting velocity in the fault test.",
        "extras_seconds": 2,
        "tapes": [],
    }
    ticks = 0
    scores = summary["rollouts"]["gates"]
    results = [
        (name, scores[k]["finishes"], scores[k]["trials"])
        for name, k in [
            ("20 кадров/с", "20"),
            ("10 кадров/с", "10"),
            ("5 кадров/с", "5"),
        ]
    ]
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
        str(out),
    ]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
        for record in records:
            tape, frames, geometry = replay(root, cp, record, info)
            stream = record["stream"]
            if stream == "20":
                mask = ((frames["keys"] & 17) == 17) & (np.abs(frames["turn"]) >= 0.75)
                snap = np.flatnonzero(mask)[0]
            elif stream == "10":
                candidates = np.flatnonzero(frames["contact"] & (~frames["updated"]))
                snap = candidates[0] if len(candidates) else 41
            else:
                snap = 59
            info["tapes"][-1]["movie_offset_ticks"] = ticks
            info["tapes"][-1]["still_tick"] = int(snap) + 1
            for i, t in enumerate(frames):
                im = layout(
                    record, geometry, frames, i, words(stream, int(t["tick"])), results
                )
                if i == snap:
                    im.save(pictures[stream])
                proc.stdin.write(im.tobytes())
                ticks += 1
            card = outcome(record, summary).tobytes()
            for _ in range(40):
                ticks += 1
                proc.stdin.write(card)
            del t, frames
            tape.unlink()
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError("encoding failed")
    probe = json.loads(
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
                str(out),
            ]
        )
    )
    (stream,) = probe["streams"]
    expected = {
        "codec_name": "h264",
        "codec_type": "video",
        "pix_fmt": "yuv420p",
        "width": 1536,
        "height": 864,
        "nb_read_frames": str(ticks),
        "avg_frame_rate": "20/1",
        "duration": f"{ticks / 20:.6f}",
    }
    if stream != expected:
        raise ValueError("invalid video stream")
    info["video"] = stream
    info["media_sha256"] = {p.name: sha(p) for p in files}
    write(report, info)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("sdk", "held", "scratch", "out"):
        p.add_argument("--" + arg, type=Path, required=True)
    p.add_argument("--fetch", action="store_true")
    args = p.parse_args()
    verify_lock()
    data = json.loads(RESULT.read_text())
    summary = data["ordinary"]
    table = args.held / "ordinary" / "runs.csv"
    if sha(table) != summary["csv_sha256"]:
        raise ValueError("wrong control session")
    with table.open(encoding="ascii") as f:
        selected = [
            r
            for r in csv.DictReader(f)
            if r["seed"] == "48332"
            and r["policy"] == "gates"
            and (r["start"], r["stream"]) in [("0", "20"), ("0", "10"), ("1", "frozen")]
        ]
    if [r["stream"] for r in selected] != ["20", "10", "frozen"]:
        raise ValueError("missing example")
    args.out.mkdir(parents=True)
    with TemporaryDirectory(dir=args.scratch) as sub:
        root = Path(sub)
        cp = compile_course(root, args.sdk, args.fetch, [*EXTRA, TAPE])
        encode(root, cp, selected, summary, args.out)


if __name__ == "__main__":
    main()
