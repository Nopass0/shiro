"""Record the actual Fresh JAR on a synthetic camera dolly and illustrate the held-out results."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import subprocess
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image, ImageDraw, ImageFont

from scripts.motion_fresh import compile_at, invoke

WIDTH, HEIGHT = 1536, 864
FPS = 20
N = 240
W, H = 512, 288
REARM = 146
HANDOFF = 211
JAR = "e50a3322f4b535987f3bb0d57a48d7acecf0aaa2b035bcf83e165fa705af7261"
REPORT = Path("reports/motion-fresh.json")
FORE = "#f5f7fa"
PALE = "#b9ccd9"
SOFT = "#91aabb"
SEA = "#4ce1bc"
GOLD = "#ffc276"
ROSE = "#ff9779"
SKY = "#90beff"
BG = "#0e1720"
CARD = "#182735"
STROKE = "#335064"


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


@dataclass(frozen=True)
class Tick:
    n: int
    src: int
    event: str
    active: bool
    bits: int
    pitch: float
    yaw: float
    released: int

    @property
    def moved(self):
        return bool(self.bits or self.pitch or self.yaw)

    @property
    def triple(self):
        return self.bits & 17 == 17 and abs(self.yaw) >= 0.75

    @property
    def age(self):
        return (self.n - self.src) * 1000 // FPS


def read(root):
    with (root / "controls.csv").open(encoding="ascii") as stream:
        rows = list(csv.DictReader(stream))
    ticks = []
    for row in rows:
        if row["active"] not in ("true", "false"):
            raise ValueError("unknown worker state")
        ticks.append(
            Tick(
                int(row["frame"]),
                int(row["source"]),
                row["event"],
                row["active"] == "true",
                int(row["pressed"]),
                float(row["pitch"]),
                float(row["yaw"]),
                int(row["released"]),
            )
        )
    validate(ticks, (root / "scene.rgb").stat().st_size)
    return ticks


def validate(ticks, size):
    if len(ticks) != N:
        raise ValueError("wrong duration")
    updates = 0
    for i, t in enumerate(ticks):
        if i < 50 or 98 <= i < 109 or i >= 126:
            source = i
        elif i < 74:
            source = 50 + 2 * ((i - 50) // 2)
        elif i < 98:
            source = 74 + 4 * ((i - 74) // 4)
        else:
            source = 108
        if t.n != i or source != t.src:
            raise ValueError("wrong source frame")
        updates += i == source
        if t.event != ("J" if i in (0, REARM) else "mouse" if i == HANDOFF else "-"):
            raise ValueError("wrong event")
        if t.active != (i < 112 or REARM <= i < HANDOFF):
            raise ValueError("unexpected armed state")
        if t.released != 0 or not (
            0 <= t.bits < 128 and abs(t.yaw) <= 14.001 and abs(t.pitch) <= 9.001
        ):
            raise ValueError("invalid motion or unreleased controls")
        if t.moved and (t.event != "-" or t.age or not t.active or i in (1, REARM + 1)):
            raise ValueError("stale movement")
        if t.bits & 3 == 3 or t.bits & 12 == 12:
            raise ValueError("conflicting controls")
    if size != updates * W * H * 3:
        raise ValueError("wrong length of RGB stream")
    if not all(
        any(t.bits & 1 for t in ticks[a:b])
        for a, b in [(0, 49), (74, 98), (REARM, HANDOFF)]
    ):
        raise ValueError("missing forward motion")


def record(folder, sdk, fetch):
    with TemporaryDirectory(dir=folder) as temp:
        build = Path(temp)
        jar, cp = compile_at(build, sdk, fetch, True, Path("bench/FreshCorridor.java"))
        if digest(jar) != JAR:
            raise ValueError("the tested JAR differs from the v2 release")
        invoke(build, cp, "FreshCorridor", folder.resolve(), egl=True)
    ticks = read(folder)
    print("Triples", sum(t.triple for t in ticks), "of", len(ticks), "ticks")


@lru_cache(maxsize=24)
def font(size, bold):
    name = "NotoSans-Bold.ttf" if bold else "NotoSans-Regular.ttf"
    return ImageFont.truetype("assets/fonts/" + name, size)


def number(value, n=3):
    return f"{value:.{n}f}".replace(".", ",")


class Page:
    def __init__(self):
        self.im = Image.new("RGB", (WIDTH, HEIGHT), BG)
        self.d = ImageDraw.Draw(self.im)

    def txt(self, x, y, text, size, fill=FORE, bold=False, anchor="lm", limit=None):
        f = font(size, bold)
        x0, y0, x1, y1 = self.d.textbbox((x, y), text, font=f, anchor=anchor)
        if (
            min(x0, y0) < 0
            or x1 >= WIDTH
            or y1 >= HEIGHT
            or (limit and x1 - x0 > limit)
        ):
            raise ValueError(f"Label layout {text!r}, {x1 - x0} wide")
        self.d.text((x, y), text, font=f, anchor=anchor, fill=fill)

    def box(self, x, y, w, h, color=CARD, r=12):
        self.d.rounded_rectangle((x, y, x + w - 1, y + h - 1), radius=r, fill=color)

    def line(self, x0, y0, x1, y1, color=STROKE, width=2):
        self.d.line((x0, y0, x1, y1), fill=color, width=width)

    def key(self, x, y, name, down, w=68):
        self.box(x, y, w, 51, SEA if down else "#2c4153", 8)
        self.txt(
            x + w // 2,
            y + 25,
            name,
            20 if len(name) > 1 else 25,
            BG if down else PALE,
            True,
            "mm",
            w - 10,
        )

    def rotation(self, y, label, value, color):
        self.txt(1133, y, label, 21, PALE)
        self.txt(
            1469,
            y,
            ("+" if value > 0 else "") + number(value, 2) + "°",
            23,
            FORE,
            True,
            "rm",
        )
        y += 29
        self.box(1133, y - 4, 336, 8, STROKE, 4)
        z = round(168 * max(-1, min(1, value / 6)))
        if z:
            self.line(1301, y, 1301 + z, y, color, 8)
        self.line(1301, y - 7, 1301, y + 7, FORE, 2)


def stage(t):
    if t.n >= HANDOFF:
        return (
            "Управление возвращено",
            ROSE,
            "Стенд сдвинул мышь. Мод отменил пробу в том же такте.",
        )
    if t.n >= REARM:
        return (
            "Повторный запуск",
            SEA,
            "Стенд ещё раз нажал J. Мод начинает с чистого состояния.",
        )
    if t.n >= 126:
        return (
            "Картинка вернулась",
            GOLD,
            "Кадры снова меняются. Для запуска всё ещё нужно нажать J.",
        )
    if t.n >= 112:
        return (
            "Проба остановлена",
            ROSE,
            "200 мс без нового кадра. Мод отменил пробу и очистил память движения.",
        )
    if t.n >= 109:
        return (
            "Стоп-кадр",
            GOLD,
            "Вход замер. Нет повторного движения, даже если предыдущий кадр содержал команду.",
        )
    if t.n >= 98:
        return (
            "Поток восстановлен",
            SEA,
            "Снова 20 кадров в секунду. Сейчас стенд остановит изображение.",
        )
    if t.n >= 50:
        return (
            "Редкие кадры",
            GOLD,
            "На повторах мод отпускает клавиши и прекращает поворачивать камеру.",
        )
    return (
        "Управление включено",
        SEA,
        "Стенд нажал J. Мод читает каждый новый кадр и отдаёт команды движения.",
    )


def panel(t, scene):
    p = Page()
    p.txt(40, 43, "ШИ́РО   /   MOTION  FRESH", 24, SEA, True)
    p.txt(449, 43, "ОТДЕЛЬНЫЙ 3D-СТЕНД", 22, PALE, True)
    p.d.polygon([(1027, 32), (1027, 54), (1045, 43)], fill=SEA)
    p.txt(1057, 43, "ВОСПРОИЗВЕДЕНИЕ   ×1", 20, FORE, True)
    p.txt(1495, 43, number(t.n / FPS, 2) + " с", 21, SKY, True, "rm")
    p.im.paste(scene, (40, 86))
    p.box(1090, 86, 406, 576)
    p.txt(1133, 126, "КОМАНДЫ МОДА", 19, PALE, True)
    state, color = (
        ("Отключён", ROSE)
        if not t.active
        else ("Повтор кадра", GOLD)
        if t.age
        else ("Движение", SEA)
        if t.moved
        else ("Нет ввода", PALE)
    )
    p.txt(1132, 169, state, 30, color, True)
    p.line(1133, 202, 1469, 202)
    for x, y, label, b, w in [
        (1213, 226, "W", 1, 68),
        (1133, 288, "A", 4, 68),
        (1213, 288, "S", 2, 68),
        (1293, 288, "D", 8, 68),
        (1373, 226, "Бег", 32, 96),
        (1373, 288, "Прис.", 64, 96),
        (1133, 352, "Пробел   /   прыжок", 16, 336),
    ]:
        p.key(x, y, label, t.bits & b, w)
    p.rotation(447, "Поворот", t.yaw, SEA)
    p.rotation(519, "Наклон", t.pitch, SKY)
    p.line(1133, 577, 1469, 577)
    p.txt(1133, 612, "Возраст кадра", 21, PALE)
    p.txt(1469, 612, f"{t.age} мс", 23, GOLD if t.age else SEA, True, "rm")
    title, color, note = stage(t)
    p.txt(40, 704, title, 30, color, True)
    p.txt(40, 752, note, 22, FORE, False, limit=1190)
    freq = (
        0 if 109 <= t.n < 126 else 5 if 74 <= t.n < 98 else 10 if 50 <= t.n < 74 else 20
    )
    p.txt(1495, 704, f"{freq} кадров/с", 25, PALE, True, "rm")
    p.txt(1495, 752, f"Такт {t.n + 1} / {N}", 22, PALE, False, "rm")
    p.box(40, 786, 1456, 5, STROKE, 2)
    p.box(40, 786, round(1456 * (t.n + 1) / N), 5, color, 2)
    p.txt(
        40,
        824,
        "Камера движется по заданной траектории. Мод отдаёт команды тестовому игроку. Игра не запущена.",
        20,
        SOFT,
    )
    p.txt(1495, 824, "OpenGL   ·   20 тактов/с", 20, SOFT, False, "rm")
    return p.im


def timeline(ticks, folder):
    with (folder / "scene.rgb").open("rb") as stream:
        scene = None
        for t in ticks:
            if t.n == t.src:
                scene = Image.frombytes("RGB", (W, H), stream.read(W * H * 3)).resize(
                    (W * 2, H * 2), Image.Resampling.BILINEAR
                )
            yield panel(t, scene)


def slider(p, x, y, w, points, maximum=1, color=SEA):
    a, b = points
    p.box(x, y - 9, w, 6, STROKE, 3)
    p.box(x, y + 3, w, 6, STROKE, 3)
    for row, value, fill in [(y - 9, a, SKY), (y + 3, b, color)]:
        if value:
            p.box(x, row, max(1, round(w * value / maximum)), 6, fill, 3)


def chart(data, speed):
    p = Page()
    p.txt(63, 51, "ШИ́РО   /   MOTION    •    НЕЗАВИСИМАЯ ПРОВЕРКА", 22, SEA, True)
    p.txt(
        1474,
        51,
        f"{len(data['rows'])} записи VPT    /    {data['windows']} отрезка",
        22,
        PALE,
        False,
        "rm",
    )
    title = (
        "Сколько времени занимает решение"
        if speed
        else "Что меняется при редком обновлении кадров"
    )
    p.txt(60, 120, title, 46, bold=True, limit=1416)
    p.box(62, 181, 78, 7, SKY)
    p.txt(153, 183, "Timing", 22, SKY, True)
    p.box(297, 181, 78, 7, SEA)
    p.txt(389, 183, "Fresh v2", 22, SEA, True)
    p.txt(
        1472,
        183,
        "Чтение RGB и прогноз, мс"
        if speed
        else f"{data['ticks']:,} тактов на каждую частоту".replace(",", " "),
        22,
        PALE,
        False,
        "rm",
    )
    p.box(43, 228, 1450, 502)
    p.txt(65, 263, "Кадров/с", 20, PALE, True)
    headers = (
        ["Медиана", "95-й процентиль", "Максимум"]
        if speed
        else ["F1 семи клавиш", "F1 тройного действия", "Ошибки в покое"]
    )
    xs = [219, 655, 1090]
    for x, title in zip(xs, headers):
        p.txt(x, 263, title, 20, PALE, True)
    p.line(65, 292, 1471, 292)
    scales = (0.5, 2, 150) if speed else (0.7, 0.4, 710)
    for i, rate in enumerate(
        ("20", "16", "13.33", "10", "8", "6.67", "5", "4", "mixed")
    ):
        r = data["rates"][rate]
        y = 322 + i * 47
        label = rate.replace(".", ",") if rate != "mixed" else "Разная"
        p.txt(65, y, label, 21, FORE, True)
        if speed:
            durations = [
                r[m]["latency"]["all"]["p50_p95_p99_max_us"] for m in ("base", "fresh")
            ]
            points = [[a[j] / 1000 for a in durations] for j in (0, 1, 3)]
        else:
            points = [
                [r[m]["keys_f1"], r[m]["triple"][0], r[m]["idle"][0]]
                for m in ("base", "fresh")
            ]
            points = list(zip(*points))
        for j, (x, values, scale) in enumerate(zip(xs, points, scales)):
            a, b = values
            change = b - a if speed or j == 2 else a - b
            color = ROSE if change > 0.0005 else SEA
            if rate == "4" and not speed:
                color = SOFT
            digits = 3 if j < 2 else 2 if speed else 0
            p.txt(x, y, number(a, digits), 21, SKY, True)
            p.txt(x + 90, y, number(b, digits), 21, color, True)
            slider(p, x + 190, y, 168, values, scale, color)
    if speed:
        median = number(
            data["rates"]["5"]["fresh"]["latency"]["all"]["p50_p95_p99_max_us"][0]
            / 1000
        )
        p.txt(
            62,
            771,
            f"При 5 кадрах/с половина тактов Fresh укладывается в {median} мс. На других частотах есть пики дольше 50 мс.",
            23,
            FORE,
            True,
            limit=1410,
        )
        p.txt(
            62,
            818,
            "Один поток AMD EPYC 9V74, Linux и Mesa. Без загрузки текстуры, игрового цикла, очереди ввода и вывода на экран.",
            20,
            PALE,
            limit=1410,
        )
    else:
        p.txt(
            62,
            771,
            "При 10 и 16 кадрах/с снизился F1 клавиш. При 4 кадрах/с Fresh остановил все 103 пробы.",
            23,
            FORE,
            True,
            limit=1410,
        )
        p.txt(
            62,
            818,
            "Тройное действие объединяет шаг вперёд, прыжок и поворот от 0,75°. В 5637 тактах не было ни одного из них.",
            20,
            PALE,
            limit=1410,
        )
    return p.im


def video(folder, ticks, out, stills):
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
        f"{WIDTH}x{HEIGHT}",
        "-framerate",
        str(FPS),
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
        for i, im in enumerate(timeline(ticks, folder)):
            proc.stdin.write(im.tobytes())
            if i in stills:
                im.save(stills[i])
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError("video encoding failed")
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
        "width": WIDTH,
        "height": HEIGHT,
        "nb_read_frames": str(N),
        "avg_frame_rate": f"{FPS}/1",
        "duration": f"{N / FPS:.6f}",
    }
    if stream != expected:
        raise ValueError(f"wrong media stream {stream}")
    return stream


def counts(ticks):
    return {
        "ticks": len(ticks),
        "new_frames": sum(t.age == 0 for t in ticks),
        "armed": sum(t.active for t in ticks),
        "motion": sum(t.moved for t in ticks),
        "forward": sum(bool(t.bits & 1) for t in ticks),
        "jump": sum(bool(t.bits & 16) for t in ticks),
        "forward_jump_turn": sum(t.triple for t in ticks),
        "stale_input": sum(bool(t.moved and t.age) for t in ticks),
        "input_while_disarmed": sum(t.moved and not t.active for t in ticks),
        "unreleased": sum(bool(t.released) for t in ticks),
    }


def build(folder, out):
    ticks = read(folder)
    action = max((t for t in ticks if t.triple), key=lambda t: abs(t.yaw), default=None)
    if action is None:
        raise ValueError("no simultaneous control example")
    stills = {
        action.n: out / "351-motion-keys.png",
        112: out / "352-motion-stop.png",
        HANDOFF: out / "353-motion-takeover.png",
    }
    graphs = [out / "354-motion-rates.png", out / "355-motion-speed.png"]
    movie = out / "350-motion-fresh.mp4"
    summary = out / "motion-fresh-demo.json"
    outputs = [movie, *stills.values(), *graphs]
    if any(p.exists() for p in [*outputs, summary]):
        raise FileExistsError("use an output directory without prior demo files")
    out.mkdir(exist_ok=True, parents=True)
    info = video(folder, ticks, movie, stills)
    report = json.loads(REPORT.read_text(encoding="utf-8"))
    for i, p in enumerate(graphs):
        chart(report, bool(i)).save(p)
    data = {
        "scenario": "Synthetic dolly GL replay, NOT a game session. Actual JAR writes to mock controls. Camera trajectory is prescribed independent of outputs. Demo trajectory selected to illustrate a joint action. No evaluation data.",
        "jar_sha256": JAR,
        "rgb_sha256": digest(folder / "scene.rgb"),
        "commands_sha256": digest(folder / "controls.csv"),
        "charts_input_sha256": digest(REPORT),
        "count": counts(ticks),
        "zero_based": {
            "armed": [0, REARM],
            "frozen": [109, 125],
            "cancel": 112,
            "mouse": HANDOFF,
            "stills": {p.name: n for n, p in stills.items()},
        },
        "coincident_example": vars(action),
        "video": info,
        "sha256": {p.name: digest(p) for p in outputs},
    }
    summary.write_text(
        json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return data


def main():
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("--sdk", type=Path, required=True)
    a.add_argument("--fetch", action="store_true")
    a.add_argument("--out", type=Path, required=True)
    a.add_argument("--scratch", type=Path, required=True)
    args = a.parse_args()
    with TemporaryDirectory(dir=args.scratch) as temp:
        root = Path(temp)
        record(root, args.sdk, args.fetch)
        print(build(root, args.out)["count"])


if __name__ == "__main__":
    main()
