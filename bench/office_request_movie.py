"""Показать две записи Office Plan по фактическим кадрам, журналам и файлам Windows."""

import argparse
import hashlib
import json
import subprocess
import tempfile
import wave
from functools import lru_cache
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from bench.office_request_verify import verify
from bench.office_request_voice import NARRATION

W, H, FPS, RATE = 1600, 900, 15, 24_000
WHITE, GREY, BG, LINE = "#f4f8ff", "#a5b8cf", "#0c1220", "#2a374b"
GREEN, VIOLET, PEACH = "#63e0c4", "#c2b7ff", "#ffb578"
FONT = Path("assets/fonts")
SCENES = [
    ("Два задания в Windows", "Для каждого нужен проверенный файл.", 5.7, 0),
    (
        "Одно условие для черновика",
        "После показа плана тест нажимает кнопку подтверждения. Дальше Ши́ро действует сама.",
        5.2,
        1,
    ),
    ("Поиск в Edge", "Почта, папка с документами, таблица и отчёт.", 7.1, 2),
    ("Опечатка в форме", "В каждой учебной форме одна лишняя единица.", 5.5, 3),
    (
        "Из браузера в клиент",
        "Из учебной страницы загружается образец письма с таблицей.",
        4.1,
        None,
    ),
    ("Какие поля сверить", "Точка на элементе получена по снимку окна Win32.", 6.0, 4),
    (
        "Первая сумма выше порога",
        "В черновике итоговая сверка без исходных строк.",
        5.4,
        5,
    ),
    (
        "Вторая сумма ниже порога",
        "Книга и записка готовы в обоих случаях. Выходные файлы проверены.",
        6.0,
        6,
    ),
]
SIZES = [round(x[2] * FPS) for x in SCENES]


@lru_cache(maxsize=18)
def font(size, bold=True):
    return ImageFont.truetype(
        str(FONT / ("NotoSans-Bold.ttf" if bold else "NotoSans-Regular.ttf")), size
    )


def write(draw, x, y, line, size=25, color=WHITE, bold=True, limit=None):
    face = font(size, bold)
    if x + draw.textlength(line, font=face) > (limit or W - 27):
        raise ValueError(line)
    draw.text((x, y), line, fill=color, font=face, anchor="lt")


def amount(n):
    return f"{n:,} ₽".replace(",", " ")


def sec(ms):
    return f"{ms / 1000:.2f} с".replace(".", ",")


@lru_cache(maxsize=4)
def screenshot(path, crop, size):
    with Image.open(path) as picture:
        panel = picture.convert("RGB").crop(crop)
    return panel.resize(size, Image.Resampling.LANCZOS)


def place(canvas, x, top, path, crop, point=None, color=GREEN, area=(734, 462)):
    width, height = area
    a, b, c, d = crop
    r = min(width / (c - a), height / (d - b))
    real = (round((c - a) * r), round((d - b) * r))
    left = x + (width - real[0]) // 2
    y = top + (height - real[1]) // 2
    canvas.paste(screenshot(path, crop, real), (left, y))
    if point is not None:
        px = round(left + (point[0] - a) * r)
        py = round(y + (point[1] - b) * r)
        if not left <= px < left + real[0] or not y <= py < y + real[1]:
            raise ValueError("Точка действия вне видимого окна")
        draw = ImageDraw.Draw(canvas)
        for radius, line, w in ((15, BG, 6), (15, color, 3), (3, BG, 4), (3, color, 2)):
            draw.ellipse(
                (px - radius, py - radius, px + radius, py + radius),
                outline=line,
                width=w,
            )


ACTIONS = {
    0: "Завершить и проверить файлы",
    1: "Открыть сводку",
    2: "Вернуться к таблице",
    3: "Снять отметку «Заказов»",
    4: "Снять отметку «Объём»",
    6: "Сохранить новую книгу",
    7: "Подготовить локальный ответ",
    8: "Сохранить черновик",
}


class Episode:
    def __init__(self, folder, rec, side):
        self.p = folder / rec["mode"]
        self.r = rec
        self.side = side
        self.theme = (GREEN, VIOLET)[side]
        self.events = json.loads((self.p / "route.json").read_bytes())["events"]
        self.ticket = self.events[4]["detail"]
        self.steps = self.ticket["steps_ms"] + [self.ticket["elapsed_ms"]]
        self.moves = [
            json.loads(line)
            for line in (self.p / "Кадры/actions.jsonl").read_text("utf8").splitlines()
        ]
        if len(self.moves) != len(self.steps) or self.moves[-1]["action"] != "stop":
            raise ValueError("Нет полного журнала действий")
        self.wrong = next(
            j for j, m in enumerate(self.moves) if m.get("key") == "Control+a"
        )
        self.adapters = [e for e in self.events if e["kind"] == "adapter"]
        self.finished = self.p / self.events[-2]["detail"]["file"]

    def face(self, img, scene, pct):
        d = ImageDraw.Draw(img)
        r = self.r
        x = 38 + self.side * 779
        color = self.theme
        d.rounded_rectangle(
            (x, 160, x + 745, 770), radius=20, fill="#151e2f", outline=LINE, width=2
        )
        write(
            d,
            x + 16,
            180,
            ("01   " if not self.side else "02   ") + r["project"],
            30,
            color,
        )
        label = ("Текстовая команда", "Готовая расшифровка")[self.side]
        write(
            d,
            x + 741 - 20 - d.textlength(label, font=font(21, False)),
            186,
            label,
            21,
            GREY,
            False,
        )
        cx = x + 6
        ty = 223

        def line(label, ink=color):
            write(d, x + 18, 710, label, 24, ink, True, x + 726)

        if scene == 0:
            for i, t in enumerate(
                (
                    "Проверить заказы и сумму."
                    if not self.side
                    else "Проверить сумму по районам.",
                    "Открыть сводку." if not self.side else "Сохранить сводную книгу.",
                    "Подготовить записку по итогам.",
                )
            ):
                write(d, x + 29, 280 + i * 62, t, 33, WHITE, False, x + 728)
            d.line((x + 26, 486, x + 714, 486), fill=LINE, width=2)
            write(d, x + 29, 536, "Черновик нужен, если", 29, GREY, False)
            write(d, x + 27, 593, "сумма > 700 000 ₽", 45, color)
            line(
                "Передана строка без озвучки"
                if not self.side
                else "Передано событие без микрофона",
                GREY,
            )
        elif scene == 1:
            q = self.events[3]["detail"]
            place(
                img,
                cx,
                ty,
                self.p / "02-plan.png",
                (195, 54, 1115, 576),
                (q["x"], q["y"]) if pct > 0.67 else None,
                color,
            )
            line(f"Разбор за {r['parse_ui_ms']} мс   ·   Одно подтверждение")
        elif scene in (2, 4):
            a, b = (0, self.wrong) if scene == 2 else (self.wrong + 2, len(self.steps))
            start = self.steps[a]
            end = self.steps[b] if scene == 2 else self.steps[-1] + 560
            target = start + (end - start) * pct
            j = max(i for i in range(a, b) if self.steps[i] <= target)
            m = self.moves[j]
            point = (m["x"], m["y"]) if "x" in m else None
            place(
                img,
                cx,
                ty,
                self.p / "Кадры" / m["image"],
                (0, 0, 1280, 800),
                point,
                PEACH,
            )
            action = {
                "click": "Щелчок",
                "scroll": "Прокрутка",
                "type": "Ввод текста",
                "stop": "Готово",
                "key": "Клавиша",
            }[m["action"]]
            line(
                f"Edge   ·   {sec(self.steps[j])}   ·   {action}   ·   {min(j + 1, len(self.steps) - 1)} из {len(self.steps) - 1}"
            )
        elif scene == 3:
            j = self.wrong
            before = self.p / "Кадры" / self.moves[j]["image"]
            after = self.p / "Кадры" / self.moves[j + 2]["image"]
            write(d, x + 25, 264, "Форма с тестовым искажением", 24, PEACH)
            place(img, x + 24, 297, before, (239, 487, 529, 568), area=(550, 157))
            if pct > 0.39:
                write(d, x + 25, 478, "После повторного ввода", 24, color)
                place(img, x + 24, 512, after, (239, 487, 529, 568), area=(550, 157))
            line(
                "Ctrl + A   ·   Ввести сумму ещё раз"
                if pct < 0.39
                else "Сверено с таблицей   ·   " + amount(r["amount"])
            )
        elif scene == 5:
            count = (
                next(
                    i for i, e in enumerate(self.adapters) if e["detail"]["action"] == 6
                )
                + 1
            )
            j = min(count - 1, int(pct * count))
            event = self.adapters[j]
            part = event["detail"]
            crop = (0, 20, 1120, 751) if part["action"] == 2 else (0, 38, 1120, 720)
            place(
                img,
                cx,
                ty,
                self.p / f"input-{j + 1:02}.png",
                crop,
                part["point"],
                PEACH,
            )
            line(f"{j + 1}   ·   " + ACTIONS[part["action"]])
        elif scene == 6:
            ismail = bool(r["draft"])
            if ismail:
                t = next(
                    i
                    for i, it in enumerate(self.adapters)
                    if it["detail"]["action"] == (7 if pct < 0.35 else 8)
                )
                m = self.adapters[t]["detail"]
                place(
                    img,
                    cx,
                    ty,
                    self.p / f"input-{t + 1:02}.png",
                    (0, 10, 1100, 697),
                    m["point"],
                    PEACH,
                )
            else:
                place(img, cx, ty, self.finished, (205, 40, 1115, 477))
            line(
                f"{amount(r['amount'])}   ·   "
                + (ACTIONS[m["action"]] if ismail else "Остановиться после сверки")
            )
        else:
            place(img, cx, ty, self.finished, (211, 44, 1115, 385), area=(734, 303))
            write(d, x + 20, 547, amount(r["amount"]), 39, color)
            write(
                d,
                x + 20,
                609,
                "Книга   +   Записка" + ("   +   Черновик" if r["draft"] else ""),
                29,
            )
            line(
                f"{sec(r['elapsed_ms'])}   ·   "
                + ("Нет адресата" if r["draft"] else "Без нового письма"),
                GREY,
            )


def draw(episodes, i, pct):
    base = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(base)
    write(d, 40, 22, "SHIRO     /     УЧЕБНАЯ ПОЧТА", 21, GREEN)
    write(d, 40, 71, SCENES[i][0], 43)
    write(d, 1060, 26, "WINDOWS    /    EDGE    /    WIN32", 21, GREY)
    write(d, 1060, 76, f"Глава {i + 1} из {len(SCENES)}", 23, GREY, False)
    for e in episodes:
        e.face(base, i, pct)
    write(d, 42, 794, SCENES[i][1], 25, WHITE, False)
    write(
        d,
        42,
        840,
        "Смонтировано по кадрам двух запусков   •   Темп изменён   •   Голос Широ добавлен после проверки",
        21,
        GREY,
        False,
    )
    y = H - 8
    d.rectangle(
        (0, y, int(W * (sum(SIZES[:i]) + pct * SIZES[i]) / sum(SIZES)), H), fill=GREEN
    )
    return base


def wav(narration, path, lines=NARRATION, scenes=SCENES, sizes=SIZES):
    meta = json.loads((narration / "manifest.json").read_bytes())
    mask = meta["clips"]
    if len(mask) != len(lines) or meta.get("purpose") != "narration":
        raise ValueError("Нужна запись закадрового голоса")
    track = np.zeros(sum(sizes) * RATE // FPS, np.float32)
    for scene, (*_, i) in enumerate(scenes):
        if i is None:
            continue
        entry = mask[i]
        f = narration / f"{i:02}.wav"
        if (entry["mode"], entry["text"]) != lines[i] or hashlib.sha256(
            f.read_bytes()
        ).hexdigest() != entry["sha256"]:
            raise ValueError("Реплика не соответствует исходному тексту")
        with wave.open(str(f), "rb") as source:
            if (
                source.getnchannels(),
                source.getframerate(),
                source.getsampwidth(),
            ) != (1, RATE, 2):
                raise ValueError("Неверный формат WAV")
            data = np.frombuffer(source.readframes(source.getnframes()), "<i2").astype(
                np.float32
            )
        frames = sizes[scene] * RATE // FPS
        if len(data) + RATE // 4 > frames:
            raise ValueError("Слишком длинная реплика")
        # Убирать щелчки на стыке с паузами, не менять высоту и скорость.
        fade = np.linspace(0, 1, RATE // 200)
        data[: len(fade)] *= fade
        data[-len(fade) :] *= fade[::-1]
        start = sum(sizes[:scene]) * RATE // FPS + min(
            RATE // 3, (frames - len(data)) // 2
        )
        track[start : start + len(data)] = data
    track *= 28000 / max(1, np.abs(track).max())
    with wave.open(str(path), "wb") as f:
        f.setparams((1, 2, RATE, 0, "NONE", "not compressed"))
        f.writeframes(track.round().astype("<i2").tobytes())


def save_video(episodes, narration, prefix, *, audio=wav, sizes=SIZES, render=draw):
    with tempfile.TemporaryDirectory() as tmp:
        voice = Path(tmp) / "voice.wav"
        audio(narration, voice)
        cmd = [
            "ffmpeg",
            "-nostdin",
            "-loglevel",
            "error",
            "-n",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s:v",
            f"{W}x{H}",
            "-r",
            str(FPS),
            "-i",
            "pipe:0",
            "-i",
            str(voice),
            "-threads",
            "1",
            "-c:v",
            "libx264",
            "-crf",
            "17",
            "-preset",
            "veryfast",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-b:a",
            "128k",
            "-movflags",
            "+faststart",
            str(prefix.with_suffix(".mp4")),
        ]
        with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
            for i, n in enumerate(sizes):
                for j in range(n):
                    frame = render(episodes, i, j / n)
                    proc.stdin.write(frame.tobytes())
            proc.stdin.close()
            if proc.wait() != 0:
                raise RuntimeError("Ошибка кодирования ролика")


def archive(episodes, prefix, folder):
    with ZipFile(prefix.with_suffix(".zip"), "x", compression=ZIP_DEFLATED) as out:
        out.writestr(
            "Обязательно прочти.txt",
            (
                "Учебный пример Широ, без личных документов и подключённых ящиков.\r\n"
                "Два запуска на Windows Server 2025 с Edge. Синтетические данные.\r\n"
                "В каждой папке есть загруженный образец и отдельные результаты Широ. Внешних отправок нет.\r\n"
                "Широ создаёт новый локальный черновик, только если сумма строго больше 700 000 ₽.\r\n"
                "Файл «Загруженный черновик.eml» получен с собственной страницы тренировки в обоих случаях.\r\n"
                "Подпапка «Результат» содержит книгу XLSX и записку DOCX. В ней черновик EML только для Линии.\r\n"
                "Письма без адресатов. Открытие EML может запустить почтовое приложение.\r\n"
            ).encode("utf-8-sig"),
        )
        for episode in episodes:
            source = episode.p
            key = episode.r["project"]
            for stem in ("Таблица.xlsx", "Загруженный черновик.eml"):
                out.write(source / stem, f"{key}/Образец/{stem}")
            for name in (
                "Новая книга.xlsx",
                "Сводка по сверке.docx",
                "Новый черновик.eml",
            ):
                if name.endswith("eml") and not episode.r["draft"]:
                    continue
                out.write(source / "result" / name, f"{key}/Результат/{name}")
            out.write(source / "02-plan.png", f"{key}/План.png")
            out.write(episode.finished, f"{key}/Итог.png")
        out.write(folder / "verified.json", "Проверка.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("narration", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--preview", action="store_true")
    args = parser.parse_args()
    info = json.loads(json.dumps(verify(args.folder)))
    expected = json.loads((args.folder / "verified.json").read_bytes())
    if (
        info != expected
        or [r["mode"] for r in info] != ["typed", "transcript"]
        or not all(r["edge"]["system"] == "Windows" for r in info)
    ):
        raise ValueError("Ожидались две проверенные записи Windows")
    scenes = [Episode(args.folder, r, i) for i, r in enumerate(info)]
    if args.preview:
        storyboard = Image.new("RGB", (2 * 520, 4 * 293))
        for i in range(len(SCENES)):
            for p in (0.01, 0.5, 0.93):
                frame = draw(scenes, i, p)
            storyboard.paste(frame.resize((520, 293)), ((i % 2) * 520, (i // 2) * 293))
        storyboard.save(args.output.with_suffix(".png"))
        return
    for index, name in ((3, "correction"), (7, "results")):
        draw(scenes, index, 0.95).save(
            args.output.with_name(args.output.name + "-" + name + ".png")
        )
    archive(scenes, args.output, args.folder)
    save_video(scenes, args.narration, args.output)


if __name__ == "__main__":
    main()
