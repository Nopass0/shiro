"""Показать реальную повторную диктовку и переход от уточнения к готовому плану."""

import argparse
import json
import math
import wave
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from bench.office_request_movie import (
    BG,
    FPS,
    GREEN,
    GREY,
    LINE,
    PEACH,
    RATE,
    VIOLET,
    WHITE,
    H,
    W,
    font,
    place,
    save_video,
    write,
)
from bench.office_request_stream import clarify


def line_block(draw, x, y, value, limit, size=28, color=WHITE, weight=False):
    words = value.split()
    chosen = ""
    for word in words:
        new = f"{chosen} {word}".strip()
        if draw.textlength(new, font=font(size, weight)) > limit - x:
            write(draw, x, y, chosen, size, color, weight, limit)
            y += size + 13
            chosen = word
        else:
            chosen = new
    write(draw, x, y, chosen, size, color, weight, limit)
    return y + size + 13


def read_audio(path):
    with wave.open(str(path), "rb") as f:
        return np.frombuffer(f.readframes(f.getnframes()), "<i2").astype(np.float32)


def clock(ms):
    return f"{ms / 1000:.2f} с".replace(".", ",")


class Retry:
    def __init__(self, folder):
        self.folder = folder
        self.summary = clarify(folder)
        if self.summary != json.loads((folder / "verified.json").read_bytes()):
            raise ValueError("Проверка отличается от протокола")
        self.packets = [
            json.loads((folder / path).read_bytes())
            for path in ("blocked.json", "repeated.json")
        ]
        self.events = json.loads((folder / "route.json").read_bytes())["events"]
        self.os_name = (
            "Windows Server 2025"
            if "Win32" in self.summary["transport"]
            else "Локальный тест Linux"
        )
        self.clips = [
            read_audio(Path("bench/fixtures/office") / s["wav"])
            for s in self.summary["cases"]
        ]
        self.signals = []
        for clip in self.clips:
            samples = np.array([abs(c).max() for c in np.array_split(clip, 113)])
            self.signals.append(np.power(samples / max(samples), 0.60))
        self.sizes = [
            math.ceil(self.packets[0]["proposal_ms"] * FPS / 1000),
            4 * FPS,
            2 * FPS,
            math.ceil(self.packets[1]["proposal_ms"] * FPS / 1000),
            5 * FPS,
        ]

    def audio(self, dest):
        from scipy.signal import resample_poly

        track = np.zeros(sum(self.sizes) * RATE // FPS, dtype="<i2")
        for n, clip in zip((0, 3), self.clips, strict=True):
            converted = np.clip(
                np.rint(resample_poly(clip, 3, 2)), -32768, 32767
            ).astype("<i2")
            start = sum(self.sizes[:n]) * RATE // FPS + 256 * RATE // 1000
            if start + len(converted) > sum(self.sizes[: n + 1]) * RATE // FPS:
                raise ValueError("Сигнал не помещается в сцену")
            track[start : start + len(converted)] = converted
        with wave.open(str(dest), "wb") as f:
            f.setparams((1, 2, RATE, 0, "NONE", "not compressed"))
            f.writeframes(track.tobytes())

    def draw(self, scene, pct):
        frame = Image.new("RGB", (W, H), BG)
        d = ImageDraw.Draw(frame)
        write(d, 47, 32, "SHIRO    /    УЧЕБНАЯ ПОЧТА", 22, GREEN)
        write(d, 531, 30, "Уточнение голосовой команды", 30)
        write(d, 1285, 36, self.os_name, 20, GREY)
        d.line((46, 89, W - 46, 89), LINE, 2)
        d.line((46, 812, W - 46, 812), LINE, 2)
        t = scene >= 3
        ix = int(t)
        packet = self.packets[ix]
        case = self.summary["cases"][ix]
        if scene in (0, 3):
            ms = int(pct * self.sizes[scene] * 1000 / FPS)
            in_speech = [
                s
                for s in packet["events"]
                if s["event"] in ("partial", "heard") and s["ms"] <= ms
            ]
            message = in_speech[-1]["text"] if in_speech else "Слушаю…"
            progress = max(0, min(1, (ms - 256) / case["pcm_duration_ms"]))
            write(
                d, 97, 159, "ПОВТОРНАЯ ДИКТОВКА" if t else "ПЕРВАЯ ДИКТОВКА", 24, VIOLET
            )
            write(
                d, 1228, 161, clock(ms) + "   /   " + clock(case["plan_ms"]), 23, GREY
            )
            for j, z in enumerate(self.signals[ix]):
                x = 100 + j * 12.4
                current = j < len(self.signals[ix]) * progress
                d.line(
                    (x, 331 - 101 * z, x, 331 + 101 * z),
                    GREEN if current else "#31445d",
                    6,
                )
            write(d, 97, 498, "Распознавание T-One по журналу", 23, GREY)
            end = line_block(d, 97, 557, message, 1500, 43, WHITE, True)
            if end > 810:
                raise ValueError("Слишком длинная расшифровка")
            footer = "Запись cl15 в исходном темпе     /     Без подключения микрофона"
        else:
            block = scene == 1
            clearing = scene == 2
            stage = {1: "00-clarify.png", 2: "03-cleared.png", 4: "04-proposal.png"}[
                scene
            ]
            x = 49
            marker = None
            if block and pct > 0.84:
                click = self.summary["driver"]
                marker = click["x"], click["y"]
            place(
                frame,
                720,
                99,
                self.folder / stage,
                (0, 0, 892, 832),
                marker,
                PEACH if block else GREEN,
                area=(824, 705),
            )
            if block:
                title = "Нужна ясность"
                color = PEACH
                text = "В учебной почте нет расписания. Ши́ро просит уточнить задание и не предлагает запустить лишь его часть."
                badge = "Кнопка запуска отсутствует"
            elif clearing:
                title = "Чистое поле"
                color = VIOLET
                text = (
                    "Тест нажал «Очистить». Вторую запись примет тот же аудиопроцесс."
                )
                badge = "Один щелчок"
            else:
                title = "Теперь есть план"
                color = GREEN
                text = "Ши́ро поняла сумму, группировку по районам и условие для черновика. Для запуска нужно подтверждение."
                badge = "Исполнение не начато"
            write(d, x, 166, title, 37, color, True, 702)
            end = line_block(d, x, 252, text, 671, 29, WHITE)
            if end > 552:
                raise ValueError("Текст перекрывает сведения")
            d.rounded_rectangle((x, 552, 650, 725), 20, "#152137", LINE)
            write(d, x + 20, 582, badge, 24, color, True, 633)
            line = f"От конца звука   {case['after_pcm_ms']} мс"
            if clearing:
                line = "Убрана предыдущая команда"
            write(d, x + 20, 652, line, 23, GREY, False, 626)
            footer = "Исходные кадры приложения     /     Остановка для чтения     /     Внешних отправок нет"
        write(d, 47, 838, footer, 21, GREY, False, 1482)
        write(d, 1485, 838, f"{scene + 1} / 5", 21, VIOLET)
        d.rectangle(
            (
                0,
                893,
                int(
                    W
                    * (sum(self.sizes[:scene]) + self.sizes[scene] * pct)
                    / sum(self.sizes)
                ),
                899,
            ),
            GREEN,
        )
        return frame


def audio(episode, dest):
    episode.audio(dest)


def main():
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("folder", type=Path)
    args.add_argument("prefix", type=Path)
    args.add_argument("--preview", action="store_true")
    options = args.parse_args()
    episode = Retry(options.folder)
    if options.preview:
        contact = Image.new("RGB", (1350, 506), BG)
        for i in range(5):
            for k in range(10):
                episode.draw(i, k / 10)
            contact.paste(
                episode.draw(i, 0.9).resize((450, 253)), ((i % 3) * 450, (i // 3) * 253)
            )
        contact.save(options.prefix.with_suffix(".png"))
        return
    for i, name in ((1, "question"), (4, "plan")):
        episode.draw(i, 0.89).save(
            options.prefix.with_name(options.prefix.name + "-" + name + ".png")
        )
    save_video(
        episode,
        episode,
        options.prefix,
        audio=audio,
        sizes=episode.sizes,
        render=Retry.draw,
    )


if __name__ == "__main__":
    main()
