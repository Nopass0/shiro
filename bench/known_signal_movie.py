"""Assemble the six actual panel captures with the exact WAVs and received timestamps."""

from __future__ import annotations

import argparse
import json
import subprocess
import tempfile
import wave
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from bench.lesson_movie import ACCENT, BG, FG, HI, PANEL, SOFT, WARN, font

W, H, FPS = 1440, 830, 20
RATE = 16000
SPECS = (
    ("Память звуков", "00", "Образцы", "Выбираю вход звука Windows.", 1.2),
    ("Первый пример", "01", "Запись", "Входной сигнал длится 2,56 с.", 2.56),
    ("Пример сохранён", "02", "Память", "Всё готово для поиска повтора.", 1.7),
    ("Другой стук", "03", "Проверка", "Тембр похож, ритм отличается.", 3.3),
    ("С шумом и эхом", "03", "Повтор", "Сигнал тише, скорость +1,1%.", 3.5),
    ("Удалила образец", "05", "Память", "Три места снова свободны.", 1.9),
)


def load(folder):
    receipt = json.loads((folder / "result.json").read_text())
    assert receipt["enrollment"][-1]["kind"] == "stored"
    # Fast responses can be consumed in the first egui redraw. The native
    # recorder verifies the memory state before it will write any receipt.
    assert [x["kind"] for x in receipt["other"] if "kind" in x] in ([], ["listen"])
    matches = [x for x in receipt["replay"] if x.get("kind") == "match"]
    assert len(matches) == 1 and [x["kind"] for x in receipt["erase"]] in ([], ["idle"])
    shots = [Image.open(folder / f"ear-0{i}.png").convert("RGB") for i in range(6)]
    assert all(im.size == (1100, 928) for im in shots)
    sounds = {}
    for k, name in zip((1, 3, 4), ("signal", "other", "replay"), strict=True):
        with wave.open(str(folder / (name + ".wav")), "rb") as a:
            assert (
                a.getframerate() == RATE
                and a.getsampwidth() == 2
                and a.getnchannels() == 1
            )
            sounds[k] = np.frombuffer(a.readframes(a.getnframes()), "<i2")
    return matches[0]["ms"], shots, sounds


def render(folder, output, platform):
    at, images, waves = load(folder)
    count = [round(FPS * t[-1]) for t in SPECS]
    signal = np.zeros(sum(count) * RATE // FPS, dtype="<i2")
    for j, clip in waves.items():
        i = sum(count[:j]) * RATE // FPS
        signal[i : i + len(clip)] = clip

    def draw(idx, k):
        label, shot, part, about, _ = SPECS[idx]
        sec = k / FPS
        detected = idx == 4 and sec * 1000 >= at
        key = 4 if detected else int(shot)
        im = Image.new("RGB", (W, H), BG)
        p = ImageDraw.Draw(im)

        def txt(pos, s, sz, colour=FG, bold=False, anchor="la"):
            p.text(pos, s, fill=colour, font=font(sz, bold), anchor=anchor)

        txt((44, 33), "ШИ́РО   /   СЛУХОВАЯ ПАМЯТЬ", 22, HI, True)
        txt((W - 44, 33), platform, 21, SOFT, False, "ra")
        txt((43, 91), label, 47, FG, True)
        txt((W - 44, 113), f"0{idx + 1}   /   06", 22, SOFT, True, "ra")
        left = images[key].crop((214, 0, 1080, 524))
        im.paste(left, (44, 189))
        p.rounded_rectangle((928, 189, W - 44, 713), radius=24, fill=PANEL)
        txt((958, 232), part.upper(), 19, ACCENT, True)
        txt((958, 283), about, 22)
        x, y = 959, 439
        if idx in waves:
            samples = waves[idx]
            for i, v in enumerate(np.array_split(abs(samples.astype("i")), 137)):
                amp = max(2, int((v.max() / 32768) ** 0.6 * 95))
                p.line(
                    (x + i * 3, y - amp, x + i * 3, y + amp),
                    fill=HI
                    if i / 137 <= min(1, sec * RATE / len(samples))
                    else "#48657B",
                    width=2,
                )
            if idx == 4:
                marker = x + round(411 * at * RATE / 1000 / len(samples))
                p.line((marker, y - 96, marker, y + 96), fill=WARN, width=2)
        else:
            txt(
                (958, 400),
                ["01   02   03", "", "01   ·   ЗАПОМНИЛА", "", "", "01   02   03"][idx],
                26,
                HI,
                True,
            )
        status = (
            "Выбор источника",
            "Слушаю…",
            "Один образец",
            "Совпадений нет" if sec > 2.65 else "Ищу…",
            "Узнала сигнал" if detected else "Ищу…",
            "Готово",
        )[idx]
        txt((958, 560), status, 29, HI if idx != 3 else WARN, True)
        footer = (
            f"Через {at} мс от начала повтора"
            if detected
            else ("Отправка по 32 мс" if idx in waves else "Снимок окна приложения")
        )
        txt((958, 634), footer, 21, SOFT)
        txt(
            (44, H - 67),
            "Три звука для теста  ·  WAV на входе приложения  ·  Исходные кадры клиента с монтажом",
            22,
            SOFT,
        )
        p.line((44, H - 22, W - 44, H - 22), fill=PANEL, width=3)
        p.line(
            (
                44,
                H - 22,
                44 + (W - 88) * (sum(count[:idx]) + k + 1) / sum(count),
                H - 22,
            ),
            fill=HI,
            width=3,
        )
        return im

    output.parent.mkdir(parents=True, exist_ok=True)
    draw(4, round(2.7 * FPS)).save(output.with_suffix(".png"))
    with tempfile.TemporaryDirectory() as tmp:
        wav = Path(tmp) / "play.wav"
        with wave.open(str(wav), "wb") as audio:
            audio.setnchannels(1)
            audio.setsampwidth(2)
            audio.setframerate(RATE)
            audio.writeframes(signal.tobytes())
        pipe = subprocess.Popen(
            [
                "ffmpeg",
                "-v",
                "error",
                "-nostdin",
                "-y",
                "-f",
                "rawvideo",
                "-pixel_format",
                "rgb24",
                "-s",
                f"{W}x{H}",
                "-framerate",
                str(FPS),
                "-i",
                "pipe:0",
                "-i",
                str(wav),
                "-crf",
                "17",
                "-threads",
                "2",
                "-preset",
                "veryfast",
                "-pix_fmt",
                "yuv420p",
                "-c:v",
                "libx264",
                "-c:a",
                "aac",
                "-b:a",
                "96k",
                "-movflags",
                "+faststart",
                str(output),
            ],
            stdin=subprocess.PIPE,
        )
        try:
            for j, steps in enumerate(count):
                for f in range(steps):
                    pipe.stdin.write(draw(j, f).tobytes())
        finally:
            pipe.stdin.close()
            if pipe.wait():
                raise RuntimeError("render failed")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--platform", default="WINDOWS SERVER 2025   /   CPU")
    a = p.parse_args()
    render(a.folder, a.output, a.platform)
