"""Export three replay examples from the native application canvas.

The Rust movie hook only exists in the special test build. All six marked
frames must exactly match a separate --self-test of the packaged executable
on the same Wine display. The caption band sits below the full Win32 canvas.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
from pathlib import Path

from PIL import Image, ImageDraw

from bench.prism.movie import AMBER, MUTED, PANEL, TEAL, TEXT, rr, txt

W, H, BAND, FPS = 1280, 824, 88, 20
N = W * H * 4
SCENES = (160, 160, 76)
LABELS = {
    (0, 9): "suppressed",
    (0, 33): "jump",
    (0, 160): "0",
    (1, 160): "1",
    (2, 70): "halt",
    (2, 76): "2",
}
PAUSES = {
    (0, 9): 44,
    (0, 33): 44,
    (0, 160): 16,
    (1, 160): 23,
    (2, 57): 30,
    (2, 60): 26,
    (2, 70): 28,
}
CAPTIONS = (
    {
        0: "На старте обе версии видят одну и ту же трассу.",
        9: "Справа Ши́ро сняла D и сохранила прыжок, бег и поворот.",
        10: "Камера обновляется раз в четыре шага. Между кадрами действует инерция.",
        33: "Теперь справа работают W, D, прыжок, бег и поворот вправо.",
        34: "Две версии идут разными путями. У каждой теперь своё изображение.",
        97: "До финиша нужно пройти трое ворот за восемь секунд.",
        153: "Версия 1.1 дошла за 7,65 с. Прежней версии не хватило времени.",
    },
    {
        0: "Другая трасса. На ней дополнительная сеть помешала.",
        60: "Обе версии видят только свою картинку и помнят предыдущие шаги.",
        123: "На этой карте первой проходит версия 1.0.",
        154: "Слева финиш за 7,70 с. Справа третьи ворота остались впереди.",
    },
    {
        0: "Проверка остановки. На шаге 57 перестанут поступать кадры.",
        57: "Первый повтор. Обе версии отпускают все клавиши.",
        60: "После четырёх повторов Ши́ро блокирует новые команды.",
        67: "Картинка вернулась. Для новой попытки нужен явный старт.",
    },
)


def timeline():
    for stage, steps in enumerate(SCENES):
        for tick in range(steps + 1):
            source = 12 if tick == 0 else 21 if tick == steps else 1
            extra = PAUSES.get((stage, tick), 0)
            yield stage, tick, source, source + extra


def band(stage, tick, count):
    strip = Image.new("RGB", (W, BAND), PANEL)
    d = ImageDraw.Draw(strip)
    color = (TEAL, AMBER, "#99CDFF")[stage]
    rr(d, 22, 11, 6, 66, color, 3)
    label = ("Трасса с выигрышем", "Пропуск ворот", "Сбой камеры")[stage]
    txt(d, 47, 24, f"{stage + 1} / 3     {label}", 19, color, "heavy", limit=476)
    txt(
        d,
        W - 24,
        24,
        "3D-тренажёр    /    Повтор    /    "
        + ("Стоп-кадр" if count > 1 else "20 шагов в секунду"),
        17,
        MUTED,
        "normal",
        "rm",
        720,
    )
    values = CAPTIONS[stage]
    note = values[max(t for t in values if t <= tick)]
    txt(d, 47, 59, note, 24, TEXT, "heavy", limit=W - 75)
    return strip.tobytes()


def render(binary, proofs, output):
    return render_canvas(binary, proofs, output, timeline(), LABELS, band, "--movie")


def render_canvas(binary, proofs, output, sequence, labels, caption, option):
    """Consume the application's BGRX canvas, preserving every source step."""
    if output.exists():
        raise FileExistsError(output)
    meta = {"fps": FPS, "input_frames": 0, "output_frames": 0, "events": []}
    cmd = [str(binary.resolve()), option]
    if os.name != "nt":
        cmd.insert(0, "wine")
    encode = [
        "ffmpeg",
        "-v",
        "error",
        "-n",
        "-filter_threads",
        "1",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{W}x{H + BAND}",
        "-r",
        str(FPS),
        "-i",
        "-",
        "-an",
        "-c:v",
        "libx264",
        "-threads",
        "1",
        "-preset",
        "veryfast",
        "-pix_fmt",
        "yuv420p",
        "-crf",
        "18",
        "-movflags",
        "+faststart",
        str(output),
    ]
    with (
        subprocess.Popen(
            cmd, stdout=subprocess.PIPE, env={**os.environ, "WINEDEBUG": "-all"}
        ) as ui,
        subprocess.Popen(encode, stdin=subprocess.PIPE) as movie,
    ):
        for stage, tick, source, count in sequence:
            raw = ui.stdout.read(N)
            if len(raw) != N:
                raise ValueError(f"Short canvas at stage {stage}, step {tick}")
            for _ in range(source - 1):
                if ui.stdout.read(N) != raw:
                    raise ValueError("Hold was not stationary")
            meta["input_frames"] += source
            rgb = Image.frombytes("RGB", (W, H), raw, "raw", "BGRX").tobytes()
            file = labels.get((stage, tick))
            if file is not None:
                bmp = proofs / f"prism-{file}.bmp"
                proof = bmp if bmp.is_file() else proofs / f"prism-{file}.png"
                with Image.open(proof) as expected:
                    if (
                        expected.size != (W, H)
                        or expected.convert("RGB").tobytes() != rgb
                    ):
                        raise ValueError(
                            f"Canvas does not match the packaged build: {file}"
                        )
            if file is not None or count > 1:
                meta["events"].append(
                    {
                        "scene": stage + 1,
                        "step": tick,
                        "start": meta["output_frames"] / FPS,
                        "duration": count / FPS,
                        "canvas": file,
                        "canvas_rgb_sha256": hashlib.sha256(rgb).hexdigest(),
                    }
                )
            strip = caption(stage, tick, count)
            for _ in range(count):
                movie.stdin.write(rgb)
                movie.stdin.write(strip)
            meta["output_frames"] += count
        movie.stdin.close()
        if ui.stdout.read(1) or ui.wait(timeout=10) or movie.wait(timeout=20):
            raise RuntimeError("Unexpected replay end")
    meta["video_sha256"] = hashlib.sha256(output.read_bytes()).hexdigest()
    return meta


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("proofs", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    print(json.dumps(render(args.binary, args.proofs, args.output), indent=2))
