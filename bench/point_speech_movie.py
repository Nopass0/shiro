"""Present the same twelve requests in two WinForms test runs.

The public test sound is played once. The two PNGs are untouched client
frames after each request. The comparison is edited for readability. It
does not recreate the application, draw boxes or simulate a cursor.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import subprocess
import tempfile
import wave
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from bench.lesson_movie import ACCENT, BG, FG, HI, PANEL, SOFT, WARN, font
from bench.point_speech_lab import TRIALS

W, H, FPS = 1600, 900, 12
STAGES = (52773813303, 52776015661)


def read(folder):
    trace, prompts = [
        json.loads((folder / name).read_text(encoding="utf8"))
        for name in ("trace.json", "script.json")
    ]
    lines = (folder / "judge.txt").read_text().splitlines()
    assert len(lines) == 16 and lines[0] == "0"
    boxes = [tuple(map(int, line.split())) for line in lines[1:]]
    with Image.open(folder / "window.png") as source:
        w, h = source.size
    waves = []
    for i, ((prompt, target), row, req) in enumerate(
        zip(TRIALS, trace, prompts, strict=True)
    ):
        assert req["text"] == prompt and req["gold"] == target == row["expected"]
        assert i == row["n"] and row["chosen"] >= -1
        assert row["status"] == (
            "correct"
            if row["chosen"] == target
            else "miss"
            if row["chosen"] < 0
            else "wrong"
        )
        if row["box"]:
            x, y, r, b = row["box"]
            cx = w * (x + r) / 2 - row["client"][0]
            cy = h * (y + b) / 2 - row["client"][1]
            assert [
                j
                for j, (l, t, right, bot) in enumerate(boxes)
                if l < cx < right and t < cy < bot
            ] == [row["chosen"]]
        else:
            assert row["chosen"] == -1
        with wave.open(str(folder / f"audio-{i}.wav")) as f:
            assert (
                f.getframerate() == 16000
                and f.getnchannels() == 1
                and f.getsampwidth() == 2
            )
            assert f.getnframes() == req["total"] == 512 * row["blocks"]
            waves.append(f.readframes(f.getnframes()))
    return trace, prompts, waves


def composite(pair, prompts, traces, k, ready):
    img = Image.new("RGB", (W, H), BG)
    draw = ImageDraw.Draw(img)

    def word(x, y, s, size=22, color=FG, bold=False):
        draw.text((x, y), s, font=font(size, bold), fill=color)

    word(44, 26, "ШИ́РО   /   ПРОВЕРКА НА WINDOWS    •    ПОИСК ПО ГОЛОСУ", 19, HI, True)
    word(1228, 26, "WINFORMS    /    15 КНОПОК", 18, SOFT, True)
    word(42, 78, "«" + prompts[k]["text"].rstrip(".") + "»", 40, FG, True)
    word(1320, 81, f"Запрос {k + 1:02d} из 12", 23, ACCENT, True)
    for j, (folder, row) in enumerate(zip(pair, traces, strict=True)):
        x = 42 + j * 770
        draw.rounded_rectangle((x, 162, x + 746, 723), radius=18, fill=PANEL)
        title = "До обучения на парах" if not j else "После обучения на парах"
        word(x + 24, 183, title, 24, SOFT if not j else HI, True)
        n = k if ready else k - 1
        name = f"{n:02}" if n >= 0 else "ready"
        with Image.open(folder / f"screen-{name}.png") as snap:
            assert snap.size == (1100, 1050)
            crop = snap.crop((218, 142, 1082, 755)).convert("RGB")
            crop.thumbnail((710, 432), Image.Resampling.LANCZOS)
            img.paste(crop, (x + (746 - crop.width) // 2, 223))
        if not ready:
            status = "Входная запись" if k == 0 else "Кадр после предыдущей фразы"
            color = SOFT
        elif row[k]["status"] == "miss":
            status, color = "Пропуск", WARN
        elif row[k]["status"] == "wrong":
            status, color = "Неверная подсказка", WARN
        elif row[k]["box"]:
            status = f"Подсветка верна   ·   {row[k]['mic_to_ui']:.0f} мс"
            color = HI
        else:
            status, color = "Без подсказки   ·   верно", HI
        word(x + 22, 665, status, 24, color, True)
    if not ready:
        hint = "Вход в микрофон воспроизведён из файла. Окно и обе проверки настоящие."
    elif k in (8, 9):
        hint = "«Выписка» встречается дважды. Указать только одну из кнопок было бы ошибкой."
    elif k == 10:
        hint = "Запрошенной надписи нет на экране."
    elif k == 11:
        hint = "Просмотр завершён. Показаны 7 из 8 целей. Внешних нажатий за оба прогона нет."
    elif k == 6:
        hint = "Вопрос «Где условия оплаты?» не дошёл до поиска."
    else:
        hint = (
            "Обработчик передал «"
            + traces[1][k]["heard"]
            + "». Проверяется попадание в нужную кнопку."
        )
    word(43, 758, hint, 25, FG)
    word(
        43,
        827,
        "Piper Dmitri   ·   Два прогона одних фраз   ·   Задержка от конца фразы до рамки   ·   Монтаж с паузами",
        21,
        SOFT,
    )
    return img


def run(args):
    pair = (args.first, args.second)
    old, prompts, samples = read(pair[0])
    now, again, waves = read(pair[1])
    # Two independent Piper runs may differ in their last bits on distinct
    # hosted CPUs. Compare levels and durations and keep both input digests.
    assert again == prompts
    old_pcm, new_pcm = (
        np.frombuffer(b"".join(s), "<i2").astype(float) for s in (samples, waves)
    )
    max_error = int(np.abs(old_pcm - new_pcm).max())
    assert max_error < 16 and np.corrcoef(old_pcm, new_pcm)[0, 1] > 0.999999
    samples = waves
    assert [r["heard"] for r in old] == [r["heard"] for r in now]
    assert sum(r["chosen"] >= 0 for r in old) == 0
    assert not any(r["status"] == "wrong" for r in now)
    delays = [r["mic_to_ui"] for r in now if r["chosen"] >= 0]
    assert len(delays) == 7
    report = {
        "runs": STAGES,
        "devices": "Windows Server 2025 hosted test runner",
        "voice": "Piper Dmitri at 16 kHz, test files, no physical microphone",
        "pcm_sha": [
            hashlib.sha256(p.astype("<i2").tobytes()).hexdigest()
            for p in (old_pcm, new_pcm)
        ],
        "max_pcm16_difference": max_error,
        "ms_correct_min_median_max": [
            min(delays),
            statistics.median(delays),
            max(delays),
        ],
        "clicks": [0, 0],
        "before": old,
        "after": now,
        "prompts": prompts,
    }
    args.report.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        lines = []
        sound = bytearray()
        added = 0
        for k, data in enumerate(samples):
            ns = prompts[k]["samples"] + 8192
            first = round(ns / 16000 * FPS) + 3
            total = max(first + 2 * FPS, 4 * FPS)
            sound.extend(data)
            added += total
            sound.extend(bytes(round(added * 16000 / FPS) * 2 - len(sound)))
            for idx, frames in enumerate((first, total - first)):
                m = composite(pair, prompts, (old, now), k, bool(idx))
                if k == 1 and idx:
                    m.save(args.movie.with_suffix(".png"))
                name = f"{k}-{idx}.png"
                m.save(folder / name)
                lines.extend([f"file '{name}'", f"duration {frames / FPS:.7f}"])
        lines.append(f"file '{name}'")
        (folder / "trace.txt").write_text("\n".join(lines) + "\n")
        with wave.open(str(folder / "mono.wav"), "wb") as f:
            f.setparams((1, 2, 16000, 0, "NONE", ""))
            f.writeframes(sound)
        subprocess.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-nostdin",
                "-y",
                "-f",
                "concat",
                "-i",
                "trace.txt",
                "-i",
                "mono.wav",
                "-vf",
                f"fps={FPS}",
                "-c:v",
                "libx264",
                "-crf",
                "16",
                "-pix_fmt",
                "yuv420p",
                "-threads",
                "1",
                "-c:a",
                "aac",
                "-b:a",
                "96k",
                "-movflags",
                "+faststart",
                "-shortest",
                str(args.movie.resolve()),
            ],
            cwd=folder,
            check=True,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("first", type=Path)
    p.add_argument("second", type=Path)
    p.add_argument("movie", type=Path)
    p.add_argument(
        "--report", type=Path, default=Path("reports/windows_point_speech.json")
    )
    run(p.parse_args())
