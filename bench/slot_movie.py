"""Rebuild the two spoken Windows form cases from windows-dictation.yml.

Frames use the actual egui raster, Win32 window captures and input audio.
The amber circles mark the points in the log. No tweening or generated UI.
"""

import argparse
import json
import statistics
import subprocess
import tempfile
import wave
from pathlib import Path

from PIL import Image, ImageDraw

from bench.lesson_movie import ACCENT, BG, FG, HI, PANEL, SOFT, WARN, font

FPS = 25
W, H = 1280, 720


def load(folder):
    def read(name):
        return json.loads((folder / (name + ".json")).read_text(encoding="utf8"))

    cases, source, steps = map(read, ("voice", "inputs", "steps"))
    assert len(cases) == 2 and len(source) in (2, 4) and len(steps) == 6
    single = read("single") if len(source) == 4 else []
    if single:
        assert len(single) == 2
        for row, item in zip(single, source[2:], strict=True):
            assert row["reply"]["single"] is True
            assert row["reply"]["values"] == item["values"]
        assert [row["reply"]["values"][0] for row in single] == source[1]["values"]
    cases += single
    values = ["Антон", "Барнаул", "Антон, Барнаул"]
    assert cases[0]["reply"].get("values") is None
    assert cases[1]["reply"]["values"] == values[:2] == source[1]["values"]
    assert (folder / "judge-1.txt").read_text(encoding="utf8") == "3|" + "|".join(
        values
    )
    for i, step in enumerate(steps):
        a = step["action"]
        assert a["label"] == ("Имя", "Город", "Подпись")[i // 2]
        assert a["op"] == (2, 4)[i % 2] and step["step"] == i
        if i % 2:
            assert a["arg"] == values[i // 2] and a["proof"] == "lesson-edit"
        else:
            x, y = a["point"]
            l, t, r, b = a["target_box"]
            assert l < x < r and t < y < b and a["proof"] == "uia"
    latency = []
    for i, (case, item) in enumerate(zip(cases, source, strict=True)):
        assert item["voice"] == "denis" and case["trial"] == i
        assert case["reply"]["event"] == "dictated"
        latency.append(
            round(case["decision_us"] / 1000 - (8192 + item["samples"]) / 16, 2)
        )
    return source, cases, steps, latency


def sheet(stage, title):
    pic = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(pic)

    def text(x, y, message, size=24, color=FG, bold=False):
        assert d.textlength(message, font=font(size, bold)) <= W - 36 - x, message
        d.text((x, y), message, font=font(size, bold), fill=color)

    text(46, 29, "ШИ́РО    /    ДИКТОВКА", 21, HI, True)
    text(960, 29, "WINDOWS SERVER 2025", 20, SOFT, True)
    d.line((46, 78, 1234, 78), PANEL, 2)
    text(46, 98, stage, 25, ACCENT, True)
    text(46, 140, title, 36, FG, True)
    d.line((46, 636, 1234, 636), PANEL, 2)
    return pic, text


def movie(folder, output, report, run, revision):
    source, cases, steps, latency = load(folder)
    record = {
        "run": run,
        "revision": revision,
        "platform": "Windows Server 2025",
        "source": "Piper Denis WAV, chosen dev examples",
        "delay_from_end_of_unpadded_input_ms": latency,
        "voice": cases,
        "input_receipt_us": [r["input_receipt_us"] for r in steps],
        "median_clicked_ms": statistics.median(
            r["input_receipt_us"] for r in steps[::2]
        )
        / 1000,
        "median_typed_ms": statistics.median(r["input_receipt_us"] for r in steps[1::2])
        / 1000,
        "external_window_result": "3|Антон|Барнаул|Антон, Барнаул",
        "approvals_by_test": 6,
    }
    slides = []
    track = bytearray()
    for i in range(len(cases)):
        with wave.open(str(folder / f"input-{i}.wav"), "rb") as wav:
            assert (wav.getframerate(), wav.getnchannels(), wav.getsampwidth()) == (
                16000,
                1,
                2,
            )
            data = wav.readframes(wav.getnframes())
        total = 130
        k = round(cases[i]["decision_us"] / 1e6 * FPS)
        assert len(data) <= 32000 * total // FPS and 0 < k < total
        track.extend(data.ljust(32000 * total // FPS, b"\0"))
        phrase = source[i]["text"].strip(".")
        for pending in (True, False):
            stage = (
                "Одна фраза, два поля",
                "Одна фраза, два поля",
                "После очистки диктуем только имя",
                "Теперь диктуем только город",
            )[i]
            pic, text = sheet(f"0{i + 1}    /    {stage}", f"«{phrase}»")
            with Image.open(
                folder / f"notes-{'listen' if pending else 'heard'}-{i}.png"
            ) as snap:
                form = snap.crop((210, 757, 1100, 1100))
                pic.paste(form, (46, 247))
            if pending:
                text(951, 317, "Слушает", 29, ACCENT, True)
                text(951, 368, "Поток по 32 мс", 22, SOFT)
            else:
                text(
                    951,
                    317,
                    "Проверить" if i else "Повторить",
                    28,
                    HI if i else WARN,
                    True,
                )
                text(951, 368, f"+{latency[i]:.0f} мс", 26)
                text(951, 412, "от конца WAV", 20, SOFT)
                text(951, 444, "без тишины", 20, SOFT)
            text(
                46,
                662,
                "Входной голос — Piper Denis. Выбранные примеры. Кадры интерфейса Ши́ро.",
                22,
                SOFT,
            )
            slides.append((k if pending else total - k, pic))
    for i in range(7):
        final = i == 6
        a = steps[min(i, 5)]["action"]
        title = (
            "Все три значения проверены"
            if final
            else (
                f"Клик по полю «{a['label']}»" if i % 2 == 0 else f"Вводим «{a['arg']}»"
            )
        )
        pic, text = sheet(f"0{len(cases) + 1}    /    Отдельное окно Windows", title)
        with Image.open(folder / f"frame-1-{i}.png") as snap:
            w, h = snap.size
            pic.paste(snap, (46, 202))
        if not final and not i % 2:
            x, y = a["point"]
            x, y = 46 + round(x * w), 202 + round(y * h)
            d = ImageDraw.Draw(pic)
            d.ellipse((x - 16, y - 16, x + 16, y + 16), outline="#EB750D", width=4)
            d.ellipse((x - 4, y - 4, x + 4, y + 4), fill="#EB750D")
        if final:
            text(791, 276, "Совпало 3 из 3", 32, HI, True)
            text(791, 343, "Подпись собрана из имени", 23)
            text(791, 379, "и города по двум примерам.", 23)
            text(791, 474, "Проверено по ответу", 23, SOFT)
            text(791, 510, "самого приложения.", 23, SOFT)
        else:
            text(791, 271, f"Шаг {i + 1} из 6", 31, HI, True)
            text(
                791, 336, "Сверка фокуса" if i % 2 else "Поиск по подписи поля", 25, FG
            )
            text(
                791,
                394,
                f"{steps[i]['input_receipt_us'] / 1000:.0f} мс",
                31,
                ACCENT,
                True,
            )
            text(791, 443, "от подтверждения", 23, SOFT)
            text(791, 477, "до ответа клиента", 23, SOFT)
        text(791, 651, "Тест подтверждает каждый шаг.", 21, SOFT)
        text(791, 682, "Кадры замедлены для просмотра.", 21, SOFT)
        slides.append((78 if final else 34, pic))
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        with wave.open(str(work / "source.wav"), "wb") as wav:
            wav.setparams((1, 2, 16000, 0, "NONE", ""))
            wav.writeframes(track)
        args = []
        for i, (n, pic) in enumerate(slides):
            pic.save(work / f"{i}.png")
            args += [
                "-loop",
                "1",
                "-framerate",
                str(FPS),
                "-t",
                str(n / FPS),
                "-i",
                str(work / f"{i}.png"),
            ]
        inputs = "".join(f"[{i}:v]" for i in range(len(slides)))
        secs = sum(n for n, _ in slides) / FPS
        subprocess.run(
            [
                "ffmpeg",
                "-loglevel",
                "error",
                "-nostdin",
                "-y",
                "-filter_complex_threads",
                "1",
                *args,
                "-i",
                str(work / "source.wav"),
                "-filter_complex",
                f"{inputs}concat=n={len(slides)}:v=1:a=0[v];[{len(slides)}:a]apad[a]",
                "-map",
                "[v]",
                "-map",
                "[a]",
                "-t",
                str(secs),
                "-c:v",
                "libx264",
                "-threads",
                "2",
                "-crf",
                "15",
                "-pix_fmt",
                "yuv420p",
                "-c:a",
                "aac",
                "-movflags",
                "+faststart",
                str(output),
            ],
            check=True,
        )
    if report:
        report.write_text(
            json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf8"
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--report", type=Path)
    p.add_argument("--run", type=int)
    p.add_argument("--revision")
    movie(**vars(p.parse_args()))
