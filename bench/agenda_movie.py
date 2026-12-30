"""Render Windows UI states at readable speed with recorded click positions.
The local voice is synthesised separately from the Windows clipboard text.
"""

import argparse
import json
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from bench.phrase_assets import verify
from bench.phrase_listen import save
from shira.mel_sampler import DesktopVoice


def movie(a):
    shots = a.dir
    track = json.loads((shots / "schedule.json").read_text("utf8"))
    assert len(track) == 8 and all(
        d["clipboard"] and d["clock"] == 795 for d in track[1:7]
    )
    a.scratch.mkdir(exist_ok=True, parents=True)
    verify(a.base, a.scratch, create=True, with_asr=False)
    engine = DesktopVoice(a.base, threads=1, turn_pauses=True)
    plans = []
    fps = 12
    width, height = 1260, 800
    rate = 24000
    step = rate // fps
    blue = "#6ee5cb"
    ink = "#ebf2ff"
    dim = "#a1b4d6"
    ft, bd = [ImageFont.truetype("DejaVuSans" + z + ".ttf", 18) for z in ("", "-Bold")]
    hd = ImageFont.truetype("DejaVuSans-Bold.ttf", 25)

    def hold(idx, path, sec, point=None, talk=None):
        n = round(sec * fps)
        data = None
        if talk:
            engine.startup = 0.0
            data = np.rint(
                0.55
                * np.concatenate(
                    list(engine.stream(talk, style="neutral", expression={}, seed=None))
                ).astype("f")
            ).astype("<i2")
            save(a.scratch / (str(idx) + ".wav"), data)
            n = max(n, len(data) // step + 6)
        buf = np.zeros(n * step, "<i2")
        if data is not None:
            buf[2 * step : 2 * step + len(data)] = data
        plans.append((idx, shots / ("schedule-" + path + ".png"), buf, point))

    captions = [
        (
            "Открываю файл",
            "В окне диалога теперь\\n180 000 строк расписания.\\n\\nГотовлю индекс.\\nЭто делается один раз.",
        ),
        (
            "Выбираю время",
            "У проекта «Родник» есть\\nи звонок, и встреча.\\n\\nНужна именно встреча.\\nЕё перенесли с 10:00\\nна 13:15.\\n\\n«Родник север» —\\nдругой проект.",
        ),
        ("Сокращаю", "Проверяю, осталось ли\\nв тексте время 13:15."),
        (
            "Добавляю спасибо",
            "Указание из чата меняет\\nокончание сообщения.\\n\\nСтрока с временем\\nостаётся прежней.",
        ),
        (
            "Возвращаю начало",
            "Кнопка добавляет\\nприветствие.\\n\\nПрограмма сверяет\\nстроку с файлом.",
        ),
        (
            "Перехожу на ты",
            "Время и событие\\nсохранены. В системном\\nбуфере Windows текст\\nсверен до последней\\nбуквы.",
        ),
        (
            "Проверяю правку",
            "Попытка заменить время\\nна 16:30 без изменения\\nв файле.\\n\\nСтарый черновик остаётся\\nна экране с пояснением.",
        ),
        (
            "Встреча отменена",
            "У проекта «Ключ»\\nвстреча отменена.\\n\\nШи́ро показывает источник\\nи не составляет письмо.\\n\\nВсё осталось локально.",
        ),
    ]
    hold(0, "00", 2)
    for i, r in enumerate(track[1:], 1):
        key = f"{i:02}-"
        before = key + "request" if r["input"] else f"{i - 1:02}-answer"
        hold(i, before, 2 if r["input"] else 0.9)
        hold(i, before, 0.5, r["point"])
        hold(
            i,
            key + "answer",
            4 if i > 5 else 1.6,
            talk=r.get("answer") if i in (1, 2, 5) else None,
        )
        if r.get("copy"):
            hold(i, key + "answer", 0.5, r["copy"])
    wav = a.scratch / "audio.wav"
    save(wav, np.concatenate([r[2] for r in plans]))
    cmd = [
        "ffmpeg",
        "-nostdin",
        "-n",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{width}x{height}",
        "-r",
        str(fps),
        "-i",
        "pipe:0",
        "-i",
        str(wav),
        "-threads",
        "2",
        "-c:a",
        "aac",
        "-b:a",
        "112k",
        "-c:v",
        "libx264",
        "-preset",
        "fast",
        "-crf",
        "16",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(a.output),
    ]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as pipe:
        for i, file, buf, pt in plans:
            canvas = Image.new("RGB", (width, height), "#0a111e")
            with Image.open(file) as sh:
                assert sh.size == (900, 800)
                canvas.paste(sh, (0, 0))
            d = ImageDraw.Draw(canvas)
            d.text((924, 34), "ШИРО    /    РАСПИСАНИЕ", font=bd, fill=blue)
            d.text((924, 74), f"Windows 2025   •   {i + 1} / 8", font=ft, fill=dim)
            for j in range(8):
                d.rounded_rectangle(
                    (924 + j * 39, 120, 958 + j * 39, 125),
                    2,
                    fill=blue if i >= j else "#29344d",
                )
            title, words = captions[i]
            d.text((924, 160), title, font=hd, fill=ink)
            d.multiline_text(
                (924, 222), words.replace("\\n", "\n"), font=ft, fill=ink, spacing=9
            )
            ms = track[i]["ms_with_poll" if i else "index_ms"]
            d.rounded_rectangle((923, 512, 1233, 611), 12, fill="#172539")
            d.text(
                (938, 528),
                "Отклик с перерисовкой" if i else "Открытие и индекс",
                font=ft,
                fill=dim,
            )
            d.text((938, 559), f"{ms:.1f} мс".replace(".", ","), font=hd, fill=blue)
            d.multiline_text(
                (924, 653),
                "Кадры клиентского теста.\\nПоказ замедлен. Круг отмечает\\nнажатия тестового драйвера.\\nЗвук синтезирован отдельно.".replace(
                    "\\n", "\n"
                ),
                font=ft,
                fill=dim,
                spacing=8,
            )
            if pt:
                x, y = pt
                d.ellipse((x - 20, y - 20, x + 20, y + 20), outline="#ffe587", width=4)
                d.ellipse((x - 5, y - 5, x + 5, y + 5), fill="#ffe587", outline="black")
            frame = canvas.tobytes()
            for _ in range(len(buf) // step):
                pipe.stdin.write(frame)
        pipe.stdin.close()
        assert pipe.wait() == 0


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for key in ("dir", "scratch", "base", "output"):
        p.add_argument(key, type=Path)
    movie(p.parse_args())
