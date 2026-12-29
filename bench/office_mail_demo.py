"""Собрать ролик с реальными отметками времени из артефакта office-mail."""

import argparse
import json
import shutil
import subprocess
from email import policy
from email.parser import BytesParser
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from PIL import Image, ImageDraw, ImageFont

from bench.office_mail_verify import verify

LABELS = {
    "start": (
        "Открытие файла",
        "Тестовый драйвер перетаскивает учебную ведомость в окно Shiro.",
    ),
    "separator": (
        "Два возможных разделителя",
        "Первая строка допускает два прочтения. Клиент ждёт уточнения.",
    ),
    "options": (
        "Уточнение формата CSV",
        "Драйвер выбирает точку с запятой. Внутри чисел останется запятая.",
    ),
    "loaded": (
        "Данные прочитаны",
        "128 строк данных и 33 числовых столбца. Часть списка ниже края окна.",
    ),
    "prompt": (
        "Задание для Shiro",
        "В письмо нужны только расхождения по поставкам, возвратам и выручке.",
    ),
    "selected": (
        "1 из 3    Поставки",
        "По строкам 9 024. В исходном итоге на 12 поставок больше.",
    ),
    "middle": (
        "2 из 3    Возвраты",
        "Итог 318 совпал. Этот показатель останется только в книге.",
    ),
    "last": (
        "3 из 3    Выручка",
        "Выбран столбец «Выручка, ₽». Его сумма больше итога на 18,74 ₽.",
    ),
    "verify": (
        "Состав результата",
        "Выбраны три показателя, два расходятся. Сохранение подтверждает драйвер.",
    ),
    "saved": (
        "Сохранена новая книга",
        "На одном листе исходные строки, на другом проверка трёх сумм.",
    ),
    "draft": (
        "Проверка письма",
        "Вложение содержит только два расхождения. Адресат не указан.",
    ),
    "finished": (
        "Файлы проверены",
        "Книга и локальный черновик готовы. Исходный CSV цел. Отправки не было.",
    ),
}
COPY = {
    "selected": "first",
    "middle": "middle",
    "last": "last",
    "draft": "draft",
    "prompt": "prompt",
    "finished": "done",
}
FACE = Path(__file__).resolve().parents[1] / "assets/fonts"
NIGHT = "#0b101e"
MINT = "#68e1c3"
WHITE = "#f1f6ff"
AMBER = "#ffcc88"
LILAC = "#bab5fb"
MUTE = "#aabbd4"
TITLE = "Сверка ведомости"
WIDTH, HEIGHT = 1600, 900
FPS = 15


def put(draw, xy, s, size, color=WHITE, bold=False):
    font = ImageFont.truetype(
        str(FACE / ("NotoSans-Bold.ttf" if bold else "NotoSans-Regular.ttf")), size
    )
    if xy[0] + draw.textlength(s, font=font) > WIDTH - 16:
        raise ValueError(s)
    draw.text(xy, s, fill=color, font=font, anchor="lt")


def caption(draw, text, y):
    words = text.split()
    line = ""
    font = ImageFont.truetype(str(FACE / "NotoSans-Regular.ttf"), 24)
    for word in words:
        test = (line + " " + word).strip()
        if draw.textlength(test, font=font) > 395:
            put(draw, (1168, y), line, 24)
            y += 36
            line = word
        else:
            line = test
    put(draw, (1168, y), line, 24)


def panel(path, stage, index, ms, checkpoints, driver):
    src = Image.open(path).convert("RGB")
    assert src.size == (1120, 870)
    canvas = Image.new("RGB", (WIDTH, HEIGHT), NIGHT)
    canvas.paste(src, (15, 15))
    d = ImageDraw.Draw(canvas)
    d.rounded_rectangle((14, 14, 1135, 885), radius=5, outline="#334664", width=1)
    put(d, (1168, 40), "WINDOWS SERVER 2025", 16, MINT, True)
    put(d, (1168, 82), TITLE, 32, WHITE, True)
    put(d, (1168, 138), "Shiro   /   128 строк   /   33 показателя", 18, MUTE)
    d.line((1168, 195, 1566, 195), fill="#334664", width=2)
    if stage == "scan":
        half = checkpoints // 2
        if index < half:
            title = f"Чтение    {index + 1} из {half}"
            desc = "Shiro прокручивает список. Для модели нужны только фрагменты с целыми строками."
        else:
            title = f"Повтор    {index - half + 1} из {half}"
            desc = "Shiro сверяет страницы в обратном порядке. Если изображение изменится, выбор отменится."
    else:
        title, desc = LABELS[stage]
    put(d, (1168, 228), title, 25, MINT, True)
    caption(d, desc, 290)
    d.line((1168, 500, 1566, 500), fill="#334664", width=2)
    put(d, (1168, 533), "ИСТОЧНИК ДЕЙСТВИЯ", 16, LILAC, True)
    actor = (
        "Shiro  ·  чтение и сверка"
        if stage in ("scan", "finished")
        else "Тестовый драйвер"
    )
    put(d, (1168, 577), actor, 23, WHITE, True)
    if driver:
        text = driver["label"]
        if text.startswith("Сверь заказы"):
            text = "Ввести задание"
        put(d, (1168, 632), text, 20, AMBER, True)
    elif stage == "scan":
        put(d, (1168, 632), "Без участия драйвера", 20, MUTE)
    elif stage == "finished":
        put(d, (1168, 632), "Письмо осталось на диске", 20, MINT)
    d.line((1168, 716, 1566, 716), fill="#334664", width=2)
    put(
        d,
        (1168, 753),
        f"Кадр на {(ms / 1000):.3f} с".replace(".", ","),
        20,
        WHITE,
        True,
    )
    put(d, (1168, 803), "Монтаж с паузами для чтения", 17, MUTE)
    put(d, (1168, 841), "Учебный CSV   ·   голос отключён", 17, MUTE)
    return canvas


def save(folder, prefix):
    report = verify(folder)
    assert report["transport"] in {
        "Win32 PrintWindow", "Win32 WM_PRINTCLIENT", "Win32 PrintWindow + WM_PRINTCLIENT"
    }
    events = json.loads((folder / "route.json").read_bytes())["events"]
    start = [i for i, e in enumerate(events) if e["kind"] == "frame"]
    frames = [
        (
            events[i],
            next(
                (e["detail"] for e in events[i + 1 : j] if e["kind"] == "driver"), None
            ),
        )
        for i, j in zip(start, start[1:] + [len(events)], strict=True)
    ]
    scans = 0
    with subprocess.Popen(
        [
            "ffmpeg",
            "-v",
            "error",
            "-n",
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
            "-threads",
            "1",
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            "16",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(prefix) + ".mp4",
        ],
        stdin=subprocess.PIPE,
    ) as process:
        try:
            for item, driver in frames:
                stage = item["detail"]["stage"]
                frame = folder / item["detail"]["file"]
                if stage in COPY:
                    shutil.copyfile(frame, str(prefix) + "-" + COPY[stage] + ".png")
                base = panel(
                    frame, stage, scans, item["ms"], report["scan_captures"], driver
                )
                scans += int(stage == "scan")
                count = {
                    "scan": 14,
                    "draft": 54,
                    "selected": 40,
                    "last": 42,
                    "finished": 42,
                }.get(stage, 29)
                plain = base.tobytes()
                for j in range(count):
                    if driver and j >= count - 7:
                        context = base.copy()
                        draw = ImageDraw.Draw(context)
                        x = driver["x"] + 15
                        y = driver["y"] + 15
                        r = 9 + (j + 7 - count) * 3
                        draw.ellipse(
                            (x - r, y - r, x + r, y + r), outline=AMBER, width=3
                        )
                        draw.ellipse((x - 3, y - 3, x + 3, y + 3), fill=AMBER)
                        raw = context.tobytes()
                    else:
                        raw = plain
                    process.stdin.write(raw)
        finally:
            process.stdin.close()
        if process.wait() != 0:
            raise ValueError("Ошибка кодирования")
    output = folder / "Сверка Shiro"
    with ZipFile(str(prefix) + ".zip", "x", compression=ZIP_DEFLATED) as z:
        for path in [
            folder / "Партии.csv",
            output / "Партии — сверка.xlsx",
            output / "Черновик сверки 01.eml",
        ]:
            z.write(path, "Учебные файлы/" + path.name)
        mail = BytesParser(policy=policy.default).parsebytes(path.read_bytes())
        z.writestr(
            "Вложение письма/Сверка.xlsx",
            next(mail.iter_attachments()).get_payload(decode=True),
        )
        z.writestr(
            "Результат проверки.json",
            json.dumps(report, ensure_ascii=False, indent=2).encode(),
        )
        z.writestr(
            "Прочти меня.txt",
            (
                "Учебная ведомость, данные вымышлены.\r\n"
                "Для проверки открой книгу Партии — сверка.xlsx. На листе «Данные» 128 строк, на листе «Сверка» три показателя.\r\n"
                "Черновик EML сохранён локально. Получателя нет. Письмо не отправлялось.\r\n"
                "В отдельной папке лежит точная копия его единственного вложения с двумя расхождениями.\r\n"
            ).encode("utf-8-sig"),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("prefix", type=Path)
    args = parser.parse_args()
    save(args.folder, args.prefix)
