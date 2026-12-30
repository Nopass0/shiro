"""Present a Windows lesson trace at reading speed. Frames are original PrintWindow captures."""

from __future__ import annotations

import argparse
import json
import subprocess
from functools import lru_cache
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

BG = "#0B1220"
HI = "#5CE8CE"
ACCENT = "#93C9FC"
SOFT = "#ADBFD6"
WARN = "#FFD083"
FG = "#F0F6FF"
PANEL = "#182639"
CASES = [
    ("Ника", "Рязань", "Новая карточка"),
    ("Илья", "Орёл", "Поля переставлены"),
    ("Роза", "Ростов-на-Дону", "Длинное значение"),
    ("Жанна", "Киров", "Фокус ушёл в «Город»"),
    ("Никита", "Омск", "Поле уже занято"),
    ("Лидия", "Пенза", "Окно приняло только «Ли»"),
]
STOPS = [
    ("Смена фокуса", "Имя писать в город нельзя."),
    ("Чужое значение", "Существующий текст сохранён."),
    ("Слово обрезано", "Без повтора. Требуется проверка."),
]
W, H = 1280, 720


@lru_cache
def font(n, bold):
    return ImageFont.truetype("DejaVuSans" + ("-Bold" if bold else "") + ".ttf", n)


def check(folder):
    data = json.loads((folder / "trace.json").read_text(encoding="utf-8"))
    assert len(data) == 6
    for i, (case, (name, city, _)) in enumerate(zip(data, CASES, strict=True)):
        values = [name, city, f"{name}, {city}"]
        actual = (
            f"3|{name}|{city}|{values[2]}"
            if i < 3
            else ["1|||", "1|Другое значение||", "1|Ли||"][i - 3]
        )
        assert case["test"] == i and case["observed"] == actual
        assert (folder / f"judge-{i}.txt").read_text(encoding="utf-8") == actual
        assert len(case["actions"]) in ([6] if i < 3 else [2] if i == 5 else [1, 2])
        assert case["native_checks"] == (3 if i < 3 else 0)
        assert bool(case["stop"]) == (i >= 3)
        if "request" in case:
            read = case["actions"][0]["read"]
            assert len(read) == 4 and read[0][0] == case["request"]
            assert len(case["baseline"]) == 3
            assert all(
                a == b and c == 3 and d != 3
                for (a, c), (b, d) in zip(read[1:], case["baseline"], strict=True)
            )
        for k, event in enumerate(case["actions"]):
            if "request" in case:
                assert event["source"] in {"joint", "tokens"}
                if k:
                    assert not event["read"]
            op = event["proposal"]
            assert event["step"] == k
            assert event["network_goals"] and set(event["network_goals"]) == {3}
            assert op["label"] == ["Имя", "Город", "Подпись"][k // 2]
            assert op["op"] == (2 if k % 2 == 0 else 4)
            if k % 2:
                assert op["arg"] == values[k // 2] and op["proof"] == "lesson-edit"
            else:
                assert op["proof"] == "uia" and all(0 < x < 1 for x in op["point"])
    return data


def panel(folder, case, step):
    index = case["test"]
    actions = case["actions"]
    name, city, heading = CASES[index]
    event = actions[step - 1] if step else None
    stopped = step == len(actions) and index >= 3
    color = WARN if stopped else HI
    image = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(image)

    def write(x, y, s, size=20, ink=FG, bold=False, end=1251):
        while d.textlength(s, font=font(size, bold)) > end - x:
            size -= 1
        assert size >= 14, s
        d.text((x, y), s, font=font(size, bold), fill=ink, anchor="lt")

    direct = case.get("request")
    title = (
        "ОДНА ПРОСЬБА БЕЗ СОХРАНЁННОГО НАВЫКА"
        if direct
        else "ОБУЧЕНИЕ ПО ДВУМ ПРИМЕРАМ"
    )
    write(35, 24, "ШИ́РО     /     " + title, 15, HI, True)
    write(35, 59, heading, 32, FG, True)
    write(818, 28, "WINDOWS SERVER 2025     •     WINFORMS", 15, SOFT, True)
    for j in range(6):
        x = 818 + j * 71
        d.rounded_rectangle(
            (x, 69, x + 61, 75), 3, fill=color if j == index else "#293C54"
        )
    d.rounded_rectangle((25, 116, 768, 659), 18, fill="#182639")
    with Image.open(folder / f"frame-{index}-{step}.png") as frame:
        assert frame.width < 727 and frame.height < 532
        x = 397 - frame.width // 2
        y = 385 - frame.height // 2
        image.paste(frame, (x, y))
        if event and event["proposal"]["op"] == 2:
            px, py = event["proposal"]["point"]
            px, py = round(px * frame.width) + x, round(py * frame.height) + y
            d.ellipse((px - 17, py - 17, px + 17, py + 17), outline="#146B71", width=5)
            d.ellipse((px - 16, py - 16, px + 16, py + 16), outline=HI, width=3)
            d.ellipse((px - 4, py - 4, px + 4, py + 4), fill="#146B71")
    d.rounded_rectangle((792, 116, 1252, 659), 18, fill="#142134")
    if direct:
        write(818, 135, f"ПРОСЬБА    {index + 1}  /  6", 15, SOFT, True)
        import textwrap

        lines = textwrap.wrap(
            direct, width=39, break_long_words=False, break_on_hyphens=False
        )
        assert len(lines) <= 5
        for j, line in enumerate(lines):
            write(818, 160 + 20 * j, line, 16, FG, False, 1231)
    else:
        write(818, 139, f"КАРТОЧКА    {index + 1}  /  6", 15, SOFT, True)
        write(818, 176, f"{name}   •   {city}", 24, FG, True, 1232)
        write(818, 226, "Имя + запятая + город → подпись", 17, SOFT)
    d.line((818, 261, 1224, 261), fill="#2E435F", width=1)
    for j, lab in enumerate(["Имя", "Город", "Подпись"]):
        top = 289 + 44 * j
        state = 0 if not step or step <= j * 2 else 2 if step >= 2 * j + 2 else 1
        blocked = stopped and j == 0
        message = "остановка" if blocked else ["ожидает", "щелчок", "проверено"][state]
        ink = WARN if blocked else [SOFT, ACCENT, HI][state]
        write(818, top, lab, 20, FG, True)
        write(1040, top, message, 19, ink, True)
    d.line((818, 425, 1224, 425), fill="#2E435F", width=1)
    if stopped:
        summary, detail = STOPS[index - 3]
    elif not event:
        summary, detail = "Проверяю окно", "Читаю доступные элементы заново."
    elif step == 6:
        summary, detail = "Все 3 поля верны", "Подпись подтверждена самим полем."
    elif step % 2:
        summary, detail = (
            "Щелчок",
            "По координатам поля «" + event["proposal"]["label"] + "»",
        )
    else:
        summary, detail = "Ввод подтверждён", "«" + event["proposal"]["arg"] + "»"
    write(818, 451, summary, 24, color, True, 1226)
    write(818, 495, detail, 19, FG, False, 1226)
    if event:
        write(
            818,
            562,
            "Разбор и план" if direct and step == 1 else "Следующий шаг",
            17,
            SOFT,
        )
        write(
            1082,
            562,
            f"{event['decision_us'] / 1000:.2f} мс".replace(".", ","),
            19,
            FG,
            True,
        )
        write(818, 599, "Вызов Windows", 17, SOFT)
        write(
            1082,
            599,
            f"{event['perform_us'] / 1000:.1f} мс".replace(".", ","),
            19,
            FG,
            True,
        )
    else:
        write(818, 582, "Веса планировщика загружены", 19, HI)
    write(
        34,
        680,
        "Кадры реального окна. Показ замедлен. Кольцо отмечает координаты щелчка из журнала.",
        17,
        SOFT,
    )
    return image


def main():
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("folder", type=Path)
    args.add_argument("name", type=Path)
    a = args.parse_args()
    rows = check(a.folder)
    cmd = [
        "ffmpeg",
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-nostdin",
        "-f",
        "rawvideo",
        "-s",
        f"{W}x{H}",
        "-pix_fmt",
        "rgb24",
        "-r",
        "20",
        "-i",
        "pipe:0",
        "-an",
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-threads",
        "2",
        "-pix_fmt",
        "yuv420p",
        "-crf",
        "15",
        "-movflags",
        "+faststart",
        str(a.name.with_suffix(".mp4")),
    ]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
        try:
            for i in (0, 1, 3, 4, 5, 2):
                row = rows[i]
                for step in range(len(row["actions"]) + 1):
                    frame = panel(a.folder, row, step)
                    if (i, step) in ((0, 1), (2, 6), (5, 2)):
                        frame.save(f"{a.name}-{i}-{step}.png")
                    count = (
                        35 if step == len(row["actions"]) else 17 if not step else 12
                    )
                    binary = frame.tobytes()
                    for _ in range(count):
                        proc.stdin.write(binary)
        finally:
            proc.stdin.close()
    if proc.returncode:
        raise RuntimeError("encoding failed")


if __name__ == "__main__":
    main()
