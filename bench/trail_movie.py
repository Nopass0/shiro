"""Render actual unedited Windows app frames beside a trace, with longer display times."""

import argparse
import json
import subprocess
from pathlib import Path
from statistics import median

NAMES = [
    (
        "Одна цель",
        ("Проверяю знак", "на каждой странице."),
        ("Окно получило", "один точный клик."),
    ),
    (
        "Перестановка",
        ("Сначала найду", "совпадение."),
        ("Новая позиция.", "Один точный клик."),
    ),
    ("Пустой поиск", ("Проверю все", "12 страниц."), ("Цели нет.", "Ноль нажатий.")),
    (
        "Две копии",
        ("Сравниваю", "похожие силуэты."),
        ("Два совпадения.", "Ноль нажатий."),
    ),
]


def audit(trace):
    rows = trace["runs"]
    assert len(rows) == 14 and all(r["ok"] for r in rows)
    assert [r["state"] for r in rows] == [
        "Found",
        "Found",
        "Absent",
        "Uncertain",
        "Found",
        "Found",
        "Absent",
        "Uncertain",
        "Found",
        "Found",
        "Found",
        "Found",
        "Stopped",
        "Stopped",
    ]
    for i, r in enumerate(rows):
        assert r["clicks"] == int(r["state"] == "Found")
        assert (r["mark"] is not None) == bool(r["clicks"])
        frames = [v for v in trace["frames"] if v["run"] == i]
        assert frames[-1]["stage"] == "result"
        assert sum(v["stage"] == "scan" for v in frames) == r["checks"]
        assert sum(v["stage"] == "cancel" for v in frames) == int(r["invalidated"])
        assert [v["wheels"] for v in frames] == sorted(v["wheels"] for v in frames)
    # Time of the previous prediction is present from the next capture.
    t = [
        v["latency_us"]
        for v in trace["frames"]
        if v["stage"] in ("scan", "result") and v["checks"] and v["run"] < 12
    ]
    assert len(t) == sum(r["checks"] for r in rows[:12])
    return {
        "runs": len(rows),
        **{
            k: sum(r[k] for r in rows)
            for k in ("wheels", "clicks", "checks", "invalidated")
        },
        "first_twelve_checks": len(t),
        "median_us": median(t),
        "p95_us": sorted(t)[int(0.95 * len(t))],
        "first_four_ms": [
            round((q[-1] - q[0]) / 1000, 3)
            for i in range(4)
            if (q := [v["time_us"] for v in trace["frames"] if v["run"] == i])
        ],
    }


def timeline(folder, trace, out):
    from PIL import Image, ImageDraw, ImageFont

    W, H = 1280, 720
    navy = "#102239"
    ink = "#f9fafc"
    cyan = "#82eacf"
    mute = "#b2c4d3"
    fonts = {}

    def font(n, bold=False):
        path = "DejaVuSans" + ("-Bold" if bold else "") + ".ttf"
        if (n, bold) not in fonts:
            fonts[n, bold] = ImageFont.truetype(path, n)
        return fonts[n, bold]

    proc = subprocess.Popen(
        [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-nostdin",
            "-y",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{W}x{H}",
            "-r",
            "25",
            "-i",
            "pipe:0",
            "-an",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-preset",
            "veryfast",
            "-crf",
            "14",
            "-threads",
            "2",
            "-movflags",
            "+faststart",
            str(out),
        ],
        stdin=subprocess.PIPE,
    )
    for i, (title, base, done) in enumerate(NAMES):
        steps = [v for v in trace["frames"] if v["run"] == i]
        changed = False
        for j, v in enumerate(steps):
            stage = v["stage"]
            img = Image.new("RGB", (W, H), navy)
            draw = ImageDraw.Draw(img)

            def line(x, y, s, n, c=ink, b=False, draw=draw):
                assert draw.textlength(s, font=font(n, b)) + x <= W - 10, s
                draw.text((x, y), s, font=font(n, b), fill=c, anchor="lt")

            line(28, 24, "SHIRO    /    WINDOWS", 19, cyan, True)
            line(902, 24, f"УПРАЖНЕНИЕ    {i + 1}   /   4", 17, mute, True)
            frame = Image.open(folder / v["image"]).convert("RGB")
            assert frame.size == (820, 588)
            img.paste(frame, (28, 66))
            line(902, 95, title, 31, ink, True)
            interval = (v["time_us"] - steps[0]["time_us"]) / 1000
            line(902, 154, f"{interval:.1f} мс".replace(".", ","), 32, cyan, True)
            line(902, 201, "с первого кадра", 19, mute)
            if stage == "cancel":
                changed = True
                note = ("Цель сместилась.", "Отменяю нажатие.")
            elif stage == "result":
                note = done
            elif stage == "verify":
                note = ("Сверяю ещё раз.", "Позиция та же.")
            elif changed:
                note = ("Ищу заново", "в новом кадре.")
            else:
                note = base
            for k, s in enumerate(note):
                line(902, 278 + k * 36, s, 25, cyan if stage == "cancel" else ink, True)
            for k, (key, value) in enumerate(
                [
                    ("Страница", str(v["page"]) + " / 12"),
                    ("Прокрутки", v["wheels"]),
                    ("Нажатия", v["clicks"]),
                ]
            ):
                y = 427 + 65 * k
                draw.line((902, y - 16, 1247, y - 16), fill="#32485d")
                line(902, y, key, 20, mute)
                draw.text(
                    (1247, y), str(value), anchor="rt", font=font(23, True), fill=ink
                )
            for a in range(12):
                draw.rectangle(
                    (902 + a * 29, 628, 926 + a * 29, 635),
                    fill=cyan if a < v["page"] else "#35465a",
                )
            line(
                28,
                678,
                "Кадры из окна тренажёра  •  Показ замедлен  •  Время взято из журнала Windows",
                18,
                mute,
            )
            count = {"scan": 6, "cancel": 38, "verify": 18, "result": 41}[stage]
            if j == 0 or changed and stage == "scan":
                count = 18
            if stage == "scan" and steps[j + 1]["stage"] == "cancel":
                count = 22
            proc.stdin.write(img.tobytes() * count)
    proc.stdin.close()
    assert proc.wait() == 0


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("--video", type=Path)
    a = p.parse_args()
    obj = json.loads((a.folder / "trace.json").read_text())
    print(json.dumps(audit(obj), indent=2))
    if a.video:
        timeline(a.folder, obj, a.video)
