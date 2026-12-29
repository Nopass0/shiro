"""Render the offline voice report and the actual paired pitch tracks."""

from __future__ import annotations

import argparse
import html
import json
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

from bench.voice_continuity import levels, pitch_track

INK = "#182544"
MUTED = "#4D5D76"
LINE = "#D5DEEB"
GREEN = "#08745B"
BLUE = "#414BA3"
PAPER = "#F3F6FB"
WHITE = "#FFFFFF"
COLORS = (MUTED, BLUE, GREEN)


def number(x, places=0):
    return f"{x:.{places}f}".replace(".", ",")


def create(report, audio, index):
    lines = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1300" height="1080" viewBox="0 0 1300 1080">'
    ]

    def box(x, y, w, h, color, r=0):
        lines.append(
            f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" fill="{color}"/>'
        )

    def label(x, y, text, size=21, color=INK, bold=False, anchor="start"):
        weight = 700 if bold else 400
        lines.append(
            f'<text x="{x}" y="{y}" font-family="DejaVu Sans, sans-serif" font-size="{size}" font-weight="{weight}" text-anchor="{anchor}" fill="{color}">{html.escape(text)}</text>'
        )

    def rule(x, y, x2, y2, color=LINE, stroke=1):
        lines.append(
            f'<line x1="{x}" x2="{x2}" y1="{y}" y2="{y2}" stroke="{color}" stroke-width="{stroke}"/>'
        )

    box(0, 0, 1300, 1080, PAPER)
    box(0, 0, 1300, 154, INK)
    label(
        58,
        49,
        "SHIRO     /     РУССКАЯ РЕЧЬ     /     ПРОФИЛЬ  02",
        20,
        "#A8F0D4",
        True,
    )
    label(55, 108, "Как меняется звучание голоса", 46, WHITE, True)
    q = report["summary"]
    s = q["candidate"]
    label(
        60,
        195,
        f"Реплик {s['cases']}  ·  слов {s['words']}  ·  24 кГц  ·  один поток CPU  ·  Linux  ·  без звуковой карты",
        22,
        MUTED,
    )
    box(38, 228, 1224, 277, WHITE, 20)
    columns = (70, 420, 620, 804, 1007, 1218)
    for x, text in zip(
        columns, ("Версия", "Тембр", "Размах F0", "HNR", "T-One", "Старт"), strict=True
    ):
        label(x, 266, text, 21, INK, True, "start" if x == 70 else "end")
    for x, text in zip(
        columns, ("", "CAM++", "полутонов", "дБ", "ошибок¹", "мс, p50"), strict=True
    ):
        label(x, 290, text, 16, MUTED, False, "start" if x == 70 else "end")
    for i, (title, k) in enumerate(
        (
            ("Старая  adv1", "adv1"),
            ("База  cl15", "cl15"),
            ("Новый профиль", "candidate"),
        )
    ):
        y = 346 + i * 61
        stats = q[k]
        med = stats["medians"]
        if i == 2:
            box(53, y - 38, 1194, 52, "#E7F7F1", 9)
        else:
            rule(65, y - 34, 1230, y - 34)
        values = (
            title,
            number(med["timbre"], 3),
            number(med["span_st"], 2),
            number(med["hnr_db"], 2),
            f"{stats['errors']} / {stats['errors_220']}",
            number(stats["speed"]["first_ms"][0]),
        )
        for x, value in zip(columns, values, strict=True):
            label(x, y, value, 23, COLORS[i], i == 2, "start" if x == 70 else "end")
    box(38, 523, 1224, 388, WHITE, 20)
    style, text = report["cases"][index - 1]
    label(68, 565, "Высота голоса в одной и той же фразе", 27, INK, True)
    label(69, 603, "«" + text + "»", 21, MUTED)
    tracks = []
    for k in ("cl15", "candidate"):
        x, sr = sf.read(audio / f"{index:02d}-{style}-{k}.wav", dtype="float32")
        if sr != 24000 or x.ndim != 1 or np.any(x[-4800:]):
            raise ValueError(
                "expected 24 kHz listening copy with 200 ms trailing padding"
            )
        x = resample_poly(x[:-4800], 2, 3)
        f0 = pitch_track(x, levels(x)[1])
        tracks.append(f0)
    scale = np.ceil(max(len(f) for f in tracks) / 50) * 0.5
    top, bottom, left, right = 638, 831, 132, 1214
    for f in (100, 200, 300, 400, 500):
        y = bottom - (f - 75) * (bottom - top) / 425
        rule(left, y, right, y)
        label(left - 12, y + 6, str(f), 16, MUTED, False, "end")
    label(54, 642, "Гц", 15, MUTED)
    for t in np.arange(0, scale + 0.1, 0.5):
        x = left + t * (right - left) / scale
        rule(x, top, x, bottom)
        label(x, bottom + 22, number(t, 1), 16, MUTED, False, "middle")
    for track, color in zip(tracks, (BLUE, GREEN), strict=True):
        for j, f in enumerate(track):
            if np.isfinite(f):
                x = left + (0.02 + 0.01 * j) * (right - left) / scale
                y = bottom - (f - 75) * (bottom - top) / 425
                lines.append(
                    f'<circle cx="{x:.2f}" cy="{y:.2f}" r="2.8" fill="{color}"/>'
                )
    for x, title, c in ((71, "База", BLUE), (200, "Профиль", GREEN)):
        box(x, 877, 22, 5, c, 2)
        label(x + 31, 886, title, 17, c, True)
    label(420, 886, "Без точек — нет надёжной оценки высоты", 17, MUTED)
    label(1225, 886, "Время, с", 17, MUTED, False, "end")
    label(
        57,
        951,
        "¹ Ошибки распознавания без отступа и с 220 мс тишины перед входом T-One.",
        20,
        INK,
    )
    label(
        57,
        989,
        "CAM++ измеряет сходство с голосом-образцом. HNR оценивает периодичность.",
        20,
        MUTED,
    )
    label(
        57,
        1027,
        "Естественность и эмоциональность речи требуют оценки слушателями.",
        20,
        MUTED,
    )
    lines.append("</svg>")
    return "\n".join(lines)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--report", type=Path, default=Path("reports/voice_holdout.json"))
    p.add_argument("--audio", type=Path, required=True)
    p.add_argument("--index", type=int, default=25)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    report = json.loads(a.report.read_text(encoding="utf8"))
    data = create(report, a.audio, a.index)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    if a.out.suffix == ".svg":
        a.out.write_text(data, encoding="utf8")
    else:
        import cairosvg

        cairosvg.svg2png(bytestring=data.encode("utf8"), write_to=str(a.out))


if __name__ == "__main__":
    main()
