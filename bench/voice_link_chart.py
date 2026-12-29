"""Plot the two measured pitch contours and aggregate dialogue results."""

from __future__ import annotations

import argparse
import html
import json
from pathlib import Path

import numpy as np
import soundfile as sf

from bench.voice_chart import BLUE, GREEN, INK, LINE, MUTED, PAPER, WHITE, number
from bench.voice_continuity import levels, mono, pitch_track, runs


def draw(report, folder, index):
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1350" height="1090" viewBox="0 0 1350 1090">'
    ]

    def box(x, y, w, h, fill, r=0):
        svg.append(
            f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" fill="{fill}"/>'
        )

    def txt(x, y, value, size=20, color=INK, bold=False, anchor="start"):
        weight = 700 if bold else 400
        svg.append(
            f'<text x="{x}" y="{y}" fill="{color}" font-family="DejaVu Sans" font-weight="{weight}" text-anchor="{anchor}" font-size="{size}">{html.escape(value)}</text>'
        )

    def line(x, y, u, v, color=LINE):
        svg.append(f'<line x1="{x}" y1="{y}" x2="{u}" y2="{v}" stroke="{color}"/>')

    names = ("profile2", "profile3")
    colors = (BLUE, GREEN)
    rows = [report["rows"][k][index - 1] for k in names]
    summaries = [report["all"][k] for k in names]
    a = summaries[0]
    box(0, 0, 1350, 1090, PAPER)
    box(0, 0, 1350, 147, INK)
    txt(
        56, 49, "SHIRO     /     СИНТЕЗ РЕЧИ     /     ПРОФИЛЬ  03", 21, "#A8F0D4", True
    )
    txt(55, 109, "Переход между двумя предложениями", 44, WHITE, True)
    txt(
        58,
        191,
        f"Контрольный набор    ·    {a['cases']} текстов    ·    {a['words']} слов    ·    один поток CPU    ·    Linux    ·    24 кГц",
        23,
        MUTED,
    )
    box(44, 217, 1262, 492, WHITE, 18)
    txt(71, 263, "«" + rows[0]["text"] + "»", 24, INK, True)
    tracks = []
    for name in names:
        x, sr = sf.read(folder / f"{index:02}-{name}.wav", dtype="float32")
        if x.ndim != 1 or sr != 24000 or x[-4800:].any():
            raise ValueError("expected listening copy")
        pcm = mono(x[:-4800], sr)
        tracks.append(pitch_track(pcm, levels(pcm)[1]))
    maxt = np.ceil(max(map(len, tracks)) / 50) * 0.5
    left, right = 220, 1240
    for i, (f, row, colour) in enumerate(zip(tracks, rows, colors, strict=True)):
        top = 302 + i * 191
        mark = row["junctions"][0]
        at = left + mark["ms"] / 1000 / maxt * (right - left)
        box(at - 24, top - 6, 48, 153, "#F1F4F9", 6)
        txt(73, top + 43, f"Профиль 0{i + 2}", 17, colour, True)
        txt(73, top + 82, number(abs(mark["step_st"]), 2), 30, colour, True)
        txt(73, top + 107, "полутонов", 16, MUTED)

        def height(hz, top=top):
            return top + (460 - hz) / 370 * 148

        for hz in (100, 200, 300, 400):
            y = height(hz)
            line(left, y, right, y)
            txt(left - 11, y + 5, str(hz), 15, MUTED, False, "end")
        txt(left - 11, top - 3, "Гц", 14, MUTED, False, "end")
        for t in np.arange(0, maxt + 0.01, 0.5):
            x = left + t / maxt * (right - left)
            line(x, top, x, top + 144)
            if i:
                txt(x, top + 168, number(t, 1), 15, MUTED, False, "middle")
        valid = np.isfinite(f) & (f >= 120) & (f < 450)
        for s, e in runs(valid):
            if e - s < 2:
                continue
            points = " ".join(
                f"{left + (j + 2) / 100 / maxt * (right - left):.1f},{height(f[j]):.1f}"
                for j in range(s, e)
            )
            svg.append(
                f'<polyline points="{points}" fill="none" stroke="{colour}" stroke-width="3" stroke-linecap="round" stroke-linejoin="round"/>'
            )
        txt(
            at,
            top - 7,
            f"{number(mark['left_hz'])} → {number(mark['right_hz'])} Гц",
            16,
            colour,
            True,
            "middle",
        )
    txt(1260, 661, "с", 16, MUTED)
    txt(
        73,
        691,
        "Серым отмечена граница фраз. Разрывы контура означают, что алгоритм не смог уверенно измерить высоту.",
        17,
        MUTED,
    )
    box(44, 732, 1262, 226, WHITE, 18)
    cols = (74, 389, 575, 752, 1007, 1259)
    headings = (
        "По всем текстам",
        "Скачок",
        "Размах",
        "HNR",
        "Провалы",
        "Ошибки T-One¹",
    )
    subheads = ("", "полутонов", "полутонов", "дБ", "за весь набор", "за весь набор")
    for j, x in enumerate(cols):
        align = "start" if j == 0 else "end"
        txt(x, 776, headings[j], 21, INK, True, align)
        txt(x, 798, subheads[j], 15, MUTED, False, align)
    for i, (s, c) in enumerate(zip(summaries, colors, strict=True)):
        y = 852 + i * 66
        line(68, y - 35, 1270, y - 35)
        values = (
            f"Профиль 0{i + 2}",
            number(s["junctions"]["all"]["step_st"][0], 2),
            number(s["medians"]["span_st"], 2),
            number(s["medians"]["hnr_db"], 2),
            str(s["break_count"]),
            f"{s['errors']} / {s['errors_220']}",
        )
        for j, x in enumerate(cols):
            txt(x, y, values[j], 22, c, True, "start" if j == 0 else "end")
    txt(
        57,
        993,
        "Скачок, размах и отношение гармоник к шуму приведены по медиане. Провал — короткая потеря периодичности.",
        18,
        MUTED,
    )
    txt(
        57,
        1024,
        "¹ Слева указан результат для исходного звука, справа для распознавания с отступом 220 мс перед началом.",
        18,
        MUTED,
    )
    txt(
        57,
        1055,
        "Естественность речи и точность эмоций оценивают слушатели.",
        18,
        MUTED,
    )
    svg.append("</svg>")
    return "\n".join(svg)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--report", type=Path, default=Path("reports/voice_link_reading.json")
    )
    p.add_argument("--audio", type=Path, required=True)
    p.add_argument("--index", type=int, default=4)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    svg = draw(
        json.loads(args.report.read_text(encoding="utf8")), args.audio, args.index
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.out.suffix == ".svg":
        args.out.write_text(svg, encoding="utf8")
    else:
        import cairosvg

        cairosvg.svg2png(bytestring=svg.encode("utf8"), write_to=str(args.out))


if __name__ == "__main__":
    main()
