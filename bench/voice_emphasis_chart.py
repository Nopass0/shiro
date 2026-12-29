"""Inspect the time-varying F0 and report the paired CPU test separately."""

from __future__ import annotations

import argparse
import html
import json
from pathlib import Path

import numpy as np
import soundfile as sf

from bench.voice_articulation import synthesize
from bench.voice_chart import BLUE, GREEN, INK, LINE, MUTED, PAPER, WHITE, number
from bench.voice_clock import BASE
from bench.voice_emphasis import active
from bench.voice_quality import EPS, _level, _mono, _tracks, measure

MODES = [
    ("neutral", "Ровно", MUTED),
    ("elated", "В восторге", GREEN),
    ("angry", "Сердито", "#B4422E"),
]
TEXT = "Нет, ты только посмотри, что здесь произошло!"


def track(x):
    """Use exactly the stable vowel-core selection in voice_quality.measure."""
    x = _mono(x, 24000)
    ref = max(float(np.percentile(_level(x), 90)), EPS)
    values, _ = _tracks(x, ref)
    f, rho, _, total, body = values[:5]
    selected = (body > max(ref * 0.05, 1.0e-8)) & (body > total * 0.5) & (rho >= 0.65)
    level = np.sqrt(np.clip(total / ref, 0, 1))
    return np.where(selected, f, np.nan), level


def draw(xsets, summary):
    out = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1420 906" width="1420" height="906">'
    ]

    def rect(x, y, w, h, fill, r=0):
        out.append(
            f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{fill}" rx="{r}"/>'
        )

    def text(x, y, value, size=16, fill=INK, bold=False, anchor="start"):
        weight = 700 if bold else 400
        label = html.escape(str(value))
        out.append(
            f'<text x="{x}" y="{y}" font-size="{size}" fill="{fill}" font-family="DejaVu Sans" text-anchor="{anchor}" font-weight="{weight}">{label}</text>'
        )

    def line(x, y, x1, y1, color=LINE):
        out.append(f'<path d="M{x} {y}L{x1} {y1}" stroke="{color}" fill="none"/>')

    rect(0, 0, 1420, 906, PAPER)
    text(46, 47, "ШИ́РО     /     ГОЛОС     /     CL15", 15, BLUE, True)
    text(46, 97, "Как меняется интонация одной фразы", 37, INK, True)
    text(46, 137, "«" + TEXT + "»", 23, MUTED)
    rect(40, 160, 1340, 458, WHITE, 20)
    text(66, 192, "Подача", 15, MUTED, True)
    text(288, 192, "Высота звучных участков, Гц", 15, MUTED, True)
    text(1185, 192, "Медиана и размах", 15, MUTED, True)
    width = 834
    left = 286
    for i, (label, title, c) in enumerate(MODES):
        x = xsets[label]
        metrics = measure(x)
        f, level = track(x)
        y = 218 + i * 121
        text(66, y + 40, title, 21, c, True)
        text(66, y + 71, number(metrics["seconds"], 2) + " с", 17, MUTED)
        for hz in (150, 250, 350, 450):
            a = y + (450 - hz) * 0.25
            line(left, a, left + width, a)
            if hz in (150, 350):
                text(left - 13, a + 5, hz, 13, MUTED, False, "end")
        for j in range(8):
            a = left + width * j / 7
            line(a, y, a, y + 78)
            if i == 2:
                text(a, y + 114, number(0.5 * j, 1) + " с", 13, MUTED, False, "middle")
        for j, hz in enumerate(f):
            a = left + width * (j * 0.01 + 0.025) / 3.5
            if np.isfinite(hz):
                b = y + (450 - hz) * 0.25
                out.append(f'<circle cx="{a:.1f}" cy="{b:.1f}" r="2.7" fill="{c}"/>')
            if j % 2 == 0:
                line(round(a), y + 93, round(a), round(y + 93 - 10 * level[j]), c)
        text(1185, y + 39, number(metrics["f0_hz"]) + " Гц", 27, c, True)
        text(1185, y + 68, number(metrics["span_st"], 1) + " полутона", 17, MUTED)
    rect(40, 633, 1340, 236, WHITE, 20)
    text(66, 672, "Отдельный тест на 24 новых фразах", 22, INK, True)
    text(66, 706, "Медиана по фразам", 16, MUTED)
    columns = [
        ("joy", "Радостно", BLUE),
        ("elated", "В восторге", GREEN),
        ("annoyed", "С досадой", BLUE),
        ("angry", "Сердито", "#B4422E"),
    ]
    line(65, 720, 1353, 720)
    for i, (k, title, c) in enumerate(columns):
        x = 615 + 210 * i
        text(x, 706, title, 17, c, True, "middle")
        m = summary[k]["medians"]
        text(x, 750, number(m["f0_hz"]) + " Гц", 19, INK, True, "middle")
        text(x, 782, number(m["span_st"], 1), 18, INK, False, "middle")
        text(x, 815, number(m["hnr_db"], 1), 18, INK, False, "middle")
    text(66, 750, "Основной тон", 18, INK)
    text(66, 782, "Размах от P10 до P90, полутонов", 18, INK)
    text(66, 815, "Отношение гармоник к шуму, дБ", 18, INK)
    text(
        66,
        848,
        "У точек один шаг равен 10 мс. Нижние полосы показывают силу звука. Пробелы между точками включают согласные.",
        15,
        MUTED,
    )
    out.append("</svg>")
    return "\n".join(out)


def run():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--report", type=Path, default=Path("reports/voice-emphasis.json")
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--base", type=Path, default=BASE)
    parser.add_argument("--models", type=Path, default=Path("models"))
    args = parser.parse_args()
    v = active(args.base, args.models)
    v.fast_cpu = False
    report = json.loads(args.report.read_text("utf8"))["synthesis"]
    args.out.mkdir(parents=True, exist_ok=True)
    signals = {}
    for mode, _, _ in MODES:
        x, _ = synthesize(v, TEXT, mode)
        signals[mode] = x
        sf.write(args.out / (mode + ".wav"), np.pad(x, (0, 6240)), 24000)
    svg = draw(signals, report["modes"])
    (args.out / "pitch.svg").write_text(svg, "utf8")


if __name__ == "__main__":
    run()
