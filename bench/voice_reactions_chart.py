"""Aligned reaction waveforms and measurements on the same set of utterances."""

from __future__ import annotations

import argparse
import html
import json
from pathlib import Path

import numpy as np
import soundfile as sf

from bench.voice_chart import BLUE, GREEN, INK, LINE, MUTED, PAPER, WHITE, number
from shira.vocos import HOP


def wave(path):
    x, sr = sf.read(path, dtype="int16")
    if x.ndim != 1 or sr != 24000 or len(x) <= 4800 or np.any(x[-4800:]):
        raise ValueError("expected a 24 kHz mono listening copy")
    return x[:-4800].astype(np.int32)


def draw(report, folder, index):
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1370 1080" width="1370" height="1080">'
    ]

    def box(x, y, w, h, fill, r=0):
        svg.append(
            f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" fill="{fill}"/>'
        )

    def txt(x, y, s, size=20, color=INK, bold=False, anchor="start"):
        weight = 700 if bold else 400
        svg.append(
            f'<text x="{x}" y="{y}" font-family="DejaVu Sans" font-weight="{weight}" fill="{color}" font-size="{size}" text-anchor="{anchor}">{html.escape(str(s))}</text>'
        )

    def line(x1, y1, x2, y2, color=LINE):
        svg.append(f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{color}"/>')

    pair = ("plain", "expressive")
    rows = [report["rows"][key][index - 1] for key in pair]
    a, b = [wave(folder / f"{index:02}-{k}.wav") for k in pair]
    cuts = [r["opening_frames"] * HOP for r in rows]
    aa, bb = (z[k:] for z, k in zip((a, b), cuts, strict=True))
    if len(aa) != len(bb):
        raise ValueError("inconsistent gesture alignment")
    # The acoustic prior can be voiced late. Let the recordings show the
    # empirically observed convergence, independent of the analytical bound.
    changed = np.flatnonzero(abs(aa - bb) > 2)
    last = int(changed[-1] + 1) if changed.size else 0
    stable = round((len(aa) - last) / 24)
    if stable < 200:
        raise ValueError("unexpected waveform divergence")
    left, right = 211, 1277
    origin = (max(cuts) // 4800 + 1) * 4800
    end = int(np.ceil(len(aa) / 9600)) * 9600
    scale = (right - left) / (origin + end)
    join = left + origin * scale
    match = left + (origin + last) * scale
    box(0, 0, 1370, 1080, PAPER)
    box(0, 0, 1370, 147, INK)
    txt(54, 47, "SHIRO     /     РЕАКЦИИ В РЕЧИ     /     24 кГц", 21, "#A8F0D4", True)
    txt(53, 111, "Что слышно до первого слова", 45, WHITE, True)
    txt(59, 195, "«" + rows[0]["text"] + "»", 26, INK, True)
    box(44, 227, 1282, 468, WHITE, 18)
    txt(
        72, 272, "Один текст и одинаковое начальное состояние генератора", 22, INK, True
    )
    txt(
        72,
        307,
        "Кривые совмещены в точке перехода от междометия к продолжению речи.",
        19,
        MUTED,
    )
    box(left, 348, join - left, 229, "#EFF3FA", 6)
    box(join, 348, match - join, 229, "#FFF2DF")
    box(match, 348, right - match, 229, "#E8F7F1", 6)
    txt((left + join) / 2, 338, "Начало", 16, BLUE, True, "middle")
    txt(
        (match + right) / 2,
        338,
        f"Совпадение в пределах 2 ед. PCM16 на последних {number(stable / 1000, 2)} с",
        16,
        GREEN,
        True,
        "middle",
    )
    for k in range(0, end + 1, 9600):
        p = join + k * scale
        line(p, 348, p, 577, "#D4E0DE")
        txt(p, 606, number(k / 24000, 1), 15, MUTED, False, "middle")
    txt(right + 20, 606, "с", 16, MUTED)
    norm = 43 / max(np.abs(a).max(), np.abs(b).max())
    for j, (x, cut, name, c) in enumerate(
        zip((a, b), cuts, ("Чтение", "Реакция"), (BLUE, GREEN), strict=True)
    ):
        y = 405 + 111 * j
        txt(74, y - 3, name, 20, c, True)
        txt(74, y + 25, f"{round(cut / 24)} мс", 18, MUTED)
        line(left, y, right, y)
        start = join - cut * scale
        size = max(1, round(1 / scale))
        borders = np.arange(0, len(x), size)
        px = start + borders * scale
        top = y - np.maximum.reduceat(x, borders) * norm
        bottom = y - np.minimum.reduceat(x, borders) * norm
        points = " ".join(
            f"{t:.1f},{z:.1f}"
            for t, z in zip(np.r_[px, px[::-1]], np.r_[top, bottom[::-1]], strict=True)
        )
        svg.append(f'<polygon points="{points}" fill="{c}"/>')
    line(join, 348, join, 577, INK)
    txt(
        72,
        640,
        "Песочным цветом отмечен переход. Длина зависит от начала первого звонкого звука и контекста вокодера.",
        18,
        MUTED,
    )
    txt(
        72,
        670,
        "В каждом участке показаны минимум и максимум сигнала. Масштаб громкости у обеих записей одинаков.",
        18,
        MUTED,
    )
    box(44, 719, 1282, 221, WHITE, 18)
    txt(70, 761, "На 24 парах", 21, INK, True)
    cols = (366, 608, 854, 1090, 1285)
    for x, name, unit in zip(
        cols,
        ("Тембр", "Переход¹", "Пауза¹", "Ошибки²", "Старт"),
        ("CAM++", "полутонов", "мс", "на 174 слова", "мс"),
        strict=True,
    ):
        txt(x, 761, name, 21, INK, True, "end")
        txt(x, 785, unit, 16, MUTED, False, "end")
    junc = report["paired_marks"]
    for j, (key, name, c) in enumerate(
        zip(pair, ("Чтение", "Реакция"), (BLUE, GREEN), strict=True)
    ):
        s = report["summary"][key]
        y = 844 + j * 62
        line(68, y - 37, 1291, y - 37)
        txt(70, y, name, 21, c, True)
        values = (
            number(s["medians"]["timbre"], 3),
            number(junc["step_st"]["medians"][j], 2),
            number(junc["unvoiced_ms"]["medians"][j]),
            s["content_errors"],
            number(s["speed"]["first_ms"][0]),
        )
        for x, v in zip(cols, values, strict=True):
            txt(x, y, v, 22, c, True, "end")
    txt(
        58,
        980,
        "¹ Медианы для 22 сравнимых переходов. Пауза учитывает все кадры без устойчивого основного тона.",
        18,
        MUTED,
    )
    txt(
        58,
        1010,
        "² T-One распознавал слова после междометия. Старт измерен после загрузки на одном потоке CPU в Linux.",
        18,
        MUTED,
    )
    txt(
        58,
        1040,
        "Восемь вариантов реакций обучены на восьми коротких фрагментах. Отдельных новых исполнений в тесте нет.",
        18,
        MUTED,
    )
    svg.append("</svg>")
    return "\n".join(svg)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--report", type=Path, default=Path("reports/voice_reactions_eval.json")
    )
    parser.add_argument("--audio", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--index", type=int, default=1)
    args = parser.parse_args()
    svg = draw(
        json.loads(args.report.read_text(encoding="utf8")), args.audio, args.index
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.out.suffix == ".svg":
        args.out.write_text(svg, encoding="utf8")
    else:
        import cairosvg

        cairosvg.svg2png(bytestring=svg.encode(), write_to=str(args.out))


if __name__ == "__main__":
    main()
