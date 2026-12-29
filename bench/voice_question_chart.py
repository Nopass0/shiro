"""Synthesize one question in three deliveries and plot the actual waveforms.

CairoSVG is optional for PNG export. It is not imported by the client.
"""

from __future__ import annotations

import argparse
import html
from pathlib import Path

import numpy as np
import soundfile as sf

from bench.voice_articulation import synthesize
from bench.voice_clock import BASE
from bench.voice_emphasis import active
from bench.voice_expression_eval import Turn
from bench.voice_quality import STEP, _level, _tracks
from bench.voice_questions import descriptors, state
from shira.mel_clusters import Clusters

PROBE = "Ты правда сам это сделал? За одну минуту?"
MODES = ("surprised", "playful", "focused")
LABELS = ("С удивлением", "С улыбкой", "Сосредоточенно")
COLORS = ("#7554BF", "#AC4A28", "#137760")


def generate(base, models, audio):
    audio.mkdir(parents=True, exist_ok=True)
    v = active(base, models)
    v.clusters = Clusters.load(models / "voice_clusters.npz", v.identity)
    if v.clusters is None:
        raise ValueError("cl15 cluster profile required")
    examples = []
    for mode in MODES:
        delivery = state(mode, 0)
        rendered = []
        for name in ("before", "after"):
            v.questions = name == "after"
            x, _ = synthesize(Turn(v, delivery), PROBE)
            # Silence on demonstration files only. Compute metrics above and
            # below on the actual output buffers used by the player.
            sf.write(
                audio / f"139-question-{mode}-{name}.wav", np.pad(x, (0, 6240)), 24000
            )
            rendered.append(x)
        examples.append(rendered)
    return examples


def pitch(x):
    ref = max(1e-9, float(np.percentile(_level(x), 90)))
    (f, r, _, total, body, *_), _ = _tracks(x, ref)
    good = (
        (r >= 0.65)
        & (body > ref * 0.05)
        & (body > 0.5 * total)
        & (f >= 105)
        & (f <= 445)
    )
    ms = np.arange(len(f)) * STEP + 25
    return ms[good], f[good]


def number(v, places=0):
    return f"{v:.{places}f}".replace(".", ",")


def chart(examples):
    xml = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1440" height="1030" viewBox="0 0 1440 1030">'
    ]

    def rect(x, y, w, h, c, r=0):
        xml.append(
            f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" fill="{c}"/>'
        )

    def text(x, y, t, size=20, c="#122936", bold=False, anchor="start"):
        wt = "bold" if bold else "normal"
        xml.append(
            f'<text x="{x}" y="{y}" font-size="{size}" font-family="DejaVu Sans,sans-serif" fill="{c}" font-weight="{wt}" text-anchor="{anchor}">{html.escape(t)}</text>'
        )

    def line(x, y, a, b, c, w=1):
        xml.append(
            f'<line x1="{x}" y1="{y}" x2="{a}" y2="{b}" stroke="{c}" stroke-width="{w}"/>'
        )

    ink = "#112937"
    muted = "#4F6371"
    grid = "#DDE7EB"
    paper = "#F1F5F6"
    rect(0, 0, 1440, 1030, paper)
    rect(0, 0, 1440, 152, ink)
    text(
        52,
        46,
        "ШИ́РО    /    СИНТЕЗ РЕЧИ НА CPU    /    ИНТОНАЦИЯ ВОПРОСА",
        19,
        "#A1DCCD",
        True,
    )
    text(52, 110, "«" + PROBE + "»", 42, "white", True)
    text(54, 194, "Частота основного тона, Гц", 24, ink, True)
    line(736, 186, 780, 186, "#A4B3C3", 5)
    text(794, 194, "До", 20, muted)
    for i, c in enumerate(COLORS):
        line(901 + i * 14, 186, 910 + i * 14, 186, c, 5)
    text(957, 194, "С новой интонацией", 20, ink)
    text(1386, 194, "Время, с", 20, muted, anchor="end")
    last = max(len(x) for pair in examples for x in pair) / 24000
    seconds = np.ceil(last * 2) / 2
    left, right = 372, 1364

    def tx(ms):
        return left + ms / 1000 / seconds * (right - left)

    for i, (label, color, signals) in enumerate(
        zip(LABELS, COLORS, examples, strict=True)
    ):
        top = 222 + 225 * i
        rect(42, top, 1356, 211, "white", 16)
        rect(42, top + 21, 6, 169, color, 3)
        text(68, top + 53, label, 24, color, True)
        value = descriptors(signals[1])
        text(68, top + 95, "Начало", 18, muted)
        text(68, top + 150, "Окончание", 18, muted)
        for y, key in [(95, "early_hz"), (150, "end_hz")]:
            text(291, top + y, number(value[key]) + " Гц", 21, ink, True, "end")

        def ty(hz, top=top):
            return top + 165 - (hz - 100) * 0.41

        for v in (150, 250, 350):
            y = ty(v)
            line(left, y, right, y, grid, 1)
            text(left - 14, y + 6, str(v), 16, muted, anchor="end")
        for sec in np.arange(0, seconds + 0.1, 0.5):
            x = tx(sec * 1000)
            line(x, top + 23, x, top + 165, grid, 1)
            text(x, top + 191, number(sec, 1), 16, muted, anchor="middle")
        for n, x in enumerate(signals):
            times, hz = pitch(x)
            c = "#A4B3C3" if not n else color
            for j in range(len(times)):
                a, y = tx(times[j]), ty(hz[j])
                if j and times[j] - times[j - 1] <= 20 and abs(hz[j] - hz[j - 1]) < 60:
                    line(tx(times[j - 1]), ty(hz[j - 1]), a, y, c, 4 if n else 5)
                else:
                    xml.append(f'<circle cx="{a}" cy="{y}" r="2" fill="{c}"/>')
    text(
        54,
        938,
        "Показаны озвученные участки с устойчивой частотой. Пробелы включают паузы и глухие согласные.",
        20,
        ink,
    )
    text(
        54,
        976,
        "Слева указаны медианы за первые 220 и последние 130 мс звучания после изменения.",
        20,
        muted,
    )
    text(
        54,
        1007,
        "Все шесть фраз синтезированы целиком на cl15. Записанные реплики, реакции и добавленные вдохи отключены.",
        18,
        muted,
    )
    xml.append("</svg>")
    return "\n".join(xml)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", type=Path, default=BASE)
    p.add_argument("--models", type=Path, default=Path("models"))
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    data = chart(generate(args.base, args.models, args.out.parent))
    if args.out.suffix == ".svg":
        args.out.write_text(data, encoding="utf8")
    else:
        import cairosvg

        cairosvg.svg2png(bytestring=data.encode("utf8"), write_to=str(args.out))


if __name__ == "__main__":
    main()
