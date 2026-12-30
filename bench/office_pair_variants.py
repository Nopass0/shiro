"""Проверка переноса цифрового чтения двух офисных окон.

Пересчёт сохранённых кадров с другим масштабом не является независимым
запуском Windows. На втором этапе создаются только числовые ячейки
разных шрифтов, их границы считаются известными. Адреса таблиц на
синтетических ячейках не тестируются.
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from integrations.office.pair_pixels import Table, Uncertain, WindowTable, locate

from .office_native_pair import classify, digest, pages, source

FONTS = (
    "liberation/LiberationSans-Regular.ttf",
    "liberation/LiberationSerif-Regular.ttf",
    "noto/NotoSans-Regular.ttf",
    "dejavu/DejaVuSans.ttf",
    "dejavu/DejaVuSerif.ttf",
)
HELD = (
    "liberation/LiberationMono-Regular.ttf",
    "noto/NotoSerif-Regular.ttf",
    "noto/NotoSansMono-Regular.ttf",
    "noto/NotoSansDisplay-Regular.ttf",
    "dejavu/DejaVuSansMono.ttf",
)


def cell_text(n, app, sep):
    if app not in ("Calc", "Writer") or sep not in (",", "."):
        raise ValueError
    units, cents = divmod(abs(n), 100)
    base = f"{units:,}".replace(",", " " if sep == "," else ",")
    value = f"{base}{sep}{cents:02d}"
    if n < 0:
        if app == "Calc":
            return f"({value})", (208, 15, 9)
        return f"−{value}", (25, 25, 25)
    return value, (25, 25, 25)


def example(font, app, rng, *, nrows=6):
    row_h = font.size * 2 + 4
    col_w = font.size * 11
    surface = Image.new("RGB", (3 * col_w, nrows * row_h), "white")
    pen = ImageDraw.Draw(surface)
    rows, target = [], []
    for j in range(nrows):
        row = [None]  # Неиспользуемая подпись
        for i in range(3):
            n = rng.randrange(10 ** rng.randint(2, 9))
            if (i + j) % 3 == 1:
                n = min(-n, -1)
            target.append(n)
            text, color = cell_text(n, app, "," if (i + j) % 2 else ".")
            top = j * row_h
            left = i * col_w
            pen.text(
                (left + col_w - 8, top + row_h // 2),
                text,
                font=font,
                anchor="rm",
                fill=color,
            )
            row.append((left, top, left + col_w, top + row_h))
        rows.append(tuple(row))
    return (
        cv2.cvtColor(np.asarray(surface), cv2.COLOR_RGB2BGR),
        Table(app, (0, 0, 0, 0), tuple(rows)),
        target,
    )


def one(reader, image, app, truth, *, table=None):
    result = Counter()
    start = time.perf_counter()
    try:
        table = table or locate(image, app)
        reads = reader.compare(image, table)
    except Uncertain:
        reads = []
    elapsed = time.perf_counter() - start
    n = len(truth)
    if len(reads) != n:
        result["layout"] += 1
        reads = [None] * n
    result["cells"] = n
    result["pages"] = 1
    for v, target in zip(reads, truth, strict=True):
        v = v.confirmed() if v is not None else None
        result[classify(v, target)] += 1
        if v is not None and v != target and target != "blank" and v == -target:
            result["sign_flips"] += 1
    result["complete"] = int(result["correct"] == n)
    return result, elapsed


def summarize(cases):
    counts, samples = Counter(), []
    for result, elapsed in cases:
        counts.update(result)
        samples.append(elapsed * 1000)
    counts["median_ms"] = round(statistics.median(samples), 3)
    for key in ["correct", "incorrect", "unclear", "sign_flips"]:
        counts[key] += 0
    assert (
        sum(counts[k] for k in ("correct", "incorrect", "unclear")) == counts["cells"]
    )
    return dict(counts)


def resized(reader, src, scale):
    runs = []
    for entry, win, frame in pages(src, range(source(src)["n"])):
        truth = [
            v if v is not None else "blank" for row in entry["truth"] for v in row[1:]
        ]
        view = cv2.resize(
            frame,
            None,
            fx=scale,
            fy=scale,
            interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC,
        )
        runs.append(one(reader, view, win["kind"], truth))
    return summarize(runs)


def variants(src, seed, fonts, directory, extra, held):
    reader = WindowTable(Path(directory), fonts=False)
    if extra:
        with np.load(extra, allow_pickle=False) as data:
            reader.fallback = {name: data[name] for name in data.files}
    report = {
        "seed": seed,
        "extra": digest(extra.read_bytes()) if extra else None,
        "notes": "Цифры в синтетической ячейке с известными границами. Масштабирование кадров Windows проведено отдельно, офлайн.",
        "weights": digest((Path(directory) / "office_pair_digits.npz").read_bytes()),
        "windows_source": source(src)["seed"],
        "resize": {}
        if held
        else {
            str(scale): resized(reader, src, scale)
            for scale in (1, 0.85, 1.15, 1.25, 1.5, 1.75, 2)
        },
        "font": {},
    }
    for face in HELD if held else FONTS:
        rng = random.Random(seed)
        group = {"sha256": digest((fonts / face).read_bytes())}
        for px in [13, 15, 17, 19, 23, 29] if held else [14, 16, 18, 20, 24, 28]:
            font = ImageFont.truetype(str(fonts / face), px)
            tests = []
            for app in ["Calc", "Writer"] * 3:
                image, table, truth = example(font, app, rng)
                tests.append(one(reader, image, app, truth, table=table))
            group[str(px)] = summarize(tests)
        report["font"][Path(face).stem] = group
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("src", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--extra", type=Path)
    parser.add_argument("--held", action="store_true")
    parser.add_argument("--fonts", type=Path, default=Path("/usr/share/fonts/truetype"))
    args = parser.parse_args()
    report = variants(
        args.src, args.seed, args.fonts, Path("models"), args.extra, args.held
    )
    args.out.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", "utf-8"
    )


if __name__ == "__main__":
    main()
