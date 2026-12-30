"""Сопоставить фактические кадры Windows и решения OCR до и после переноса."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
from PIL import Image, ImageDraw

from integrations.office import pair_pixels as pix

from .office_outbox_movie import (
    BASE,
    MINT,
    PALE,
    PANEL,
    SAND,
    SOFT,
    commentary,
    place,
    require,
)
from .office_request_movie import FPS, H, W, save_video, wav, write

LINES = (
    ("focused", "Здесь две четвёрки стоят вплотную. Я не уверена в сумме."),
    ("calm", "Я разделила цифры. Теперь оба способа чтения дают один ответ."),
    ("focused", "А здесь одна цифра под вопросом. Подтверждать сумму я не буду."),
    ("neutral", "Теперь другие документы и новые числа. Сверю каждую строку."),
    ("calm", "Во второй проверке я прочитала все суммы. Ошибок не нашла."),
)
KEYS = ("refusal", "retry", "uncertain", "new", "summary")
SEEDS = (775489663, 407743307)
TOTALS = (337, 342)
PAIRS = (14, 18)


def narrate(folder, base):
    commentary(folder, base, 291253, lines=LINES)


def verify(roots):
    from unittest.mock import patch

    from .train_office_pair_pixels import pages

    reader = pix.WindowTable()
    runs = []
    actual = pix.segment
    for i, root in enumerate(roots):
        trials = []

        def record(frame, rect, kind, threshold=108, *, trials=trials, **kwargs):
            result = actual(frame, rect, kind, threshold, **kwargs)
            if kwargs.get("touching"):
                trials.append({"app": kind, "box": rect})
            return result

        source = json.loads((root / "results.json").read_bytes())
        require(
            source["seed"] == SEEDS[i] and len(source["results"]) == 36,
            "Ожидалась конкретная серия",
        )
        totals = source["totals"]["both"]
        require(
            totals["final_correct"] == TOTALS[i]
            and totals["cells"] == 342
            and totals.get("final_incorrect", 0) == 0
            and source["complete"] == PAIRS[i],
            "Другие результаты",
        )
        observed = {}
        correct = 0
        complete = 0
        grouped = {}
        for entry, win, frame in pages(root / "apps", range(18)):
            k, kind = entry["i"], win["kind"]
            raw = next(r for r in source["results"] if r["i"] == k and r["app"] == kind)
            expected = [
                v if v is not None else "blank"
                for row in entry["truth"]
                for v in row[1:]
            ]
            table = pix.locate(frame, kind)
            with patch.object(pix, "segment", record):
                reads = [j.confirmed() for j in reader.compare(frame, table)]
            require(
                len(reads) == len(expected)
                and all(
                    v is None or v == n for v, n in zip(reads, expected, strict=True)
                ),
                "Тип отчёта или числа изменились",
            )
            if i:
                require(reads == raw["read"], "Нет согласия Windows и повтора в Linux")
            spots = [b for row in table.rows for b in row[1:]]
            observed[(k, kind)] = (raw["read"], reads, spots)
            correct += sum(v is not None for v in reads)
            grouped[k] = grouped.get(k, True) and None not in reads
        complete = sum(grouped.values())
        require(
            (correct, complete) == [(340, 17), (342, 18)][i], "Суммы читаются иначе"
        )
        runs.append((root, observed, trials))
    first = runs[0][1]
    before, after, boxes = first[3, "Writer"]
    require(
        before[7] is None
        and after[7] == 581244
        and any(t["app"] == "Writer" and t["box"] == boxes[7] for t in runs[0][2]),
        "Иной случай касания",
    )
    require(
        first[2, "Calc"][1][9:11] == [None, None]
        and runs[1][1][9, "Writer"][1][12:] == [67344, 67343, -1]
        and not runs[1][2],
        "Отличается повторный прогон",
    )
    return runs


SCENES = (
    (
        "Соседние цифры слились",
        "Сумма не проверена",
        "Writer   ·   14 из 18 пар прочитаны целиком",
    ),
    (
        "Повтор на том же снимке",
        "5 812,44 ₽",
        "Writer   ·   17 из 18 пар после исправления",
    ),
    (
        "Почему одно число осталось спорным",
        "Нет подтверждения",
        "Calc   ·   два отказа с одной и той же суммой",
    ),
    (
        "Новая проверка в двух программах",
        "Разница в одну копейку",
        "Другая серия Windows   ·   18 из 18 пар",
    ),
    (
        "Что показали три измерения",
        "Ответы сверены с эталоном",
        "",
    ),
)


def scene(data, i):
    canvas = Image.new("RGB", (W, H), BASE)
    d = ImageDraw.Draw(canvas)
    h, note, source = SCENES[i]
    color = MINT if i in (1, 3, 4) else SAND
    write(
        d, 52, 37, "ШИРО     /     WINDOWS SERVER 2025     /     LIBREOFFICE", 22, SOFT
    )
    write(d, 1440, 37, f"0{i + 1}  /  05", 22, color)
    write(d, 52, 86, h, 45, PALE)
    if i < 4:
        group = int(i == 3)
        root, measures, _ = data[group]
        k = [3, 3, 2, 9][i]
        kind = "Calc" if i == 2 else "Writer"
        box = measures[k, kind][2][[7, 7, 9, 12][i]]

        def path(app):
            return root / "apps" / f"{k:03}-{app}.png"

        if i < 3:
            transform = place(canvas, path(kind), (0, 0, 1024, 697), 52, 170, 884, 602)
            x, y, u, v = box
            begin = transform(x - 4, y - 4)
            end = transform(u + 4, v + 4)
            d.rounded_rectangle(
                [begin, end],
                radius=4,
                outline="#db6a15" if i != 1 else "#03826b",
                width=3,
            )
            d.rounded_rectangle((962, 170, 1548, 772), 18, fill=PANEL)
            write(d, 988, 206, "Вырезка из исходного кадра", 25, SOFT)
            crop = (x, y, u, v)
            zoom = place(canvas, path(kind), crop, 988, 268, 534, 155)
            if i == 1:
                # Стык в этой строке найден по фактическим контурам цифр.
                frame = cv2.imread(str(path(kind)))
                run = pix.extract(frame, box, kind)
                seam = run.area[2] - run.glyphs[-1].shape[1]
                a, b = zoom(seam, y + 2)
                _, c = zoom(seam, v - 2)
                d.line((a, b, a, c), fill="#0e896c", width=3)
            write(d, 988, 456, note, 34, color)
            pieces = [
                ["Последние две цифры касаются.", "Чтение не подтверждено."],
                [
                    "Обе модели прочли одно число.",
                    "Прочитаны все три спорные",
                    "ячейки Writer.",
                ],
                [
                    "На двух масштабах сеть видит 5,",
                    "на других — 6. Поэтому обе",
                    "ячейки переданы на проверку.",
                ],
            ][i]
            for j, line in enumerate(pieces):
                write(d, 988, 535 + j * 44, line, 25, PALE, False)
            write(
                d,
                988,
                713,
                ("Повтор в Linux" if i == 1 else "Первый запуск Windows"),
                23,
                color,
            )
        else:
            for j, (app, clip) in enumerate(
                [("Writer", (107, 348, 817, 570)), ("Calc", (26, 145, 665, 340))]
            ):
                x = 52 + 760 * j
                write(d, x, 197, app, 27, SOFT)
                tr = place(canvas, path(app), clip, x, 248, 734, 279)
                x0, y0, _, v = measures[k, app][2][12]
                _, _, x1, v = measures[k, app][2][14]
                d.rectangle(
                    [tr(x0 - 3, y0 - 2), tr(x1 + 2, v + 1)], outline="#007b5d", width=3
                )
                place(canvas, path(app), (x0, y0, x1, v), x, 551, 734, 93)
            write(d, 52, 686, note, 33, MINT)
            write(
                d,
                52,
                736,
                "В Calc отрицательное число показано в скобках. В Writer перед ним стоит минус.",
                24,
                PALE,
                False,
            )
        write(d, 52, 802, source, 24, color)
    else:
        for j, (name, nums, pairs) in enumerate(
            [
                ("Первые документы", "337 / 342", "14 / 18"),
                ("Повтор после исправления", "340 / 342", "17 / 18"),
                ("Новые документы", "342 / 342", "18 / 18"),
            ]
        ):
            y = 247 + j * 120
            d.rounded_rectangle((52, y, 1548, y + 99), 17, fill=PANEL)
            for x, s in [(80, name), (857, nums), (1254, pairs)]:
                write(d, x, y + 30, s, 31, PALE if x == 80 else [SAND, SOFT, MINT][j])
        for x, s in [(80, "Испытание"), (857, "Значения"), (1254, "Пары целиком")]:
            write(d, x, 188, s, 25, SOFT)
        write(
            d,
            52,
            636,
            "Во всех трёх проверках ошибочных подтверждений не было.",
            30,
            MINT,
        )
        write(
            d,
            52,
            703,
            "Медиана в новой серии — 24,65 мс на кадр. Открытие двух окон заняло около 8 с.",
            26,
            PALE,
            False,
        )
        write(
            d,
            52,
            751,
            "В новой серии обошлось без дополнительного разреза. Числа и порядок строк отличались.",
            25,
            SOFT,
            False,
        )
    write(
        d,
        52,
        855,
        "Учебные документы   ·   Реальные кадры Windows   ·   Увеличение, отметки и голос cl15 добавлены после прогона",
        21,
        SOFT,
        False,
    )
    return canvas


def run(src, voice, out, images_only):
    data = verify(src)
    print("Дополнительные разрезы в двух сериях", *[len(v[2]) for v in data], flush=True)
    for i, key in enumerate(KEYS):
        scene(data, i).save(out.with_name(out.name + "-" + key + ".png"))
    if images_only:
        return
    meta = json.loads((voice / "manifest.json").read_bytes())
    sizes = [
        round(FPS * max(t, c["seconds"] + 1))
        for c, t in zip(meta["clips"], [5.3, 5.5, 6.3, 6.3, 7.3], strict=True)
    ]

    def audio(narration, path):
        wav(narration, path, LINES, [(i,) for i in range(5)], sizes)

    last = None
    cached = None

    def build(data, i, phase):
        nonlocal last, cached
        if i != last:
            last = i
            cached = scene(data, i)
        return cached

    save_video(data, voice, out, audio=audio, sizes=sizes, render=build)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("failed", type=Path)
    p.add_argument("fresh", type=Path)
    p.add_argument("voice", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--narrate", type=Path)
    p.add_argument("--images-only", action="store_true")
    args = p.parse_args()
    if args.narrate:
        narrate(args.voice, args.narrate)
    run([args.failed, args.fresh], args.voice, args.out, args.images_only)
