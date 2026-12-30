"""Сводка наблюдаемого обучения, повтор двух примеров по опубликованным весам."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import cv2
from PIL import Image, ImageDraw, ImageFont

from bench.office_proof.client import require
from integrations.office.receipt_invoice import locate
from integrations.office.receipt_scan import Reader, components, divide
from shira.window_units import CaptionReader

from .client import face
from .invoice_fresh import EXTRA, grade, page

INK = "#162b47"
SUB = "#4c6179"
MINT = "#087658"
TEAL = "#0d9775"
SKY = "#345fce"
PEACH = "#9b460d"


def report(kind):
    return json.loads(Path(f"reports/office-invoice-{kind}.json").read_bytes())


def line(board, x, y, text, size=23, color=INK, strong=False, width=None):
    font = face(size, strong)
    require(
        board.textlength(text, font=font) < (width or 1614 - x), "Не влезает " + text
    )
    board.text((x, y), text, font=font, fill=color, anchor="lt")


def trials(meta, path):
    reader = Reader(invoices=False)
    network = CaptionReader(path)
    for n, want in [(64, ("missed", "correct")), (61, ("refused", "refused"))]:
        frame, target, font, *_ = page(meta["seed"] + n, n, EXTRA)
        file = Path(ImageFont.truetype(font, 23).path)
        require(
            hashlib.sha256(file.read_bytes()).hexdigest() == meta["fonts"][font],
            "Другое начертание",
        )
        old, _, box = reader.observation(frame, target.query)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        boxes, _ = divide(gray, components(gray))
        new = locate(reader, network, gray, boxes, target.query, old)
        require(
            (grade(old, box, target), grade(new, new.number, target)) == want,
            "Иной ответ сети",
        )
        yield Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)), target


def chart(output):
    log = report("training")
    data = report("independent")["post_freeze"]
    path = Path("models/receipt_invoice.onnx")
    require(
        {hashlib.sha256(path.read_bytes()).hexdigest(), log["sha256"]}
        | {s["invoice_sha256"] for s in data}
        == {log["sha256"]},
        "Другие веса",
    )
    counts = {}
    for phase in ("baseline", "result"):
        counts[phase] = sum((Counter(z[phase]) for z in data), Counter())
    before = counts["baseline"]["correct"]
    after = counts["result"]["correct"]
    rejected = counts["result"]["refused"]
    total = after + counts["result"]["missed"]
    require(
        total == rejected == 576 and all(not z["mistakes"] for z in data),
        "Дополнительные исходы",
    )
    canvas = Image.new("RGB", (1664, 1272), "#eef3f9")
    d = ImageDraw.Draw(canvas)
    line(
        d,
        54,
        42,
        "ШИ́РО     /     СВЕРКА СЧЕТОВ     /     ОБУЧЕНИЕ НА CPU",
        22,
        SKY,
        True,
    )
    line(d, 54, 89, "Как Ши́ро училась читать суммы курсивом", 46, INK, True)
    line(
        d,
        54,
        155,
        f"{log['examples']:,} учебных строк   ·   {log['steps']} шагов ShiraStep   ·   {log['parameters']:,} параметров сети CTC".replace(
            ",", " "
        ),
        25,
        SUB,
    )
    for x in (50, 850):
        d.rounded_rectangle((x, 217, x + 764, 688), 24, "#ffffff")
    line(d, 84, 252, "Точное чтение строки", 30, INK, True)
    line(d, 84, 303, "768 примеров для выбора весов", 23, SUB)
    vals = log["validation"]
    xs = []
    ys = []
    for row in vals:
        xs.append(round(157 + 597 * row["step"] / log["steps"]))
        ys.append(round(607 - 229 * (row["correct"] / row["n"] - 0.4) / 0.6))
    for z in range(4, 11, 2):
        y = round(607 - 229 * (z - 4) / 6)
        d.line((157, y, 755, y), fill="#cbd7e8", width=1)
        line(d, 82, y - 10, f"{z * 10} %", 19, SUB)
    d.line(list(zip(xs, ys)), fill=SKY, width=5)
    for x, y in zip(xs, ys):
        d.ellipse((x - 5, y - 5, x + 5, y + 5), fill=SKY)
    for x, y, v in (
        (xs[0] + 12, ys[0] + 10, vals[0]),
        (xs[-1] - 75, ys[-1] + 26, vals[-1]),
    ):
        line(d, x, y, f"{v['correct'] / v['n']:.1%}".replace(".", ","), 23, SKY, True)
    for n in (0, 500, 1000, 1550):
        line(d, 154 + round(597 * n / log["steps"]) - 10, 626, str(n), 21, SUB)
    line(d, 882, 252, "Полная проверка на странице", 30, INK, True)
    line(d, 882, 303, "Новые суммы и четыре других начертания", 23, SUB)
    for i, (label, value, color) in enumerate(
        [("Исходная версия", before, "#687f9b"), ("С дообученной сетью", after, MINT)]
    ):
        y = 363 + 104 * i
        line(d, 882, y, label, 22, INK, True)
        line(d, 1362, y, f"{value} из {total}", 23, color, True)
        d.rounded_rectangle((882, y + 42, 1576, y + 66), 9, "#dfe8f2")
        d.rounded_rectangle(
            (882, y + 42, 882 + round(694 * value / total), y + 66), 9, color
        )
    line(
        d,
        882,
        574,
        f"Без ответа остались {total - after} пригодных страниц.",
        23,
        PEACH,
        True,
    )
    line(d, 882, 621, "Во всех 576 спорных случаях получен отказ.", 23, MINT)
    line(d, 54, 738, "Два примера после фиксации весов", 31, INK, True)
    for i, (image, target) in enumerate(trials(data[0], path)):
        x = 50 + 800 * i
        d.rounded_rectangle((x, 799, x + 764, 1152), 24, "white")
        line(
            d,
            x + 29,
            830,
            ("Прочитана отрицательная сумма", "Строка не выбрана из-за повтора")[i],
            25,
            (MINT, PEACH)[i],
            True,
        )
        slide = image.crop((50, 187, 1179, 520)).resize(
            (704, 208), Image.Resampling.LANCZOS
        )
        canvas.paste(slide, (x + 30, 874))
        if not i:
            x1, y1, x2, y2 = target.place
            d.rounded_rectangle(
                (
                    x + 30 + (x1 - 50) * 704 / 1129 - 5,
                    874 + (y1 - 187) * 208 / 333 - 6,
                    x + 30 + (x2 - 50) * 704 / 1129 + 5,
                    874 + (y2 - 187) * 208 / 333 + 6,
                ),
                5,
                outline="#57f0d0",
                width=2,
            )
            text = f"«{target.query}»    -{abs(target.total) // 100:,},{abs(target.total) % 100:02} {target.unit}".replace(
                ",", " ", 1
            )
        else:
            text = f"«{target.query}» встречается дважды. Нужна проверка."
        line(d, x + 30, 1102, text, 22, (MINT, PEACH)[i], True, width=720)
    line(
        d,
        54,
        1194,
        "Успех требует верной строки, суммы, знака и валюты. Оба набора синтетические.",
        23,
        SUB,
    )
    line(
        d,
        54,
        1232,
        "Ноль ошибок в этой проверке не гарантирует безошибочного чтения незнакомых документов.",
        21,
        SUB,
    )
    with output.open("xb") as f:
        canvas.save(f, format="PNG")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    chart(parser.parse_args().output)
