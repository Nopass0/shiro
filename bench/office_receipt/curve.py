"""График обучения печатных подписей и два регрессионных примера по пикселям."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from PIL import Image, ImageDraw

from bench.office_clarify_movie import line_block
from bench.office_request_movie import (
    BG,
    GREEN,
    GREY,
    LINE,
    PEACH,
    VIOLET,
    WHITE,
    write,
)
from integrations.office.receipt_qr import (
    extract,
    fields,
    heading,
    leveled,
    nearby,
    printed_total,
    single_field,
)
from integrations.office.receipt_scan import Reader
from integrations.office.thermal import Thermal

from .fiscal import draw


def samples():
    reader = Reader()
    reader.thermal = Thermal(Path("models/receipt_thermal.onnx"))
    for seed in (88361081, 88361153):
        raw, _ = draw(seed, "bad_decimal")
        screen, gray, boxes, props, scores = fields(reader, leveled(raw, extract(raw)))
        label, status = heading(reader, screen, gray, props, scores)
        number = single_field(nearby(label, boxes))
        result = printed_total(reader, screen, gray, boxes, label, status)
        if result.amount is not None or result.reason != "number_format":
            raise ValueError("Неверная реакция")
        l, t, r, b = number
        yield Image.fromarray(gray[t:b, l:r])


def render(path):
    training = json.loads(Path("reports/receipt_payment_train.json").read_bytes())
    data = training["epochs"]
    before = json.loads(Path("reports/receipt_qr_doublepoint_before.json").read_bytes())
    bad = before["runs"]["bad_decimal"]
    if bad["wrong"] != 2 or bad["n"] != 4:
        raise ValueError("Исходная серия изменилась")
    pic = Image.new("RGB", (1600, 930), BG)
    d = ImageDraw.Draw(pic)
    write(d, 50, 32, "Ши́ро   /   Чек с QR", 31, VIOLET)
    write(d, 1247, 43, "Локальный опыт", 24, GREY)
    write(d, 48, 101, "От подписи до проверки числа", 49, WHITE)
    d.line((50, 190, 1543, 190), LINE, 3)
    write(d, 50, 228, "Классификация строки", 30)
    write(d, 50, 278, "Итог, платёж или остальной текст", 24, GREY, False)
    left, right, top, bottom = 146, 782, 375, 665

    def y(n):
        return round(bottom - (bottom - top) * n / 1024)

    def x(n):
        return round(left + (right - left) * n / training["steps"])

    for n in (0, 256, 512, 768, 1024):
        d.line((left, y(n), right, y(n)), LINE, 2)
        write(d, 58, y(n) - 10, str(n), 21, GREY, False)
    for step in (0, 600, 1200, 1900):
        write(d, x(step) - 12, bottom + 22, str(step), 20, GREY, False)
    pts = [(x(r["step"]), y(r["exact"])) for r in data]
    d.line(pts, GREEN, 5, joint="curve")
    for xx, yy in pts:
        d.ellipse((xx - 5, yy - 5, xx + 5, yy + 5), GREEN)
    write(d, 161, pts[0][1] + 6, str(data[0]["exact"]), 25, GREEN)
    write(d, 709, pts[-1][1] - 40, str(data[-1]["exact"]), 25, GREEN)
    write(d, 49, 749, "1 900 шагов   /   68 400 синтетических строк", 25, WHITE)
    line_block(
        d,
        49,
        795,
        "Проверка на 1 024 вырезках с другими шрифтами. Число верных ответов служило для выбора весов.",
        810,
        23,
        GREY,
    )
    d.line((849, 220, 849, 877), LINE, 2)
    write(d, 898, 228, "Две точки вместо одной", 30)
    write(d, 898, 278, "Фрагменты учебных чеков", 24, GREY, False)
    for i, crop in enumerate(samples()):
        yy = 350 + i * 153
        rect = crop.resize((crop.width * 3, crop.height * 3), Image.Resampling.NEAREST)
        pic.paste(rect, (898, yy))
        write(d, 1360, yy + 14, "Отказ", 27, PEACH)
        write(d, 1360, yy + 58, "проверен", 20, GREY, False)
    line_block(
        d,
        898,
        669,
        "В двух из четырёх проб сеть чтения цифр пропустила лишнюю точку. Теперь при уверенном чтении двух разделителей клиент останавливается, даже если в QR число совпадает.",
        1548,
        24,
        WHITE,
    )
    pic.save(path)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    render(p.parse_args().output)
