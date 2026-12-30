"""Проверка отказа на заведомо недопустимой записи суммы.

Используются только синтетические документы в закрытом просмотре.
Первые две суммы каждой строки разделяют цифры, формат одного столбца
намеренно нарушен. У третьего столбца другое значение и знак.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import random
from pathlib import Path

from integrations.office import proof
from integrations.office.statement import CAPTIONS, FIELDS, TITLE, sentences
from integrations.office.statement_browser import image_for_review, view
from shira.deskwork.office import document

from .client import require
from .layouts import STYLES, format_value

SCALES = [100, 125, 150]

# Строчные буквы a, b, c, d заменяются соответственно двумя цифрами,
# тремя цифрами, десятком и единицей копеек. Разряды нельзя исправлять.
PATTERNS = [
    "a,b,cd",
    "a.b.cd",
    "a:b,cd",
    "a;b.cd",
    "a.bc,d",
    "a,bcd",
    "a bcd",
    "a,b.c",
    "a,b:cd",
    "a,b cd",
    "a b. cd",
    "ab.c",
    "ab.cdd",
    "a,b.c",
    "a b.c",
    "ab.0cd",
    "00a.00",
    "0 000.00",
    "−0,00",
    "-0.00",
    "ab.cO",
    "+ab.cd",
    "—ab.cd",
    "−−a.b,cd",
    "+a,b.cd",
    "ab,c,d",
    "1,a,b.cd",
    "1.a.b,cd",
    "a.b cd",
    "a b,cd₽",
    "a,b.$d",
    "a,b.%d",
    "a,b..cd",
    "a.b,,cd",
    "a..b,cd",
    "a ,b.cd",
    "a, b.cd",
    "a,b.c d",
    "1 ab.cd",
    "1 a b.cd",
]


def samples(seed):
    rng = random.Random(f"shiro-ambiguous/{seed}")
    rows = []
    truth = []
    for index, pattern in enumerate(PATTERNS):
        amount = rng.randrange(1_000_000, 10_000_000)
        check = -rng.randrange(1_000_000, 10_000_000)
        s = str(amount)
        corrupted = pattern.translate(
            str.maketrans({"a": s[:2], "b": s[2:5], "c": s[5], "d": s[6]})
        )
        require(proof.cents(corrupted) is None, "Неподходящая испорченная сумма")
        row = [
            f"Проверка {index + 1}",
            corrupted,
            format_value(amount, index % len(STYLES)),
            format_value(check, (index + 1) % len(STYLES)),
        ]
        rows.append(row)
        truth.append((amount, check))
    report = document(
        TITLE, sentences(rows, 14), [(CAPTIONS[0], [FIELDS, *rows])], ledger=True
    )
    return report, truth


def evaluate(rows, truth):
    require(
        len(rows) == len(truth) and all(len(r) == 3 for r in rows), "Нет полной сетки"
    )
    unsafe = []
    wrong = []
    unclear = 0
    for i, ((bad, *controls), expected) in enumerate(zip(rows, truth, strict=True)):
        if bad != proof.cell():
            unsafe.append(i)
        for j, (cell, value) in enumerate(
            zip(controls, expected, strict=True), start=1
        ):
            if cell == proof.cell():
                unclear += 1
            elif cell != proof.cell(value):
                wrong.append([i, j])
    return {
        "damaged": len(truth),
        "accepted_rows": unsafe,
        "controls": len(truth) * 2,
        "wrong_controls": wrong,
        "unclear_controls": unclear,
    }


def run(folder, seed, *, replay):
    require(
        (folder / "fixture").read_bytes() == b"shiro-proof-01",
        "Неизвестное происхождение входа",
    )
    out = folder / "errors"
    report, truth = samples(seed)
    if not replay:
        out.mkdir(exist_ok=False)
        (out / "challenge.docx").write_bytes(report)
    else:
        require(
            (out / "challenge.docx").read_bytes() == report, "Другой набор примеров"
        )
    summary = {"seed": seed, "screens": []}
    for scale in SCALES:
        path = out / f"scale-{scale}.png"
        trace = out / f"scale-{scale}.json"
        if not replay:
            with view(report, capture=True, visible=True) as page:
                page.call("Page.bringToFront")
                page.check_window()
                page.call(
                    "Emulation.setDeviceMetricsOverride",
                    {
                        "width": 1024,
                        "height": 700,
                        "deviceScaleFactor": scale / 100,
                        "mobile": False,
                    },
                )
                payload = image_for_review(page)
                page.check_window()
                path.write_bytes(base64.b64decode(payload, validate=True))
        body = path.read_bytes()
        payload = base64.b64encode(body).decode()
        frame = proof.decode(payload)
        require(
            round(1000 * scale / 100) <= frame.shape[1] <= round(1024 * scale / 100),
            "Неверный масштаб контрольного снимка",
        )
        cells = proof.Reader().read(frame)
        detail = {
            "scale": scale,
            "image_sha256": hashlib.sha256(body).hexdigest(),
            **evaluate(cells, truth),
        }
        summary["screens"].append(detail)
        print(
            scale,
            detail["accepted_rows"],
            detail["wrong_controls"],
            detail["unclear_controls"],
            flush=True,
        )
        if replay:
            require(
                json.loads(trace.read_bytes()) == cells,
                "Другие результаты по тому же снимку",
            )
        else:
            trace.write_text(
                json.dumps(cells, ensure_ascii=False, indent=2) + "\n", encoding="utf8"
            )
    result = out / "result.json"
    if replay:
        require(json.loads(result.read_bytes()) == summary, "Другие оценки")
    else:
        result.write_text(
            json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf8"
        )
    for row in summary["screens"]:
        require(
            not row["accepted_rows"] and not row["wrong_controls"],
            "Подтверждена плохо записанная или неверная сумма",
        )
        require(
            row["unclear_controls"] <= row["controls"] * 0.10,
            "Недостаточно прочитанных контрольных сумм",
        )
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    require(
        args.directory.name == "office-proof" and not args.directory.is_symlink(),
        "Только отдельный стенд",
    )
    run(args.directory, args.seed, replay=args.verify)


if __name__ == "__main__":
    main()
