"""Автономная проверка учебных вложений в Writer и Calc на Linux."""

from __future__ import annotations

import argparse
import base64
import csv
import io
import json
import os
import platform
import re
import subprocess
import tempfile
from decimal import Decimal
from email import policy
from email.parser import BytesParser
from importlib.metadata import version
from pathlib import Path
from zipfile import ZipFile

from .office_outbox import (
    BOOK_IN,
    DRAFT,
    FILE,
    GROUP,
    RESULT,
    data,
    digest,
    generate,
    read,
    require,
    source_for,
    verify,
)


def numbers(source, chosen=()):
    """Сверка целыми копейками с первоначальным CSV без функций клиента."""
    records = list(csv.reader(io.StringIO(source.decode("utf8")), delimiter=";"))
    fields, rows, previous = records[0], records[1:-1], records[-1]
    result = []
    for i, title in enumerate(fields):
        if i == 0:
            continue
        old = int(previous[i].replace(",", ""))
        total = sum(int(r[i].replace(",", "")) for r in rows)
        result.append([title, old, total, total - old])
    top = sorted(result, key=lambda item: -item[2])[:2]
    if chosen:
        accepted = [row for row in result if row[0] in chosen]
        require(
            all(row[0] != "Фрахт, ₽" for row in accepted) and top[0] not in accepted,
            "Иной порядок",
        )
    else:
        accepted = [row for row in result if row in top]
    require(len(accepted) == 2 and all(r[3] for r in accepted), "Не две разницы")
    return accepted, len(rows)


def printable(v):
    return f"{Decimal(v) / 100:.2f}".replace(".", ",").replace("-", "−")


def workload(data: bytes, reference: bytes) -> bytes:
    """Снова прочитать обе вкладки учебной книги независимо от клиента."""
    from openpyxl import load_workbook

    require(0 < len(data) <= 65536, "Неверный размер учебной книги")
    with ZipFile(io.BytesIO(data)) as archive:
        entries = archive.infolist()
        require(
            len(set(archive.namelist())) == len(entries) == 10
            and sum(f.file_size for f in entries) < 131072,
            "Неожиданный состав учебной книги",
        )
    book = load_workbook(io.BytesIO(data), read_only=False, keep_links=False)
    try:
        require(book.sheetnames == ["Справочно", "Расходы"], "Иные листы")
        target = book["Расходы"]
        require(
            target.freeze_panes == "B2"
            and target.auto_filter.ref == target.dimensions
            and target.max_column == 4
            and 11 <= target.max_row <= 20
            and book["Справочно"].dimensions == "A1:D3",
            "Иной формат книги",
        )
        header, *rows = target.values
        require(
            list(book["Справочно"].values)
            == [header, ("Образец В-921", 350, 650, 950), ("Итого", 350, 650, 950)],
            "Иной справочный лист",
        )
        lines = io.StringIO()
        out = csv.writer(lines, delimiter=";")
        out.writerow(header)
        for label, *numbers in rows:
            values = []
            for value in numbers:
                require(type(value) in (float, int), "Ожидалось число")
                cents = Decimal(str(value)) * 100
                require(cents == int(cents), "Доли копейки")
                values.append(printable(int(cents)).replace("−", "-"))
            out.writerow([label, *values])
        raw = lines.getvalue().encode("utf8")
        require(raw == reference, "Данные листа не соответствуют испытанию")
        return raw
    finally:
        book.close()


def attachments(folder):
    saved = json.loads(read(folder / "verified.json"))
    checked = verify(
        folder, True, saved.get("direct"), pair_apps=bool(saved.get("native"))
    )
    require(checked == saved, "Итог Windows")
    directory = folder / GROUP
    sample, chosen = source_for(checked.get("direct"))
    if checked.get("direct") in ("xlsx", "columns"):
        require(
            digest(read(directory / BOOK_IN)) == checked["files"]["source"],
            "Иная книга",
        )
        raw = workload(read(directory / BOOK_IN), sample(checked["seed"]))
    else:
        raw = read(directory / FILE)
        require(raw == data(checked["seed"]), "Пример не воспроизводится")
    letter = read(directory / RESULT / DRAFT)
    msg = BytesParser(policy=policy.default).parsebytes(letter)
    files = tuple(f.get_payload(decode=True) for f in msg.iter_attachments())
    # Внешние программы открывают только тестовую пару, которую можно
    # воспроизвести из номера генератора побайтово. Произвольные EML запрещены.
    require(
        files
        == tuple(base64.b64decode(x, validate=True) for x in generate(raw, chosen)),
        "Проверять во внешних программах можно только встроенный пример",
    )
    return files, numbers(raw, chosen), checked


def spreadsheet(book, expected, rows):
    import openpyxl

    result = openpyxl.load_workbook(
        io.BytesIO(book), read_only=True, data_only=False, keep_links=False
    )
    try:
        require(result.sheetnames == ["Сверка"], "Лишний лист")
        sheet = result.active
        require(
            sheet.max_row == len(expected) + 1 and sheet.max_column == 6,
            "Размер листа",
        )
        titles, *body = list(sheet.values)
        require(
            titles == ("Столбец", "Проверка", "Было", "По строкам", "Разница", "Чисел"),
            "Заголовки",
        )
        for e, actual in zip(expected, body, strict=True):
            require(
                actual[:2] == (e[0], "Расхождение")
                and actual[-1] == rows
                and all(
                    type(v) in (float, int) and Decimal(str(v)) * 100 == cents
                    for v, cents in zip(actual[2:-1], e[1:], strict=True)
                ),
                "Неверные данные или формула",
            )
    finally:
        result.close()


def text_file(word, expected):
    from docx import Document

    doc = Document(io.BytesIO(word))
    (table,) = doc.tables
    lines = [[c.text for c in row.cells] for row in table.rows]
    wanted = [[name, *map(printable, values)] for name, *values in expected]
    require(
        lines == [["Показатель", "Было", "По строкам", "Разница"], *wanted],
        "Таблица Word",
    )
    return wanted


def cap():
    import resource

    limit = 1040 << 20
    resource.setrlimit(resource.RLIMIT_AS, (limit, limit))
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))


def writer(program, out, word, want):
    import pypdfium2 as pdf

    with tempfile.TemporaryDirectory() as scratch:
        tmp = Path(scratch).resolve()
        src = tmp / "Otchet.docx"
        src.write_bytes(word)
        subprocess.run(
            [
                str(program / "soffice"),
                "--headless",
                "--norestore",
                "--nologo",
                "--nodefault",
                "-env:UserInstallation=" + (tmp / "own").as_uri(),
                "--convert-to",
                "pdf:writer_pdf_Export",
                "--outdir",
                str(tmp),
                str(src),
            ],
            check=True,
            cwd=tmp,
            capture_output=True,
            timeout=100,
            env={
                "HOME": scratch,
                "PATH": os.defpath,
                "LANG": "C.UTF-8",
                "TMPDIR": scratch,
                "OMP_NUM_THREADS": "1",
                "SAL_USE_VCLPLUGIN": "svp",
            },
            preexec_fn=cap,
        )
        rendered = read(tmp / "Otchet.pdf")
    with pdf.PdfDocument(rendered) as doc:
        require(len(doc) == 1, "Ожидалась одна страница")
        page = doc[0]
        text = page.get_textpage().get_text_bounded()
        lines = [re.sub(r"\s+", " ", l.strip()) for l in text.splitlines()]
        for row in want:
            require(" ".join(row) in lines, "Текст печатной формы Writer")
        view = page.render(scale=2).to_pil().convert("RGB")
        view.save(out / "Writer.png")


def calc(program, headers, out, book, expected, rows):
    import resource

    import cv2

    from .office_calc import isolated

    with isolated(program, headers) as (app, edition):
        limit = 1040 << 20
        resource.prlimit(app.process.pid, resource.RLIMIT_AS, (limit, limit))
        resource.prlimit(app.process.pid, resource.RLIMIT_CORE, (0, 0))
        app.generated(book, 10)
        frame = app.frame()
        require(cv2.imwrite(str(out / "Calc.png"), frame), "Нет снимка Calc")
        saved = app.save()
    spreadsheet(saved, expected, rows)
    return edition


def check(folder, program, headers, out):
    require(platform.system() == "Linux", "Проверка требует Linux и LibreOfficeKit")
    (book, word), (expected, n), proof = attachments(folder)
    spreadsheet(book, expected, n)
    want = text_file(word, expected)
    require(want == proof["files"]["totals"], "Иной CSV")
    out.mkdir(exist_ok=False, parents=True)
    program = program.resolve(strict=True)
    writer(program, out, word, want)
    release = calc(program, headers, out, book, expected, n)
    overview = {
        "input": proof["files"]["message"],
        "versions": {k: version(k) for k in ("python-docx", "openpyxl", "pypdfium2")},
        "office": release,
        "n": n,
        "values": want,
        "summary": digest(book),
        "report": digest(word),
        "calc_frame": digest(read(out / "Calc.png")),
        "writer_frame": digest(read(out / "Writer.png", 4 << 20)),
        "csv_matches": {"writer_text": 6, "openpyxl": 6, "docx": 6, "calc_saved": 6},
    }
    (out / "external.json").write_text(
        json.dumps(overview, ensure_ascii=False, indent=2) + "\n", encoding="utf8"
    )
    return overview


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("--program", type=Path, required=True)
    cli.add_argument("--headers", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    options = cli.parse_args()
    print(
        check(options.folder, options.program, options.headers, options.out)[
            "csv_matches"
        ]
    )
