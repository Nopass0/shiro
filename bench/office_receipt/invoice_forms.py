"""Счета независимого автора в нескольких вёрстках настоящего LibreOffice Writer.

Исходный набор синтетический. Внешний документ и макросы не открываются.
Из зафиксированного JSONL в наш шаблон подставляются только строки текста.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from xml.sax.saxutils import escape

import requests

from bench.office_mail_verify import check

MODEL = "necrasov-ilya/ru-invoice-extraction-benchmark"
REVISION = "097b4b1789ff6b90d1077cc5f67bff28e79b5fad"
BASE = f"https://huggingface.co/datasets/{MODEL}/resolve/{REVISION}/data"
SOURCE = {
    "development": (
        "586b4929be151fbc790b630e6c84cf0f7f4b09c8523ac9d6ebb5f7ef16b0d588",
        30,
    ),
    "validation": (
        "aae3b597e562a65d581084b9fa91ca48b886e8e1604dec4301f408e485ff0f8f",
        10,
    ),
    "test": ("7a5554a4e567efdffdcff6ad4c158cdf6a9c22d2d587d215cccbd58096f41f7f", 10),
}
SUBTOTAL = re.compile(
    r"^([А-ЯЁа-яё 0-9%.,—„“\-]+?)\s*:\s*(\d[ \d\xa0]*[.,]\d\d)\s*(руб[.]?|RUB|₽|EUR|USD|CNY|€|\$)([.,]?(?:\s+.*)?)$",
    re.IGNORECASE,
)
MONEY = {"RUB": "₽", "USD": "$", "EUR": "€"}
STYLES = ("classic", "ledger", "inline")
VARIANTS = ("normal", "duplicate", "revised")


def inputs(split, cache=None):
    seal, n = SOURCE[split]
    path = cache / f"{split}.jsonl" if cache is not None else None
    if path is not None and path.is_file():
        raw = path.read_bytes()
    else:
        with requests.get(f"{BASE}/{split}.jsonl", stream=True, timeout=(7, 25)) as r:
            check(
                r.status_code == 200 and r.url.startswith("https://"),
                "Набор недоступен",
            )
            raw = r.raw.read(512000)
    check(hashlib.sha256(raw).hexdigest() == seal, "Входной файл изменён")
    if path is not None and not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as out:
            out.write(raw)
    rows = [
        json.loads(line, parse_float=Decimal)
        for line in raw.decode("utf8").splitlines()
    ]
    check(
        len(rows) == n and len({x["id"] for x in rows}) == n,
        "Число уникальных документов изменилось",
    )
    return rows


@dataclass(frozen=True)
class Form:
    ident: str
    layout: str
    mode: str
    title: str
    printed: str
    value: int
    unit: str
    page: str


def style(typ, face, size, weight="normal", color="#182430", margin="0.06cm"):
    return f'''<style:style style:name="{typ}" style:family="paragraph">
<style:paragraph-properties fo:margin-top="{margin}" fo:margin-bottom="0.01cm" fo:line-height="108%" fo:keep-together="always">
<style:tab-stops><style:tab-stop style:position="17.1cm" style:type="right"/></style:tab-stops></style:paragraph-properties>
<style:text-properties fo:font-family="{face}" fo:font-size="{size}pt" fo:font-weight="{weight}" fo:color="{color}" fo:language="ru"/>
</style:style>'''


def paragraph(typ, value):
    def spaces(m):
        return '<text:s text:c="' + str(len(m.group())) + '"/>'

    text = re.sub(" {2,}", spaces, escape(value)).replace("\t", "<text:tab/>")
    return f'<text:p text:style-name="{typ}">{text}</text:p>'


def render(lines, layout):
    body = []
    for i, line in enumerate(lines):
        typ = "head" if i == 0 else "plain"
        if not line:
            typ = "gap"
        elif line.startswith("СИНТЕТИЧЕСКИЙ"):
            typ = "disclaimer"
        elif m := SUBTOTAL.fullmatch(line):
            typ = "total" if layout == "ledger" else "amount"
            if layout != "inline":
                line = (
                    m[1] + ":\t" + m[2].replace(" ", "\u00a0") + "\u00a0" + m[3] + m[4]
                )
        elif "|" in line:
            typ = "items"
        body.append(paragraph(typ, line))
    font = {
        "classic": "Liberation Serif",
        "ledger": "Liberation Sans",
        "inline": "DejaVu Sans",
    }[layout]
    styles = (
        style("head", font, 16, "bold", "#12171C", "0cm"),
        style("plain", font, 10),
        style("gap", font, 4, margin="0.01cm"),
        style("items", font, 9, color="#394553"),
        style("disclaimer", font, 9, color="#995425"),
        style("amount", font, 12, "normal", margin="0.12cm"),
        style("total", font, 12, "bold", "#133D58", "0.12cm"),
    )
    return f"""<?xml version="1.0" encoding="UTF-8"?>
<office:document xmlns:office="urn:oasis:names:tc:opendocument:xmlns:office:1.0"
xmlns:style="urn:oasis:names:tc:opendocument:xmlns:style:1.0"
xmlns:fo="urn:oasis:names:tc:opendocument:xmlns:xsl-fo-compatible:1.0"
xmlns:text="urn:oasis:names:tc:opendocument:xmlns:text:1.0" office:version="1.3" office:mimetype="application/vnd.oasis.opendocument.text">
<office:styles>{"".join(styles)}</office:styles>
<office:automatic-styles><style:page-layout style:name="A4"><style:page-layout-properties fo:page-width="21cm" fo:page-height="29.7cm" fo:margin-top="1.45cm" fo:margin-left="1.75cm" fo:margin-bottom="1.45cm" fo:margin-right="1.75cm" style:print-orientation="portrait"/></style:page-layout></office:automatic-styles>
<office:master-styles><style:master-page style:name="Standard" style:page-layout-name="A4"/></office:master-styles>
<office:body><office:text>{"".join(body)}</office:text></office:body>
</office:document>"""


def form(row, index, layout="classic", mode="normal"):
    check(layout in STYLES and mode in VARIANTS, "Макет")
    lines = [line.strip() for line in row["text"].strip().splitlines()]
    check(5 < len(lines) < 85 and all(len(t) < 1024 for t in lines), "Размер документа")
    pairs = [(i, m) for i, line in enumerate(lines) if (m := SUBTOTAL.fullmatch(line))]
    check(bool(pairs), "Не найдено итоговое поле")
    # Документ может содержать строку НДС после строки итога.
    # Разметка задаёт только контроль, в экранный вход идут все строки.
    totals = [
        (i, m)
        for i, m in pairs
        if re.match(r"(?:итог|всего|к оплате)", m[1], re.IGNORECASE)
    ]
    pos, match = (totals or pairs)[-1]
    title = match[1]
    raw = Decimal(re.sub(r"\s+", "", match[2]).replace(",", "."))
    check(
        raw == row["expected"]["total_amount"], "Печатный итог расходится с разметкой"
    )
    amount = int(raw * 100)
    if mode == "duplicate":
        lines.insert(pos + 1, lines[pos])
    elif mode == "revised":
        amount += 1
        rendered = f"{amount // 100:,}".replace(",", " ") + f",{amount % 100:02}"
        lines[pos] = lines[pos].replace(match[2], rendered, 1)
        match = SUBTOTAL.fullmatch(lines[pos])
        check(match is not None, "Не удалось создать изменение")
    printed = match[2] + " " + match[3]
    unit = MONEY.get(row["currency"], "")
    return Form(
        f"f{index:03}-{layout}-{mode}",
        layout,
        mode,
        title,
        printed,
        amount,
        unit,
        render(lines, layout),
    )


def convert(folder, forms, program):
    folder = Path(folder).resolve()
    check(
        not folder.exists() and 1 <= len(forms) <= 32,
        "Размер пакета или существующий путь",
    )
    folder.mkdir(parents=True)
    docs = []
    for f in forms:
        source = folder / (f.ident + ".fodt")
        check(
            re.fullmatch(
                r"f[0-9]{3}-(classic|ledger|inline)-(normal|duplicate|revised)", f.ident
            ),
            "Имя документа",
        )
        with source.open("x", encoding="utf8") as out:
            out.write(f.page)
        docs.append(source)
    with tempfile.TemporaryDirectory(prefix="writer-profile-", dir=folder) as tmp:
        exe = program or shutil.which("soffice")
        check(exe is not None, "Не установлен LibreOffice")
        subprocess.run(
            [
                exe,
                "--headless",
                "--norestore",
                "--nologo",
                "--nodefault",
                "-env:UserInstallation=" + Path(tmp).resolve().as_uri(),
                "--convert-to",
                "pdf:writer_pdf_Export",
                "--outdir",
                str(folder),
                *map(str, docs),
            ],
            check=True,
            capture_output=True,
            timeout=100,
            env={**os.environ, "SAL_USE_VCLPLUGIN": "svp"},
        )
    for d in docs:
        pdf = d.with_suffix(".pdf")
        check(
            pdf.is_file() and 2048 < pdf.stat().st_size < 1024 * 1024,
            "Нет печатной формы",
        )
