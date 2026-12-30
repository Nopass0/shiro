"""Compact Open XML codecs for the specific workbooks and memos used here.

No Office installation, macros, formula execution, remote relationships, archive
extraction or shell calls. Deliberately not a general-purpose document reader.
"""

from __future__ import annotations

import io
import re
from dataclasses import dataclass
from datetime import date, timedelta
from decimal import Decimal
from xml.etree import ElementTree as ET
from xml.sax.saxutils import escape
from zipfile import ZIP_DEFLATED, ZIP_STORED, BadZipFile, ZipFile, ZipInfo

REL = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
PKG = "http://schemas.openxmlformats.org/package/2006/relationships"
SHEET = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
WORD = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
TYPES = "http://schemas.openxmlformats.org/package/2006/content-types"
NS = "{" + SHEET + "}"
W = "{" + WORD + "}"
XML = '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
EPOCH = date(1899, 12, 30)
MAX_DATA = 20 * 1024 * 1024


def _x(value):
    value = str(value)
    if len(value) > 12000 or re.search(r"[\x00-\x08\x0b-\x0c\x0e-\x1f]", value):
        raise ValueError("Некорректный текст в документе.")
    return escape(value, {'"': "&quot;"})


def _relationships(parts):
    inner = "".join(
        f'<Relationship Id="rId{i}" Type="{REL}/{kind}" Target="{_x(target)}"/>'
        for i, (kind, target) in enumerate(parts, 1)
    )
    return f'<Relationships xmlns="{PKG}">{inner}</Relationships>'


def _container(main, kinds, files):
    overrides = "".join(
        f'<Override PartName="/{name}" ContentType="application/vnd.openxmlformats-officedocument.{fmt}+xml"/>'
        for name, fmt in kinds.items()
    )
    start = {
        "[Content_Types].xml": f'<Types xmlns="{TYPES}"><Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/><Default Extension="xml" ContentType="application/xml"/>{overrides}</Types>',
        "_rels/.rels": _relationships([("officeDocument", main)]),
    }
    stream = io.BytesIO()
    with ZipFile(stream, "w") as z:
        for filename, content in {**start, **files}.items():
            entry = ZipInfo(filename, date_time=(2020, 1, 1, 0, 0, 0))
            entry.create_system = 0
            entry.external_attr = 0x20
            z.writestr(
                entry,
                (XML + content).encode("utf-8"),
                compress_type=ZIP_DEFLATED,
                compresslevel=5,
            )
    return stream.getvalue()


def _xml(data):
    if (
        len(data) > MAX_DATA
        or b"\x00" in data
        or re.search(rb"<!\s*(?:DOCTYPE|ENTITY)", data, re.IGNORECASE)
    ):
        raise ValueError("Недопустимая разметка Office.")
    return ET.fromstring(data)


def _open(data, main, kind):
    if len(data) > 8 * 1024 * 1024:
        raise ValueError("Слишком большой документ.")
    try:
        with ZipFile(io.BytesIO(data)) as z:
            entries = z.infolist()
            names = set(z.namelist())
            if (
                len(entries) > 96
                or len(entries) != len(names)
                or sum(t.file_size for t in entries) > MAX_DATA
            ):
                raise ValueError("Недопустимый размер архива.")
            for t in entries:
                n = t.filename
                if (
                    any(part in ("..", ".", "") for part in n.split("/"))
                    or "\\" in n
                    or ":" in n
                    or not n.endswith((".xml", ".rels"))
                    or t.compress_type not in (ZIP_STORED, ZIP_DEFLATED)
                    or t.flag_bits & 1
                ):
                    raise ValueError("Недопустимое содержимое документа.")
            blobs = {s: z.read(s) for s in names}
    except (BadZipFile, RuntimeError, NotImplementedError, EOFError) as e:
        raise ValueError("Повреждён документ Office.") from e
    root = _xml(blobs["[Content_Types].xml"])
    wanted = "application/vnd.openxmlformats-officedocument." + kind + "+xml"
    if root.tag != "{" + TYPES + "}Types" or not any(
        k.get("PartName") == "/" + main and k.get("ContentType") == wanted for k in root
    ):
        raise ValueError("Тип файла Office не совпадает с заданием.")
    for name, blob in blobs.items():
        if name.endswith(".rels"):
            for node in _xml(blob):
                dest = node.get("Target", "")
                if (
                    node.get("TargetMode", "Internal") != "Internal"
                    or ":" in dest
                    or "\\" in dest
                    or ".." in dest.split("/")
                ):
                    raise ValueError("Внешние связи не поддерживаются.")
    if not any(
        n.get("Target", "").lstrip("/") == main
        and n.get("Type") == REL + "/officeDocument"
        for n in _xml(blobs["_rels/.rels"])
    ):
        raise ValueError("Отсутствует основная связь пакета.")
    return blobs


@dataclass(frozen=True)
class Formula:
    expression: str
    value: Decimal


def column(n):
    if not 1 <= n <= 40:
        raise ValueError("Номер столбца вне границ.")
    return chr(64 + n) if n <= 26 else "A" + chr(64 + n - 26)


def _formula(expr):
    if not re.fullmatch(r"SUM\(([A-Z]{1,2})[1-9]\d{0,3}:\1[1-9]\d{0,3}\)", expr):
        raise ValueError("Поддерживается только суммирование одного столбца.")
    return expr


def _cell(pos, v, header=False):
    if v is None or v == "":
        return ""
    if isinstance(v, Formula):
        return f'<c r="{pos}" s="5"><f>{_formula(v.expression)}</f><v>{v.value:.2f}</v></c>'
    if type(v) is int:
        return f'<c r="{pos}" s="2"><v>{v}</v></c>'
    if isinstance(v, Decimal):
        if not v.is_finite():
            raise ValueError("Сумма не задана.")
        return f'<c r="{pos}" s="3"><v>{v:.2f}</v></c>'
    if isinstance(v, date):
        return f'<c r="{pos}" s="4"><v>{(v - EPOCH).days}</v></c>'
    return f'<c r="{pos}" t="inlineStr" s="{1 if header else 0}"><is><t xml:space="preserve">{_x(v)}</t></is></c>'


def _sheet(rows):
    if (
        not rows
        or not rows[0]
        or len(rows) > 4096
        or any(len(row) != len(rows[0]) for row in rows)
    ):
        raise ValueError("Нужна непустая прямоугольная таблица.")
    cells = []
    widths = []
    for j, h in enumerate(rows[0]):
        width = max(
            [len(str(h)) + 4, 12]
            + [
                max(map(len, str(row[j]).split("\n"))) + 3
                for row in rows[1:41]
                if row[j] is not None and not isinstance(row[j], Formula)
            ]
        )
        if any(isinstance(r[j], Decimal) for r in rows[1:41]):
            width = max(17, width)
        widths.append(
            f'<col min="{j + 1}" max="{j + 1}" width="{min(width, 52)}" customWidth="1"/>'
        )
    for i, row in enumerate(rows, 1):
        content = "".join(
            _cell(column(j) + str(i), v, i == 1) for j, v in enumerate(row, 1)
        )
        height = (
            30
            if any(isinstance(v, str) and "\n" in v for v in row)
            else (25 if i == 1 else 19)
        )
        cells.append(f'<row r="{i}" ht="{height}" customHeight="1">{content}</row>')
    last = column(len(rows[0]))
    counts_total = any(isinstance(v, Formula) for v in rows[-1])
    return (
        f'<worksheet xmlns="{SHEET}"><dimension ref="A1:{last}{len(rows)}"/>'
        '<sheetViews><sheetView workbookViewId="0" showGridLines="1">'
        '<pane ySplit="1" topLeftCell="A2" activePane="bottomLeft" state="frozen"/>'
        '<selection pane="bottomLeft" activeCell="A2" sqref="A2"/></sheetView></sheetViews>'
        f'<sheetFormatPr defaultRowHeight="18"/><cols>{"".join(widths)}</cols>'
        f'<sheetData>{"".join(cells)}</sheetData><autoFilter ref="A1:{last}{len(rows) - int(counts_total)}"/>'
        '<pageMargins left="0.3" right="0.3" top="0.6" bottom="0.6" header="0.2" footer="0.2"/>'
        '<pageSetup orientation="landscape" paperSize="9"/></worksheet>'
    )


def _styles():
    formats = ""
    for i, (num, font, fill) in enumerate(
        ((0, 0, 0), (0, 1, 2), (1, 0, 0), (164, 0, 0), (165, 0, 0), (164, 2, 3))
    ):
        side = "left" if i < 2 else "right"
        formats += f'<xf numFmtId="{num}" fontId="{font}" fillId="{fill}" borderId="0" xfId="0" applyFont="1" applyFill="1" applyAlignment="1" applyNumberFormat="1"><alignment horizontal="{side}" vertical="center" wrapText="1"/></xf>'
    return (
        f'<styleSheet xmlns="{SHEET}">'
        '<numFmts count="2"><numFmt numFmtId="164" formatCode="#,##0.00;[Red](#,##0.00);0.00"/>'
        '<numFmt numFmtId="165" formatCode="dd.mm.yyyy"/></numFmts>'
        '<fonts count="3"><font><sz val="10"/><color rgb="FF19364A"/><name val="Calibri"/></font>'
        '<font><b/><sz val="11"/><color rgb="FFFFFFFF"/><name val="Calibri"/></font>'
        '<font><b/><sz val="11"/><color rgb="FF105B4C"/><name val="Calibri"/></font></fonts>'
        '<fills count="4"><fill><patternFill patternType="none"/></fill><fill><patternFill patternType="gray125"/></fill>'
        '<fill><patternFill patternType="solid"><fgColor rgb="FF17485D"/><bgColor indexed="64"/></patternFill></fill>'
        '<fill><patternFill patternType="solid"><fgColor rgb="FFE1F4EB"/><bgColor indexed="64"/></patternFill></fill></fills>'
        '<borders count="1"><border><left/><right/><top/><bottom/><diagonal/></border></borders>'
        '<cellStyleXfs count="1"><xf numFmtId="0" fontId="0" fillId="0" borderId="0"/></cellStyleXfs>'
        f'<cellXfs count="6">{formats}</cellXfs><cellStyles count="1"><cellStyle name="Normal" xfId="0" builtinId="0"/></cellStyles></styleSheet>'
    )


def workbook(sheets):
    if not sheets or len(sheets) > 5:
        raise ValueError("Число листов вне границ практики.")
    main = "xl/workbook.xml"
    kinds = {main: "spreadsheetml.sheet.main", "xl/styles.xml": "spreadsheetml.styles"}
    files = {"xl/styles.xml": _styles()}
    rels = []
    tabs = []
    for i, (name, rows) in enumerate(sheets.items(), 1):
        if not 1 <= len(name) <= 31 or re.search(r"[:*?/\\\[\]]", name):
            raise ValueError("Недопустимое имя листа.")
        tabs.append(f'<sheet name="{_x(name)}" sheetId="{i}" r:id="rId{i}"/>')
        target = f"worksheets/sheet{i}.xml"
        rels.append(("worksheet", target))
        kinds["xl/" + target] = "spreadsheetml.worksheet"
        files["xl/" + target] = _sheet(rows)
    files["xl/_rels/workbook.xml.rels"] = _relationships(
        [*rels, ("styles", "styles.xml")]
    )
    files[main] = (
        f'<workbook xmlns="{SHEET}" xmlns:r="{REL}"><bookViews><workbookView activeTab="0"/></bookViews><sheets>{"".join(tabs)}</sheets><calcPr calcId="191029" fullCalcOnLoad="1"/></workbook>'
    )
    return _container(main, kinds, files)


def _value(node, strings, styles):
    t = node.get("t", "n")
    value = node.findtext(NS + "v", "")
    formula = node.find(NS + "f")
    if formula is not None:
        return Formula(_formula(formula.text or ""), _decimal(value))
    if t == "inlineStr":
        return "".join(t.text or "" for t in node.iter(NS + "t"))
    if t == "s":
        if not value.isdecimal():
            raise ValueError("Неверный индекс общей строки.")
        return strings[int(value)]
    if t == "d":
        return date.fromisoformat(value[:10])
    if t == "str":
        return value
    if t != "n":
        raise ValueError("Недопустимое значение ячейки.")
    if not value:
        return None
    number = _decimal(value)
    style = int(node.get("s", "0"))
    if style < 0 or style >= len(styles):
        raise ValueError("Неизвестный стиль ячейки.")
    kind = styles[style]
    if kind == "date":
        if number != number.to_integral_value() or not 1 <= number <= 100000:
            raise ValueError("Дата в таблице вне границ.")
        return EPOCH + timedelta(days=int(number))
    if kind == "number" and number == number.to_integral_value():
        return int(number)
    return number


def _decimal(value):
    if not re.fullmatch(r"-?\d{1,15}(?:\.\d{1,12})?", value):
        raise ValueError("Не удалось прочитать число в книге.")
    return Decimal(value)


def read_book(data):
    main = "xl/workbook.xml"
    blobs = _open(data, main, "spreadsheetml.sheet.main")
    book = _xml(blobs[main])
    links = {
        r.get("Id"): r.get("Target", "")
        for r in _xml(blobs["xl/_rels/workbook.xml.rels"])
        if r.get("Type") == REL + "/worksheet"
    }
    tabs = book.findall(NS + "sheets/" + NS + "sheet")
    if not tabs or len(tabs) > 5 or book.tag != NS + "workbook":
        raise ValueError("Не найдены рабочие листы.")
    strings = []
    if "xl/sharedStrings.xml" in blobs:
        strings = [
            "".join(t.text or "" for t in s.iter(NS + "t"))
            for s in _xml(blobs["xl/sharedStrings.xml"])
        ]
    styles = ["number"]
    if "xl/styles.xml" in blobs:
        root = _xml(blobs["xl/styles.xml"])
        fmt = {
            int(n.get("numFmtId")): n.get("formatCode", "").lower()
            for n in root.findall(NS + "numFmts/" + NS + "numFmt")
        }
        styles = []
        for v in root.findall(NS + "cellXfs/" + NS + "xf"):
            number = int(v.get("numFmtId", "0"))
            code = fmt.get(number, "")
            styles.append(
                "date"
                if number in (14, 15, 16, 17) or ("y" in code and "d" in code)
                else "money"
                if number in (2, 4) or ".00" in code
                else "number"
            )
    result = {}
    for tab in tabs:
        name = tab.attrib["name"]
        target = links[tab.attrib["{" + REL + "}id"]]
        key = target[1:] if target.startswith("/xl/") else "xl/" + target
        root = _xml(blobs[key])
        if (
            root.tag != NS + "worksheet"
            or name in result
            or tab.get("state", "visible") != "visible"
        ):
            raise ValueError("Неверный лист книги.")
        rows = []
        for n, row in enumerate(root.findall(NS + "sheetData/" + NS + "row"), 1):
            if (
                n > 4096
                or int(row.get("r", 0)) != n
                or row.get("hidden", "0") not in ("0", "false")
            ):
                raise ValueError("Неожиданный номер или скрытая строка.")
            values = []
            for cell in row.findall(NS + "c"):
                pos = re.fullmatch(r"([A-Z]{1,2})([0-9]{1,4})", cell.get("r", ""))
                if not pos or int(pos[2]) != n:
                    raise ValueError("Неверный адрес ячейки.")
                j = 0
                for c in pos[1]:
                    j = j * 26 + ord(c) - 64
                if not len(values) < j <= 40:
                    raise ValueError("Ячейка вне таблицы.")
                values.extend([None] * (j - len(values) - 1))
                values.append(_value(cell, strings, styles))
            if not rows and not values:
                raise ValueError("Нет заголовка.")
            if rows:
                if len(values) > len(rows[0]):
                    raise ValueError("Лишний столбец в таблице.")
                values.extend([None] * (len(rows[0]) - len(values)))
            rows.append(values)
        if not rows:
            raise ValueError("Пустой лист.")
        result[name] = rows
    return result


def _wp(text, style="Normal", right=False):
    lines = "".join(
        "<w:r>"
        + ("<w:br/>" if i else "")
        + f'<w:t xml:space="preserve">{_x(part)}</w:t></w:r>'
        for i, part in enumerate(text.split("\n"))
    )
    alignment = '<w:jc w:val="right"/>' if right else ""
    return f'<w:p><w:pPr><w:pStyle w:val="{style}"/>{alignment}</w:pPr>{lines}</w:p>'


def _wt(rows, ledger=False):
    if (
        not rows
        or not 1 <= len(rows[0]) <= 7
        or any(len(r) != len(rows[0]) for r in rows)
        or len(rows) > 256
    ):
        raise ValueError("Таблица записки должна помещаться на странице по ширине.")
    high = [max(min(24, len(str(row[j]))) for row in rows) for j in range(len(rows[0]))]
    ratios = [max(7, a) for a in high]
    widths = [round(9600 * v / sum(ratios)) for v in ratios]
    if ledger:
        if len(widths) != 4:
            raise ValueError("Нужны название и три столбца сумм.")
        # Оставляем место для отрицательного значения с 13 цифрами.
        # Короткие числа отдают лишнюю ширину названию столбца.
        amounts = [min(2330, max(1450, 230 + 102 * v)) for v in high[1:]]
        widths = [9600 - sum(amounts), *amounts]
    grid = "".join(f'<w:gridCol w:w="{v}"/>' for v in widths)
    margins = "".join(
        f'<w:{k} w:w="80" w:type="dxa"/>' for k in ("top", "left", "bottom", "right")
    )
    borders = ""
    align = ""
    if ledger:
        lines = "".join(
            f'<w:{side} w:val="single" w:sz="5" w:color="D9D9D9"/>'
            for side in ("top", "left", "bottom", "right", "insideH", "insideV")
        )
        borders = f"<w:tblBorders>{lines}</w:tblBorders>"
        align = '<w:vAlign w:val="center"/>'
    body = []
    for i, row in enumerate(rows):
        head = "<w:tblHeader/>" if i == 0 else ""
        bg = "17485D" if not i else "EDF5F7" if i % 2 else "F8FBFC"
        if ledger and i % 2:
            bg = "FFFFFF"
        cells = []
        for j, cell in enumerate(row):
            inner = _wp(str(cell), "TableHead" if i == 0 else "TableText", j > 0)
            cells.append(
                f'<w:tc><w:tcPr><w:tcW w:w="{widths[j]}" w:type="dxa"/><w:shd w:val="clear" w:fill="{bg}"/>{align}</w:tcPr>{inner}</w:tc>'
            )
        body.append(
            f"<w:tr><w:trPr><w:cantSplit/>{head}</w:trPr>{''.join(cells)}</w:tr>"
        )
    return (
        f'<w:tbl><w:tblPr><w:tblW w:w="9600" w:type="dxa"/>{borders}<w:tblLayout w:type="fixed"/>'
        f"<w:tblCellMar>{margins}</w:tblCellMar></w:tblPr><w:tblGrid>{grid}</w:tblGrid>{''.join(body)}</w:tbl>"
    )


def _word_styles(ledger=False):
    parts = []
    for style, size, color, bold, before, after in (
        ("Normal", 22, "203A49", False, 0, 100),
        ("Title", 36, "123D52", True, 60, 160),
        ("Heading1", 26, "126956", True, 220, 100),
        ("TableHead", 19, "FFFFFF", True, 0, 0),
        ("TableText", 19, "254052", False, 0, 0),
    ):
        if ledger and style in {"Title", "Heading1"}:
            color = "000000"
        default = ' w:default="1"' if style == "Normal" else ""
        extra = "<w:b/>" if bold else ""
        keep = "<w:keepNext/>" if style in {"Title", "Heading1"} else ""
        outline = '<w:outlineLvl w:val="0"/>' if style == "Heading1" else ""
        name = "heading 1" if style == "Heading1" else style
        parts.append(
            f'<w:style w:type="paragraph"{default} w:styleId="{style}"><w:name w:val="{name}"/><w:qFormat/>'
            f'<w:pPr>{keep}<w:spacing w:before="{before}" w:after="{after}" w:line="260" w:lineRule="auto"/>{outline}</w:pPr>'
            f'<w:rPr><w:rFonts w:ascii="Calibri" w:hAnsi="Calibri" w:cs="Calibri"/>{extra}<w:color w:val="{color}"/>'
            f'<w:sz w:val="{size}"/><w:lang w:val="ru-RU"/></w:rPr></w:style>'
        )
    return f'<w:styles xmlns:w="{WORD}">{"".join(parts)}</w:styles>'


def document(title, paragraphs, tables, *, ledger=False):
    main = "word/document.xml"
    body = [_wp(title, "Title"), *(_wp(t) for t in paragraphs)]
    for caption, table in tables:
        body.extend([_wp(caption, "Heading1"), _wt(table, ledger)])
    size = 'w:w="12240" w:h="15840"' if ledger else 'w:w="11906" w:h="16838"'
    page = (
        f'<w:sectPr><w:pgSz {size}/>'
        '<w:pgMar w:top="1100" w:bottom="1100" w:left="1150" w:right="1150" w:header="560" w:footer="560" w:gutter="0"/>'
        "</w:sectPr>"
    )
    files = {
        main: f'<w:document xmlns:w="{WORD}"><w:body>{"".join(body)}{page}</w:body></w:document>',
        "word/_rels/document.xml.rels": _relationships([("styles", "styles.xml")]),
        "word/styles.xml": _word_styles(ledger),
    }
    return _container(
        main,
        {
            main: "wordprocessingml.document.main",
            "word/styles.xml": "wordprocessingml.styles",
        },
        files,
    )


def _paragraph(p):
    pieces = []
    for n in p.iter():
        if n.tag == W + "t":
            pieces.append(n.text or "")
        elif n.tag in (W + "br", W + "cr"):
            pieces.append("\n")
        elif n.tag == W + "tab":
            pieces.append("\t")
    return "".join(pieces)


def read_document(data):
    main = "word/document.xml"
    root = _xml(_open(data, main, "wordprocessingml.document.main")[main])
    body = root.find(W + "body")
    if root.tag != W + "document" or body is None or len(body) > 128:
        raise ValueError("Неверный документ.")
    for n in body.iter():
        if n.tag in {
            W + "instrText",
            W + "fldSimple",
            W + "object",
            W + "altChunk",
            W + "vanish",
        }:
            raise ValueError("В учебной записке не разрешены поля и вложенные объекты.")
    paragraphs = []
    tables = []
    for node in body:
        if node.tag == W + "p":
            paragraphs.append(_paragraph(node))
        elif node.tag == W + "tbl":
            rows = []
            for raw in node.findall(W + "tr"):
                row = [
                    "\n".join(_paragraph(p) for p in cell.findall(W + "p"))
                    for cell in raw.findall(W + "tc")
                ]
                if not row or len(row) > 7 or len(rows) >= 256:
                    raise ValueError("Некорректная таблица в записке.")
                rows.append(row)
            tables.append(rows)
        elif node.tag != W + "sectPr":
            raise ValueError("Неизвестная часть записки.")
    return paragraphs, tables
