"""Tabulation, real spreadsheet output, a formatted document and a reply draft."""

from __future__ import annotations

import csv
import io
import zipfile
from collections import defaultdict
from email import policy
from email.message import EmailMessage
from html import escape

from .records import BOOK, HEAD, MAIN, PATCH, REPORT, STATES, TEAMS, ZONES, Invalid

SHEET_NS = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
REL_NS = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
PACKAGE_NS = "http://schemas.openxmlformats.org/package/2006/relationships"
XML = '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
GROUPS = {"zone": "Район", "team": "Бригада"}
TYPES = {
    BOOK: ("application", "vnd.openxmlformats-officedocument.spreadsheetml.sheet"),
    REPORT: ("text", "html"),
    MAIN: ("text", "csv"),
    PATCH: ("text", "csv"),
}


def unpack(data):
    stream = csv.reader(
        io.StringIO(data.decode("utf-8-sig")), delimiter=";", strict=True
    )
    if tuple(next(stream, [])) != HEAD:
        raise Invalid("Заголовки таблицы не совпадают.")
    rows = []
    for raw in stream:
        if len(rows) > 200 or len(raw) != 7:
            raise Invalid("Повреждённый реестр.")
        name, version, zone, team, state, qty, price = raw
        if zone not in ZONES or team not in TEAMS or state not in STATES:
            raise Invalid("Незнакомая строка реестра.")
        rows.append((name, int(version), zone, team, state, int(qty), int(price)))
    return rows


def aggregate(files, settings):
    data = unpack(files.read("work", MAIN))
    patches = unpack(files.read("work", PATCH))
    mode, scope, group, order = settings
    if mode == "latest":
        selected = {}
        for row in (*data, *patches):
            if row[0] not in selected or selected[row[0]][1] < row[1]:
                selected[row[0]] = row
        data = list(selected.values())
    elif mode == "all":
        data.extend(patches)
    output = defaultdict(lambda: [0, 0, 0])
    filtered = []
    for row in data:
        if scope != "all" and row[4] != scope:
            continue
        filtered.append(row)
        nums = output[row[2] if group == "zone" else row[3]]
        nums[0] += 1
        nums[1] += row[5]
        nums[2] += row[5] * row[6]
    grouped = [(name, *values) for name, values in output.items()]
    grouped.sort(
        key=lambda row: (
            row[0]
            if order == "name"
            else ((-1 if order == "big" else 1) * row[3], row[0])
        )
    )
    return filtered, grouped


def table(group, rows):
    return [
        (GROUPS[group], "Заказов", "Объём", "Сумма, ₽"),
        *rows,
        ("Итого", *(sum(r[i] for r in rows) for i in range(1, 4))),
    ]


def workbook(group, rows):
    # Numeric cells remain numeric for sorting and re-use in Excel/LibreOffice.
    body = []
    for i, row in enumerate(table(group, rows), 1):
        cells = []
        for char, value in zip("ABCD", row, strict=True):
            ref = f"{char}{i}"
            bold = i == 1 or i == len(rows) + 2
            if isinstance(value, str):
                cells.append(
                    f'<c r="{ref}" t="inlineStr" s="{int(bold)}"><is><t>{escape(value)}</t></is></c>'
                )
            else:
                cells.append(f'<c r="{ref}" s="{2 + int(bold)}"><v>{value}</v></c>')
        body.append(f'<row r="{i}">{"".join(cells)}</row>')
    sheet = (
        f'<worksheet xmlns="{SHEET_NS}"><sheetViews><sheetView workbookViewId="0">'
        '<pane ySplit="1" topLeftCell="A2" activePane="bottomLeft" state="frozen"/>'
        '</sheetView></sheetViews><cols><col min="1" max="4" width="19" customWidth="1"/></cols>'
        f'<sheetData>{"".join(body)}</sheetData><autoFilter ref="A1:D{len(rows) + 1}"/></worksheet>'
    )
    mime = "application/vnd.openxmlformats-officedocument.spreadsheetml."
    components = {
        "[Content_Types].xml": '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
        '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
        '<Default Extension="xml" ContentType="application/xml"/>'
        f'<Override PartName="/xl/workbook.xml" ContentType="{mime}sheet.main+xml"/>'
        f'<Override PartName="/xl/styles.xml" ContentType="{mime}styles+xml"/>'
        f'<Override PartName="/xl/worksheets/sheet1.xml" ContentType="{mime}worksheet+xml"/></Types>',
        "_rels/.rels": f'<Relationships xmlns="{PACKAGE_NS}"><Relationship Id="rId1" Type="{REL_NS}/officeDocument" Target="xl/workbook.xml"/></Relationships>',
        "xl/workbook.xml": f'<workbook xmlns="{SHEET_NS}" xmlns:r="{REL_NS}"><sheets><sheet name="Сводка" sheetId="1" r:id="rId1"/></sheets></workbook>',
        "xl/_rels/workbook.xml.rels": f'<Relationships xmlns="{PACKAGE_NS}"><Relationship Id="rId1" Type="{REL_NS}/worksheet" Target="worksheets/sheet1.xml"/>'
        f'<Relationship Id="rId2" Type="{REL_NS}/styles" Target="styles.xml"/></Relationships>',
        "xl/worksheets/sheet1.xml": sheet,
        "xl/styles.xml": f'<styleSheet xmlns="{SHEET_NS}">'
        '<fonts count="2"><font><sz val="11"/><name val="Calibri"/></font><font><b/><sz val="11"/><name val="Calibri"/></font></fonts>'
        '<fills count="2"><fill><patternFill patternType="none"/></fill><fill><patternFill patternType="gray125"/></fill></fills>'
        '<borders count="1"><border/></borders><cellStyleXfs count="1"><xf numFmtId="0" fontId="0" fillId="0" borderId="0"/></cellStyleXfs>'
        '<cellXfs count="4">'
        + "".join(
            f'<xf numFmtId="{3 if i >= 2 else 0}" fontId="{i % 2}" fillId="0" borderId="0" xfId="0" applyFont="1" applyNumberFormat="1"/>'
            for i in range(4)
        )
        + '</cellXfs><cellStyles count="1"><cellStyle name="Normal" xfId="0" builtinId="0"/></cellStyles></styleSheet>',
    }
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as book:
        for path, fragment in components.items():
            book.writestr(
                zipfile.ZipInfo(path, (2028, 1, 1, 0, 0, 0)),
                (XML + fragment).encode(),
                compress_type=zipfile.ZIP_DEFLATED,
            )
    return buffer.getvalue()


def document(group, rows, fields):
    name, leader, amount, heading, bold = fields
    heading = "h1" if heading else "p"
    mark = "strong" if bold else "span"
    parts = [
        '<!doctype html><html lang="ru"><meta charset="utf-8">',
        "<meta http-equiv=\"Content-Security-Policy\" content=\"default-src 'none'; style-src 'unsafe-inline'\">",
        f"<title>{escape(name)}</title>",
        "<style>body{max-width:760px;margin:4em auto;padding:12px;color:#153349;font:17px system-ui}h1{color:#085c57}table{width:100%;border-collapse:collapse}th,td{padding:11px;text-align:right;border-bottom:1px solid #ccd7dc}th{background:#d9f3e7}th:first-child,td:first-child{text-align:left}tr:last-child{background:#f1f5f5}strong{color:#006858}</style>",
        f"<{heading}>{escape(name)}</{heading}>",
        f"<p>Лидер по сумме — {escape(leader)}.</p>",
        f"<p><{mark}>Всего {amount} ₽</{mark}></p><table>",
    ]
    for i, row in enumerate(table(group, rows)):
        tag = "td" if i else "th"
        parts.append(
            "<tr>" + "".join(f"<{tag}>{escape(str(v))}</{tag}>" for v in row) + "</tr>"
        )
    return ("".join(parts) + "</table></html>").encode()


def draft(letter, body, attachments):
    msg = EmailMessage(policy=policy.SMTP)
    msg["To"] = letter.address
    msg["From"] = "shift@office.invalid"
    msg["Subject"] = "Re: " + letter.title
    msg["In-Reply-To"] = letter.ref
    msg.set_content(body)
    for filename, data in attachments:
        main, sub = TYPES[filename]
        msg.add_attachment(data, maintype=main, subtype=sub, filename=filename)
    if attachments:
        msg.set_boundary("=_reply_" + letter.key)
    return msg.as_bytes()
