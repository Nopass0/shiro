"""Локальная сверка переданных байтов CSV/XLSX. Нет путей, запуска Office и сети."""

from __future__ import annotations

import base64
import csv
import hashlib
import io
import json
import re
import sys
import zipfile
import zlib
from decimal import Decimal
from xml.etree import ElementTree
from xml.etree.ElementTree import ParseError

from shira.deskwork.office import NS, REL, Formula, _xml, column, read_book, workbook

LIMIT = 1 << 20
MAX_OUT = 2 << 20
MAX_ROWS = 4094
MAX_COLS = 40
MAX_CENTS = 999_999_999_999_999
MAX_AUDIT = 64 << 10
CONTROL = re.compile(
    r"[\x00-\x08\x0b-\x0c\x0e-\x1f\x7f-\x9f\u061c\u200b-\u200f\u202a-\u202e\u2066-\u2069\ufeff]"
)
AMOUNT = re.compile(
    r"([+-]?)([0-9]{1,13}|[0-9]{1,3}(?: [0-9]{3}){1,4})(?:([.,])([0-9]{1,2}))?(?: *(?:₽|руб\.?|RUB))?",
    re.IGNORECASE,
)
LABELS = {"итого", "итог", "всего", "total", "grand total"}
MISSING = "Не хватает исходных чисел"


def amount_unit(label):
    """Строгая явная единица. Смешанные и составные подписи не сравниваем."""
    m = re.fullmatch(r"(.+?)[, ]+([₽€$]|шт\.?)", label.casefold().strip())
    if not m or re.search(
        r"[₽€$%£¥₴₸₹]|\b(?:шт|штук[аи]?|руб|рубл[ьяей]+|rub|евро|eur|usd|доллар[аыов]*)\b",
        m[1],
    ):
        return ""
    return m[2].rstrip(".")


def safe_unit(label, cells, values):
    unit = amount_unit(label)
    if not unit or any(v is None for v in values):
        return ""
    if unit == "шт" and any(v % 100 for v in values):
        return ""
    if unit != "₽" and any(
        isinstance(s, str) and re.search("₽|руб|rub", s, re.IGNORECASE) for s in cells
    ):
        return ""
    return unit


class Invalid(ValueError):
    pass


class CsvRetry(Invalid):
    """Проверено, что внутри письма единственная таблица CSV."""


def clean(v):
    if isinstance(v, str) and (len(v) > 4000 or CONTROL.search(v)):
        raise Invalid("В таблице слишком длинный текст или управляющие символы.")
    if isinstance(v, Decimal) and (
        not v.is_finite() or abs(v * 100) > MAX_CENTS or v * 100 != int(v * 100)
    ):
        raise Invalid(
            "В книге есть числа с лишними знаками после запятой или слишком большой суммой."
        )
    return v


def cents(value):
    if isinstance(value, Formula):
        value = value.value
    if type(value) is int or isinstance(value, Decimal):
        number = value * 100
    elif isinstance(value, str):
        value = (
            value.strip()
            .replace("\u00a0", " ")
            .replace("\u202f", " ")
            .replace("−", "-")
        )
        negative = value.startswith("(") and value.endswith(")")
        if negative:
            value = value[1:-1].strip()
        m = AMOUNT.fullmatch(value)
        if not m or negative and m[1]:
            return None
        number = int(m[2].replace(" ", "")) * 100 + int((m[4] or "").ljust(2, "0"))
        if negative or m[1] == "-":
            number = -number
    else:
        return None
    return int(number) if abs(number) <= MAX_CENTS and int(number) == number else None


def money(n):
    if n is None:
        return ""
    return (
        ("−" if n < 0 else "")
        + f"{abs(n) // 100:,}".replace(",", " ")
        + f",{abs(n) % 100:02d}"
    )


def numeric(n):
    return None if n is None else Decimal(n).scaleb(-2)


def text(v):
    if isinstance(v, Formula):
        return str(v.value)
    return "" if v is None else str(v)


def key(v):
    return " ".join(text(v).split()).casefold().rstrip(":").strip()


def decode(raw, encoding):
    if encoding == "cp1251":
        return raw.decode("cp1251"), "Windows-1251"
    if raw.startswith((b"\xff\xfe", b"\xfe\xff")):
        return raw.decode("utf-16"), "UTF-16"
    try:
        return raw.decode("utf-8-sig"), "UTF-8"
    except UnicodeDecodeError as err:
        raise Invalid(
            "CSV не похож на UTF-8. Для старых выгрузок выбери Windows-1251."
        ) from err


def csv_data(raw, encoding, separator="auto"):
    source, codec = decode(raw, encoding)
    choices = []
    for sep, name in ((";", "точка с запятой"), ("\t", "табуляция"), (",", "запятая")):
        if separator != "auto" and sep != separator:
            continue
        rows = []
        try:
            for row in csv.reader(
                io.StringIO(source, newline=""), delimiter=sep, strict=True
            ):
                if not row and not rows:
                    continue
                if (
                    not 2 <= len(row) <= MAX_COLS
                    or rows
                    and len(row) != len(rows[0])
                    or len(rows) > MAX_ROWS
                ):
                    break
                rows.append(
                    [v.replace("\r\n", "\n").replace("\r", "\n") or None for v in row]
                )
            else:
                if len(rows) >= 2:
                    choices.append((rows, name))
        except csv.Error:
            continue
    if len(choices) > 1:
        raise Invalid(
            "Подходят несколько разделителей CSV. Выбери нужный и проверь первые строки."
        )
    if not choices:
        raise Invalid(
            "У CSV должны быть заголовки и строки одинаковой ширины. Поддерживаются точка с запятой, запятая и табуляция."
        )
    rows, sep = choices[0]
    return {"Таблица": rows}, f"CSV · {codec} · {sep}"


def normalize_numbers(root):
    """Некоторые XLSX записывают 661.07 как 661.0700000000001.

    Принимаем замену лишь при тождестве в двоичном формате ячейки.
    Суммы с настоящими долями копейки остаются ошибкой.
    """
    changed = False
    for cell in root.iter(NS + "c"):
        if cell.get("t", "n") != "n":
            continue
        value = cell.find(NS + "v")
        if (
            value is None
            or not value.text
            or not re.fullmatch(r"-?[0-9]{1,13}\.[0-9]{3,18}", value.text)
        ):
            continue
        x = Decimal(value.text)
        amount = x.quantize(Decimal("0.01"))
        if float(x) != float(amount):
            raise Invalid("В книге есть числа с долями копейки.")
        value.text = format(amount, "f")
        changed = True
    return changed


def guarded_book(raw):
    """Только обычные листы. Пустой объект рисования Calc можно отбросить."""
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        entries = z.infolist()
        if (
            len(entries) > 80
            or len({f.filename.casefold() for f in entries}) != len(entries)
            or sum(f.file_size for f in entries) > 8 * LIMIT
        ):
            raise Invalid("Слишком сложная книга. Сохрани нужную таблицу в CSV.")
        ignored = set()
        rewritten = {}
        ratios = set()
        time_styles = set()
        used = set()
        for f in entries:
            name = f.filename
            if (
                name.startswith(("xl/externalLinks/", "xl/embeddings/"))
                or f.flag_bits & 1
                or f.file_size > 4 * LIMIT
                and not re.fullmatch(r"xl/worksheets/sheet[0-9]+\.xml", name)
                or name != f.orig_filename
            ):
                raise Invalid("В книге обнаружена неподдерживаемая часть.")
            if not name.endswith((".xml", ".rels")) or f.compress_type not in (
                zipfile.ZIP_DEFLATED,
                zipfile.ZIP_STORED,
            ):
                raise Invalid(
                    "Поддерживаются книги без макросов, вложений и изображений."
                )
            if name == "xl/workbook.xml":
                prop = _xml(z.read(f)).find(NS + "workbookPr")
                if prop is not None and prop.get("date1904", "0") not in ("0", "false"):
                    raise Invalid("Система дат 1904 не поддерживается. Используй CSV.")
            if name == "xl/_rels/workbook.xml.rels":
                for link in _xml(z.read(f)):
                    if link.get("Type") == REL + "/worksheet" and not re.fullmatch(
                        r"(?:/xl/)?worksheets/sheet[0-9]+\.xml", link.get("Target", "")
                    ):
                        raise Invalid("Необычное расположение листов. Используй CSV.")
            if re.fullmatch(r"xl/worksheets/_rels/sheet[0-9]+\.xml\.rels", name):
                children = list(_xml(z.read(f)))
                if all(
                    node.get("Type") == REL + "/drawing"
                    and node.get("TargetMode", "Internal") == "Internal"
                    and re.fullmatch(
                        r"\.\./drawings/drawing[0-9]+\.xml", node.get("Target", "")
                    )
                    and not len(_xml(z.read("xl/" + node.get("Target")[3:])))
                    for node in children
                ):
                    ignored.add(name)
                else:
                    raise Invalid(
                        "Связи листа не поддерживаются. Экспортируй значения в CSV."
                    )
            if re.fullmatch(r"xl/worksheets/sheet[0-9]+\.xml", name):
                root = _xml(z.read(f))
                used.update(c.get("s", "0") for c in root.iter(NS + "c"))
                if (
                    any(
                        c.get("hidden", "0") not in ("0", "false")
                        for c in root.iter(NS + "col")
                    )
                    or root.find(NS + "mergeCells") is not None
                ):
                    raise Invalid(
                        "В книге есть скрытые столбцы или объединённые ячейки."
                    )
                for elem in root.iter(NS + "f"):
                    if elem.attrib:
                        raise Invalid("Составные формулы не поддерживаются.")
                for cell in root.iter(NS + "c"):
                    if cell.get("t") == "d" and not re.fullmatch(
                        r"[0-9]{4}-[0-9]{2}-[0-9]{2}", cell.findtext(NS + "v", "")
                    ):
                        raise Invalid(
                            "Время в ячейках не поддерживается. Используй CSV."
                        )
                if normalize_numbers(root):
                    rewritten[name] = ElementTree.tostring(root, encoding="utf-8")
                del root
            if name == "xl/styles.xml":
                root = _xml(z.read(f))
                percent_ids = {"9", "10"} | {
                    m.get("numFmtId")
                    for m in root.iter(NS + "numFmt")
                    if "%" in m.get("formatCode", "")
                }
                ratios.update(
                    str(i)
                    for i, m in enumerate(root.findall(NS + "cellXfs/" + NS + "xf"))
                    if m.get("numFmtId") in percent_ids
                )
                time_ids = {"18", "19", "20", "21", "22", "45", "46", "47"} | {
                    m.get("numFmtId")
                    for m in root.iter(NS + "numFmt")
                    if re.search(
                        r"(?:h+:|:m+|:s+)", m.get("formatCode", ""), re.IGNORECASE
                    )
                }
                time_styles.update(
                    str(i)
                    for i, m in enumerate(root.findall(NS + "cellXfs/" + NS + "xf"))
                    if m.get("numFmtId") in time_ids
                )
        if ratios & used:
            raise Invalid(
                "В книге есть процентные ячейки. Перенеси нужные значения в CSV."
            )
        if time_styles & used:
            raise Invalid("Время в ячейках не поддерживается. Используй CSV.")
        if ignored or rewritten:
            buf = io.BytesIO()
            with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as out:
                for item in entries:
                    if item.filename in rewritten:
                        out.writestr(item.filename, rewritten[item.filename])
                    elif item.filename not in ignored:
                        out.writestr(item.filename, z.read(item))
            raw = buf.getvalue()
    books = read_book(raw)
    if (
        sum(sum(len(r) for r in rows) for rows in books.values()) > 165000
        or sum(
            len(c)
            for rows in books.values()
            for row in rows
            for c in row
            if isinstance(c, str)
        )
        > 1_500_000
    ):
        raise Invalid("Слишком много ячеек. Раздели файл на части.")
    return books, "XLSX · значения ячеек"


def table(raw, kind, sheet, encoding, separator, alternatives):
    if kind == "csv":
        books, codec = csv_data(raw, encoding, separator)
    else:
        books, codec = guarded_book(raw)
    names = list(books)
    if not 0 <= sheet < len(names) or any(
        len(n) > 31 or not clean(n).strip() for n in names
    ):
        raise Invalid("Не найден выбранный лист.")
    if alternatives is not None and len(names) > 1:
        alternatives.extend(names)
    rows = books[names[sheet]]
    if not 2 <= len(rows) <= MAX_ROWS + 1 or not 2 <= len(rows[0]) <= MAX_COLS:
        raise Invalid("Нужны заголовки, от 1 до 4 094 строк и от 2 до 40 столбцов.")
    for row in rows:
        for value in row:
            clean(value)
    headers = rows[0]
    if any(
        not isinstance(v, str)
        or not 1 <= len(v.strip()) <= 80
        or "\n" in v
        or "\t" in v
        for v in headers
    ) or len({key(v) for v in headers}) != len(headers):
        raise Invalid("В первой строке нужны короткие, разные, непустые заголовки.")
    labels = [
        (i, j)
        for i, row in enumerate(rows[1:], 1)
        for j, v in enumerate(row)
        if key(v) in LABELS
    ]
    if labels and (len(labels) != 1 or labels[0][0] != len(rows) - 1):
        raise Invalid(
            "Есть промежуточные итоги. Оставь один итог в конце или только исходные строки."
        )
    last = rows[-1] if labels else None
    body = rows[1:-1] if labels else rows[1:]
    if not body or any(not any(key(v) for v in row) for row in body):
        raise Invalid("Есть пустые строки или нет исходных данных.")
    for i, row in enumerate(rows):
        for j, v in enumerate(row):
            if isinstance(v, Formula):
                col = column(j + 1)
                if row is not last or v.expression != f"SUM({col}2:{col}{i})":
                    raise Invalid(
                        "Поддерживается только SUM по полному столбцу в строке итогов."
                    )
                clean(v.value)
    return names, codec, headers, body, last


def check_column(body, last, j, name):
    if last is not None and key(last[j]) in LABELS:
        return None
    vals = [cents(row[j]) for row in body]
    have = sum(v is not None for v in vals)
    if have == 0:
        return None
    errors = [i for i, v in enumerate(vals, 2) if v is None]
    checked = None if errors else sum(vals)
    old = None if last is None else cents(last[j])
    delta = None if checked is None or old is None else checked - old
    if any(v is not None and abs(v) > MAX_CENTS for v in (checked, old, delta)):
        raise Invalid("Расчёт превышает разрядность XLSX.")
    if errors:
        state = MISSING
    elif last is None:
        state = "Посчитано"
    elif old is None:
        state = "Нет итога" if not key(last[j]) else "Итог не число"
    elif delta:
        state = "Расхождение"
    else:
        state = "Совпало"
    record = {
        "index": j,
        "name": name,
        "present": have,
        "amount_unit": safe_unit(name, (row[j] for row in body), vals),
        "bad": len(errors),
        "examples": errors[:5],
        "total": money(checked),
        "before": money(old),
        "delta": money(delta),
        "state": state,
    }
    report = [
        name,
        state,
        numeric(old),
        numeric(checked),
        numeric(delta),
        have,
        len(errors),
        ", ".join(map(str, errors[:5])) or None,
    ]
    return record, report, vals


def build(headers, body, last, chosen, results):
    audit = [
        [
            "Столбец",
            "Проверка",
            "Было",
            "По строкам",
            "Разница",
            "Чисел",
            "Пропуски и ошибки",
            "Первые строки с ошибкой",
        ]
    ]
    rows = [headers.copy()] + [[v for v in row] for row in body]
    footer = [None] * len(headers)
    for j in chosen:
        record, report, values = results[j]
        if record["bad"]:
            raise Invalid(
                "Есть пропуски или ошибки в выбранных столбцах. Сними отметку или исправь исходные данные."
            )
        audit.append(report)
        for row, val in zip(rows[1:], values, strict=True):
            row[j] = numeric(val)
        footer[j] = report[3]
    if last is not None:
        for j, v in enumerate(last):
            if j not in chosen:
                footer[j] = v.value if isinstance(v, Formula) else v
    else:
        free = next((j for j in range(len(headers)) if j not in results), None)
        if free is not None:
            footer[free] = "Итого"
    if not any(key(v) in LABELS for v in footer):
        # Все столбцы числовые, нет места для метки. Не дописываем
        # неотличимую от исходных данных строку итогов.
        if last is not None:
            raise Invalid("Для подписи итога нужен отдельный столбец.")
    else:
        rows.append(footer)
    sheets = {"Данные": rows, "Сверка": audit}
    raw = workbook(sheets)
    if len(raw) > MAX_OUT or read_book(raw) != sheets:
        raise Invalid("Не удалось подтвердить созданную книгу.")
    return raw, audit


def inspect(request, alternatives=None):
    if not isinstance(request, dict) or set(request) - {
        "separator",
        "audit",
        "differences",
        "training_document",
    } != {
        "kind",
        "sheet",
        "encoding",
        "selected",
        "data",
    }:
        raise Invalid("Неверный запрос.")
    kind, sheet, encoding, chosen, content = (
        request[k] for k in ("kind", "sheet", "encoding", "selected", "data")
    )
    separator = request.get("separator", "auto")
    add_audit = request.get("audit", False)
    differences = request.get("differences", False)
    guided = request.get("training_document", False)
    if (
        kind not in ("csv", "xlsx", "eml")
        or encoding not in ("auto", "cp1251")
        or separator not in ("auto", ",", ";", "\t")
        or type(add_audit) is not bool
        or type(differences) is not bool
        or type(guided) is not bool
        or guided
        and (kind != "eml" or sheet != 0 or encoding != "auto" or separator != "auto")
        or (differences and (not add_audit or not chosen))
        or type(sheet) is not int
        or not isinstance(chosen, list)
        or any(type(j) is not int for j in chosen)
        or len(set(chosen)) != len(chosen)
        or not isinstance(content, str)
    ):
        raise Invalid("Неизвестный формат запроса.")
    raw = base64.b64decode(content, validate=True)
    if not 0 < len(raw) <= LIMIT:
        raise Invalid("Выбери файл размером до 1 МиБ.")
    actual, payload = kind, raw
    if kind == "eml":
        from integrations.office.envelope import Unsupported, attachment

        try:
            reports = [] if guided else None
            pictures = None if guided else []
            actual, payload = attachment(raw, reports=reports, pictures=pictures)
        except Unsupported as e:
            raise Invalid(str(e)) from None
    try:
        names, codec, headers, body, last = table(
            payload,
            actual,
            sheet,
            encoding,
            separator,
            None if chosen else alternatives,
        )
    except Invalid as e:
        if kind == "eml" and actual == "csv" and not chosen:
            raise CsvRetry(str(e)) from None
        raise
    if kind == "eml":
        codec = "EML · " + codec
    results = {}
    for j, name in enumerate(headers):
        item = check_column(body, last, j, name)
        if item is not None:
            results[j] = item
    if not results:
        error = "Не найдены числовые столбцы. Проверь разделитель и формат чисел."
        if kind == "eml" and actual == "csv" and not chosen:
            raise CsvRetry(error)
        raise Invalid(error)
    if any(j not in results for j in chosen):
        raise Invalid("Повторно выбери числовые столбцы.")
    answer = {
        "ok": True,
        "sha256": hashlib.sha256(raw).hexdigest(),
        "sheets": names,
        "sheet": sheet,
        "codec": codec,
        "row_count": len(body),
        "has_total": last is not None,
        "headers": headers,
        "sample": [[text(v)[:75] for v in row] for row in body[:4]],
        "columns": [item[0] for item in results.values()],
    }
    if kind == "eml" and pictures:
        answer["png_attachment"] = True
    if guided:
        from integrations.office.envelope import training_report

        try:
            if actual != "xlsx" or names != ["Сводка"]:
                raise Unsupported()
            answer["document"] = training_report(reports[0], headers, body, last)
        except Unsupported:
            raise Invalid(
                "Документ учебной смены не совпал с книгой. Новая сверка не начата."
            ) from None
    if chosen:
        out, audit = build(headers, body, last, chosen, results)
        answer.update(
            output=base64.b64encode(out).decode("ascii"),
            output_sha256=hashlib.sha256(out).hexdigest(),
        )
        if add_audit:
            # Пересобираем только явные агрегаты. В отдельной книге отсутствуют
            # лишние строки, исходные свойства документа и имена листов.
            columns = [
                j
                for j in chosen
                if not differences or results[j][0]["state"] == "Расхождение"
            ]
            # При нуле различий остаётся одна строка заголовков. Не подменяем
            # пустой список всеми проверенными столбцами или исходными строками.
            summary = {"Сверка": [audit[0][:6], *(results[j][1][:6] for j in columns)]}
            aggregate = workbook(summary)
            if len(aggregate) > MAX_AUDIT or read_book(aggregate) != summary:
                raise Invalid("Не удалось подтвердить сводку.")
            answer.update(
                audit_columns=columns,
                audit=base64.b64encode(aggregate).decode("ascii"),
                audit_sha256=hashlib.sha256(aggregate).hexdigest(),
            )
    return answer


def process(line):
    alternatives = []
    try:
        if len(line) > 1_500_000:
            raise Invalid("Слишком большой файл.")
        return inspect(json.loads(line), alternatives)
    except Invalid as e:
        reply = {"ok": False, "error": str(e)}
        if isinstance(e, CsvRetry):
            reply["retry_csv"] = True
        if alternatives:
            reply["sheets"] = alternatives
        return reply
    except (
        ValueError,
        TypeError,
        KeyError,
        IndexError,
        OverflowError,
        RecursionError,
        UnicodeError,
        csv.Error,
        zipfile.BadZipFile,
        ParseError,
        zlib.error,
        RuntimeError,
        OSError,
        EOFError,
    ):
        return {
            "ok": False,
            "error": "Не удалось прочитать таблицу. Выбери простой CSV или XLSX без макросов и внешних связей.",
        }


if __name__ == "__main__":
    from integrations.office.envelope import local_only

    sys.addaudithook(local_only)
    result = process(sys.stdin.buffer.readline(1_500_001))
    sys.stdout.buffer.write(
        (json.dumps(result, ensure_ascii=False, separators=(",", ":")) + "\n").encode(
            "utf8"
        )
    )
