"""Выделить одну таблицу из ограниченного набора локальных писем MIME.

Нет конвертации HTML, обхода ссылок, запуска обработчиков и временных файлов.
Заголовки, имя и тело письма в результат не возвращаются.
"""

import base64
import re
from urllib.parse import unquote_to_bytes

XLSX = b"application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
BINARY = b"application/octet-stream"
MEDIA = {"csv": (b"text/csv", BINARY), "xlsx": (XLSX, BINARY)}
BODY = (b"text/plain", b"text/html")
HEADER = re.compile(rb"([a-zA-Z0-9_-]{1,80}):([^\x00-\x08\x0b-\x1f\x7f]*)")
BOUNDARY = re.compile(rb"[a-zA-Z0-9'()+_,./:=?-]{1,70}")
TOKEN = re.compile(rb"[a-zA-Z0-9!#$%&'*+.^_~-]+")
CRITICAL = {
    b"content-type",
    b"content-transfer-encoding",
    b"content-disposition",
    b"mime-version",
}
UNSUPPORTED = (
    "Нужно письмо EML с одной таблицей CSV или XLSX в Base64. "
    "Можно сохранить вложение вручную и открыть его отдельно."
)


class Unsupported(ValueError):
    def __init__(self):
        super().__init__(UNSUPPORTED)


def require(ok):
    if not ok:
        raise Unsupported()


def split_headers(block):
    """Читаем только четыре коротких поля. Включая переносы, до 64 КиБ."""
    head, blank, body = block.partition(b"\n\n")
    require(blank and 0 < len(head) <= 65536)
    fields = {}
    name = None
    lines = head.split(b"\n")
    require(len(lines) <= 512)
    for line in lines:
        require(len(line) <= 998)
        if line.startswith((b" ", b"\t")):
            require(name is not None and HEADER.fullmatch(b"x:" + line))
            if name in fields:
                fields[name] += b" " + line.strip()
                require(len(fields[name]) <= 4096)
            continue
        match = HEADER.fullmatch(line)
        require(match)
        name = match[1].lower()
        if name in CRITICAL:
            require(name not in fields)
            fields[name] = match[2].strip()
    require(fields.get(b"mime-version", b"1.0") == b"1.0")
    return fields, body


def params(value):
    """Малое подмножество MIME. Запрещены повторы и неоднозначные параметры."""
    media, *items = value.split(b";")
    require(len(items) <= 4)
    result = {}
    for attr in items:
        key, eq, val = attr.strip().partition(b"=")
        key = key.strip().lower()
        val = val.strip()
        require(eq and TOKEN.fullmatch(key) and key not in result)
        if val.startswith(b'"'):
            require(len(val) > 2 and val.endswith(b'"'))
            val = val[1:-1]
            require(b'"' not in val and b"\\" not in val)
        else:
            require(TOKEN.fullmatch(val))
        result[key] = val
    return media.strip().lower(), result


def filename(data, key):
    """Имя нужно лишь для выявления неоднозначности. Оно никогда не путь."""
    ext = key + b"*"
    require((key in data) != (ext in data))
    if ext in data:
        charset, sep, encoded = data[ext].partition(b"''")
        require(sep and charset.lower() == b"utf-8" and encoded.isascii())
        require(not re.search(rb"%(?![0-9a-fA-F]{2})", encoded))
        binary = unquote_to_bytes(encoded)
    else:
        binary = data[key]
    try:
        text = binary.decode("utf-8")
    except UnicodeDecodeError:
        raise Unsupported() from None
    # Одно расширение, нет направляющих символов, путей, ручных кавычек.
    require(re.fullmatch(r"[\w()№ +,-]{1,148}\.[a-zA-Z]{3,4}", text))
    stem = text.split(".")[0]
    require(stem and stem == stem.strip())
    return text


def parts(body, data):
    require(set(data) == {b"boundary"})
    boundary = data[b"boundary"]
    require(BOUNDARY.fullmatch(boundary))
    token = b"--" + boundary
    # Отсекаем на первой лишней части, даже если дальше тысячи разделителей.
    fields = (b"\n" + body).split(b"\n" + token, 9)
    require(3 <= len(fields) <= 8)
    preamble, *items, end = fields
    require(not preamble.strip() and end.rstrip(b" \t\n") == b"--")
    for item in items:
        require(item.startswith(b"\n"))
        yield split_headers(item[1:])


def base64_payload(body):
    require(body and body.count(b"\n") < 20000)
    encoded = body.rstrip(b"\n").split(b"\n")
    require(all(1 <= len(line) <= 998 for line in encoded))
    packed = b"".join(encoded)
    try:
        payload = base64.b64decode(packed, validate=True)
    except ValueError:
        raise Unsupported() from None
    require(payload and base64.b64encode(payload) == packed)
    return payload


def items(body, data, *, alternative=False, reports=None):
    """До шести частей, максимум один уровень текстовых альтернатив."""
    for fields, piece in parts(body, data):
        media, attrs = params(fields.get(b"content-type", b""))
        role, name = params(fields.get(b"content-disposition", b""))
        encoding = fields.get(b"content-transfer-encoding", b"7bit").lower()
        if role in (b"", b"inline"):
            require(not name)
            require(encoding in (b"base64", b"quoted-printable", b"7bit", b"8bit"))
            if media == b"multipart/alternative":
                require(not alternative and encoding in (b"7bit", b"8bit"))
                yield from items(piece, attrs, alternative=True)
            else:
                require(media in BODY and set(attrs) <= {b"charset", b"format"})
            continue
        require(not alternative and role == b"attachment")
        require(set(name) <= {b"filename", b"filename*"})
        label = filename(name, b"filename")
        kind = label.rsplit(".", 1)[1].lower()
        require(set(attrs) <= {b"name", b"name*", b"charset"})
        if b"name" in attrs or b"name*" in attrs:
            require(filename(attrs, b"name") == label)
        require(encoding == b"base64")
        if media == b"text/html" and kind in ("html", "htm"):
            # При обычном открытии EML даже Base64 документа не декодируется.
            if reports is not None:
                require(label == "Сводка.html" and not reports and len(piece) <= 32768)
                reports.append(base64_payload(piece))
            continue
        require(kind in MEDIA and media in MEDIA[kind])
        require(kind == "csv" or b"charset" not in attrs)
        if reports is not None:
            require(label == "Таблица.xlsx")
        yield kind, piece


def attachment(raw, *, reports=None):
    """Вернуть тип и байты только единственного подтверждённого вложения."""
    require(0 < len(raw) <= 1 << 20 and b"\0" not in raw)
    if b"\r" in raw:
        require(raw.count(b"\r\n") == raw.count(b"\n") == raw.count(b"\r"))
        raw = raw.replace(b"\r\n", b"\n")
    headers, body = split_headers(raw)
    require(headers.get(b"mime-version") == b"1.0")
    require(b"content-disposition" not in headers)
    require(
        headers.get(b"content-transfer-encoding", b"7bit").lower() in (b"7bit", b"8bit")
    )
    media, data = params(headers.get(b"content-type", b""))
    require(media == b"multipart/mixed")
    files = list(items(body, data, reports=reports))
    require(len(files) == 1)
    if reports is not None:
        require(len(reports) == 1)
    kind, encoded = files[0]
    payload = base64_payload(encoded)
    require(payload.startswith(b"PK\x03\x04") == (kind == "xlsx"))
    return kind, payload


def training_report(data, headers, body, last):
    """Только локальная учебная смена. HTML никогда не передаётся в UI.

    Собираем ожидаемый документ из значений книги и известных заголовков.
    Любая правка, лишняя разметка, ссылка или иной документ не пройдут
    побайтовое сравнение. Данные из разметки не парсятся и не исполняются.
    """
    from hashlib import sha256

    from bench.office_web.artifacts import document
    from bench.office_web.records import PROJECTS, TEAMS, ZONES

    require(
        headers[0] in ("Бригада", "Район")
        and headers[1:] == ["Заказов", "Объём", "Сумма, ₽"]
    )
    group, labels = ("team", TEAMS) if headers[0] == "Бригада" else ("zone", ZONES)
    require(1 <= len(body) <= len(labels))
    require(
        all(
            len(row) == 4
            and row[0] in labels
            and all(type(v) is int and 0 < v <= 100_000_000 for v in row[1:])
            for row in body
        )
    )
    require(len({row[0] for row in body}) == len(body))
    require(body == sorted(body, key=lambda row: (-row[3], row[0])))
    totals = [sum(row[i] for row in body) for i in range(1, 4)]
    require(last == ["Итого", *totals])
    leader = body[0][0]
    for project in PROJECTS:
        title = f"Сводка по проекту «{project}»"
        if document(group, body, (title, leader, totals[2], True, True)) == data:
            return {
                "title": title,
                "leader": leader,
                "rows": [[str(v) for v in row] for row in body],
                "total": totals[2],
                "sha256": sha256(data).hexdigest(),
            }
    raise Unsupported()
