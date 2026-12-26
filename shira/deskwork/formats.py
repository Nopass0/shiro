"""Closed, local table, HTML and Internet Message Format codecs."""

from __future__ import annotations

import csv
import io
import re
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal
from email import policy
from email.message import EmailMessage
from email.parser import BytesParser
from html import escape
from html.parser import HTMLParser


def csv_bytes(rows, sep=";", encoding="utf-8-sig"):
    buf = io.StringIO(newline="")
    csv.writer(buf, delimiter=sep, lineterminator="\r\n").writerows(rows)
    return buf.getvalue().encode(encoding)


def csv_rows(data):
    try:
        s = data.decode("utf-8-sig")
    except UnicodeDecodeError:
        s = data.decode("cp1251")
    if not s or "\x00" in s or len(s) > 3_000_000:
        raise ValueError("Пустая или повреждённая таблица.")
    header = s.splitlines()[0]
    sep = max((";", "\t", ","), key=header.count)
    rows = []
    for row in csv.reader(io.StringIO(s, newline=""), delimiter=sep, strict=True):
        if (
            not row
            or len(rows) > 4096
            or len(row) > 40
            or (rows and len(row) != len(rows[0]))
        ):
            raise ValueError("Нарушена структура CSV.")
        rows.append([v.replace("\r\n", "\n") for v in row])
    return rows


def parse_date(value):
    if type(value) is date:
        return value
    if isinstance(value, str):
        if re.fullmatch(r"\d{4}-\d{2}-\d{2}", value):
            return date.fromisoformat(value)
        match = re.fullmatch(r"(\d{1,2})([./])(\d{1,2})\2(\d{4})", value)
        if match:
            return date(int(match[4]), int(match[3]), int(match[1]))
    raise ValueError("Дата должна содержать день, месяц и год.")


def integer(v, lo=0, hi=1000000):
    if type(v) is int:
        n = v
    elif isinstance(v, str) and re.fullmatch(r"\d{1,8}", v.strip()):
        n = int(v)
    else:
        raise ValueError("Не удалось прочитать целое число.")
    if not lo <= n <= hi:
        raise ValueError("Число вне диапазона.")
    return n


def price(value, currency="RUB"):
    """Return a positive or zero amount in minor units and its unambiguous code."""
    code = (currency or "").strip().upper()
    if code == "—":
        code = ""
    if code not in {"", "RUB", "USD", "EUR"}:
        raise ValueError("Неизвестная валюта.")
    if isinstance(value, Decimal) or type(value) is int:
        v = Decimal(value) * 100
        if not code or not v.is_finite() or v != int(v) or not 0 <= v < 10**13:
            raise ValueError("Неоднозначная сумма.")
        return int(v), code
    if not isinstance(value, str):
        raise TypeError("Цена не задана.")
    s = value.strip().replace("\u00a0", " ").replace("\u202f", " ")
    pattern = r"(?:(USD|EUR|RUB|[$€₽]) *)?(\d{1,3}(?: \d{3})+|\d{1,11})(?:[.,](\d{1,2}))?(?: *(USD|EUR|RUB|[$€₽]|РУБ\.?))?"
    m = re.fullmatch(pattern, s.upper())
    if not m or (m[1] and m[4]):
        raise ValueError("Не удалось однозначно прочитать цену.")
    unit = m[1] or m[4]
    symbol = {"₽": "RUB", "РУБ": "RUB", "РУБ.": "RUB", "€": "EUR", "$": "USD"}.get(
        unit, unit
    )
    if (not code and (not symbol or unit == "$")) or (
        code and symbol and code != symbol
    ):
        raise ValueError("Неоднозначная валюта.")
    major = m[2].replace(" ", "")
    if len(major) > 11:
        raise ValueError("Сумма вне диапазона.")
    return 100 * int(major) + int((m[3] or "").ljust(2, "0")), code or symbol


def rubles(v):
    return price(v, "RUB")[0]


def decimal(kop):
    return Decimal(kop).scaleb(-2) if kop is not None else None


def text_cell(v):
    if isinstance(v, date):
        return v.strftime("%d.%m.%Y")
    if isinstance(v, Decimal):
        return str(v).replace(".", ",")
    if hasattr(v, "expression"):
        return str(v.value).replace(".", ",")
    return "" if v is None else str(v)


CSS = """
:root{color-scheme:light;font:16px/1.5 system-ui,Segoe UI,sans-serif;color:#183748;background:#f1f6f6}
body{max-width:1180px;margin:0 auto;padding:32px 5vw 64px}header{padding:26px 32px;background:#143e52;border-radius:18px;color:#fff}
h1{font-size:clamp(22px,3vw,38px);margin:6px 0 4px;line-height:1.24}header b{letter-spacing:.12em;font-size:12px;color:#95e0c3}
p{max-width:82ch}nav{display:flex;flex-wrap:wrap;gap:14px;margin:24px 0}
nav a{padding:12px 20px;background:#fff;border:1px solid #9dc4b9;border-radius:9px;font-weight:600}
a{color:#006251;text-underline-offset:3px}a:hover,a:focus{background:#c4f4dd}
section{overflow:auto;background:white;border-radius:12px;box-shadow:0 2px 10px #152e3e0c}
table{border-collapse:collapse;width:100%;font-size:14px;font-variant-numeric:tabular-nums}
th,td{padding:10px 14px;text-align:left;border-bottom:1px solid #e1eced;white-space:nowrap}
th{background:#d7eae8;color:#113e44}tr:nth-child(even){background:#f7fafa}
tr:target{background:#fff0ac;outline:2px solid #c28518;outline-offset:-2px}
footer{color:#58717e;margin-top:28px;font-size:13px}
"""


def page(title, description, links=(), columns=(), records=()):
    """Rows consist of (stable anchor, cell values, optional URL for the last cell)."""
    nav = "".join(
        f'<a href="{escape(url)}">{escape(label)}</a>' for label, url in links
    )
    table = ""
    if columns:
        head = "".join(f'<th scope="col">{escape(v)}</th>' for v in columns)
        lines = []
        for anchor, cells, target in records:
            if len(cells) != len(columns):
                raise ValueError("Неверное число столбцов HTML.")
            content = [escape(str(v)) for v in cells]
            if target:
                content[-1] = f'<a href="{escape(target)}">{content[-1]}</a>'
            inner = "".join(f"<td>{cell}</td>" for cell in content)
            lines.append(f'<tr id="{escape(anchor)}">{inner}</tr>')
        table = f"<section><table><thead><tr>{head}</tr></thead><tbody>{''.join(lines)}</tbody></table></section>"
    return (
        '<!doctype html><html lang="ru"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">'
        """<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; base-uri 'none'; form-action 'none'">"""
        f"<title>{escape(title)}</title><style>{CSS}</style></head><body><header><b>ШИРО · УЧЕБНЫЙ КАТАЛОГ</b>"
        f"<h1>{escape(title)}</h1><p>{escape(description)}</p></header><nav>{nav}</nav>{table}"
        "<footer>Вымышленные данные. Все страницы находятся в папке задания.</footer></body></html>"
    ).encode()


class _Page(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.title = ""
        self.description = ""
        self.columns = []
        self.links = []
        self.records = []
        self._inside = None
        self._link = None
        self._row = None
        self._header = False

    def handle_starttag(self, tag, attrs):
        if tag not in {
            "html",
            "head",
            "title",
            "meta",
            "style",
            "body",
            "header",
            "b",
            "h1",
            "p",
            "nav",
            "section",
            "table",
            "thead",
            "tbody",
            "tr",
            "th",
            "td",
            "a",
            "footer",
        }:
            raise ValueError("Неожиданный элемент на странице.")
        a = dict(attrs)
        if any(k.startswith("on") or k in ("src", "action", "formaction") for k in a):
            raise ValueError("Динамические страницы не поддерживаются.")
        if tag == "tr":
            self._row = [a.get("id", ""), [], ""]
            self._header = False
        if tag == "a":
            self._link = [a["href"], ""]
            if self._row is not None:
                self._row[2] = self._link[0]
        elif tag in {"h1", "p", "td", "th"}:
            self._inside = tag
            if tag in {"td", "th"}:
                self._header = tag == "th"
                self._row[1].append("")

    def handle_data(self, text):
        if self._link is not None:
            self._link[1] += text
        if self._inside == "h1":
            self.title += text
        elif self._inside == "p":
            self.description += text
        elif self._inside in ("td", "th"):
            self._row[1][-1] += text

    def handle_endtag(self, tag):
        if tag == self._inside:
            self._inside = None
        if tag == "a":
            url, label = self._link
            self.links.append((label.strip(), url))
            self._link = None
        elif tag == "tr":
            if self._header:
                self.columns = self._row[1]
            else:
                if len(self._row[1]) != len(self.columns) or len(self.records) > 4096:
                    raise ValueError("Неоднозначная HTML-таблица.")
                self.records.append(tuple(self._row))
            self._row = None


def read_page(data):
    if len(data) > 2_000_000:
        raise ValueError("Страница слишком большая.")
    p = _Page()
    p.feed(data.decode("utf-8"))
    p.close()
    if not p.title or p._link is not None or p._row is not None:
        raise ValueError("Незавершённая страница.")
    return p


MIME = {
    "csv": "text/csv",
    "xlsx": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    "docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
}


@dataclass(frozen=True)
class Mail:
    sender: str
    recipient: str
    subject: str
    uid: str
    reply: str
    draft: bool
    text: str
    attachments: dict


def encode_mail(mail, day):
    msg = EmailMessage(policy=policy.SMTP)
    msg["From"] = mail.sender
    msg["To"] = mail.recipient
    msg["Subject"] = mail.subject
    msg["Date"] = datetime(
        day.year, day.month, day.day, 10, 30, tzinfo=timezone(timedelta(hours=3))
    )
    msg["Message-ID"] = mail.uid
    if mail.reply:
        msg["In-Reply-To"] = mail.reply
        msg["References"] = mail.reply
    if mail.draft:
        msg["X-Unsent"] = "1"
    msg.set_content(mail.text, charset="utf-8", cte="base64")
    for filename, payload in mail.attachments.items():
        category, sub = MIME[filename.rsplit(".", 1)[-1]].split("/")
        msg.add_attachment(payload, maintype=category, subtype=sub, filename=filename)
    if mail.attachments:
        boundary = re.sub("[^a-zA-Z0-9]", "", mail.uid)
        msg.set_boundary("=_Shiro_" + boundary)
    return msg.as_bytes()


def read_mail(data):
    if len(data) > 8_000_000 or data.count(b"\nContent-Type:") > 12:
        raise ValueError("Слишком большое письмо.")
    msg = BytesParser(policy=policy.default).parsebytes(data)
    for key in ("From", "To", "Subject", "Message-ID", "In-Reply-To", "X-Unsent"):
        if len(msg.get_all(key, [])) > 1:
            raise ValueError("Неоднозначный заголовок письма.")
    if msg.defects or any(
        msg.get(k) is not None
        for k in ("Bcc", "Cc", "Resent-To", "Resent-Cc", "Resent-Bcc")
    ):
        raise ValueError("Недопустимые заголовки письма.")
    if msg.get_content_type() not in ("text/plain", "multipart/mixed"):
        raise ValueError("Неожиданный формат письма.")
    content = list(msg.iter_parts()) if msg.is_multipart() else [msg]
    if (
        not content
        or len(content) > 5
        or content[0].get_content_type() != "text/plain"
        or content[0].is_attachment()
    ):
        raise ValueError("Нет текста письма.")
    text = content[0].get_content().replace("\r\n", "\n").rstrip()
    files = {}
    for part in content[1:]:
        name = part.get_filename() or ""
        if (
            not part.is_attachment()
            or part.is_multipart()
            or not re.fullmatch(r"[\w .-]{1,100}", name)
            or name in files
            or ".." in name
            or part.get_content_type() != MIME.get(name.rsplit(".", 1)[-1])
        ):
            raise ValueError("Неоднозначное вложение.")
        files[name] = part.get_payload(decode=True)
    if any(part.defects for part in content):
        raise ValueError("Повреждена кодировка письма.")
    return Mail(
        str(msg["From"]),
        str(msg["To"]),
        str(msg["Subject"]),
        str(msg["Message-ID"]),
        str(msg.get("In-Reply-To", "")),
        str(msg.get("X-Unsent", "")) == "1",
        text,
        files,
    )
