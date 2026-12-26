"""Bounded, non-executing previews. Only verified HTML has a local open path."""

from __future__ import annotations

from .folder import digest
from .formats import csv_rows, read_mail, read_page, text_cell
from .office import read_book, read_document
from .spec import BRIEF, OUT


def _rows(values):
    return [[text_cell(v)[:180] for v in row[:24]] for row in values[:31]]


def denied():
    return {
        "ok": False,
        "title": "Просмотр недоступен",
        "text": "Проверьте, что выбран неизменённый файл из списка.",
        "rows": [],
        "links": [],
        "open_path": None,
        "sha256": None,
    }


def preview(name, payload, read, folder):
    kind = name.rsplit(".", 1)[-1]
    title = name.split("/")[-1]
    rows = []
    links = []
    absolute = None
    checksum = None
    if kind == "html":
        html = read_page(payload)
        text = html.description
        rows = (
            _rows([html.columns] + [r[1] for r in html.records]) if html.columns else []
        )
        title = html.title
        verified = set()
        for label, url in html.links:
            item = url.split("#", 1)[0]
            if name == OUT["proof"]:
                if not item.startswith("../Сайт/"):
                    return denied()
                target = item[3:]
            else:
                if "/" in item:
                    return denied()
                target = "Сайт/" + item
            if not target.endswith(".html"):
                return denied()
            if target not in verified:
                read(target)
                verified.add(target)
            if len(links) < 60:
                links.append({"title": label, "path": target})
        checksum = digest(payload)
        absolute = str(folder.location(name))
    elif kind == "eml":
        mail = read_mail(payload)
        title = mail.subject
        text = "\n".join(
            [
                f"Отправитель — {mail.sender}",
                f"Получатель — {mail.recipient}",
                "",
                mail.text,
            ]
        )
        if mail.draft:
            text = "Локальный черновик без отправки.\n" + text
        if mail.attachments:
            rows = [
                ["Вложение", "Размер, байт"],
                *[[n, str(len(v))] for n, v in mail.attachments.items()],
            ]
    elif kind == "docx":
        paragraphs, tables = read_document(payload)
        title = paragraphs[0]
        text = "\n".join(paragraphs[1 : -len(tables)] if tables else paragraphs[1:])
        if tables:
            rows = _rows(tables[0])
            for label, table in zip(paragraphs[-len(tables) :], tables, strict=True):
                text += (
                    "\n\n"
                    + label
                    + "\n"
                    + "\n".join(" · ".join(row) for row in table[:25])
                )
    elif kind == "xlsx":
        sheets = read_book(payload)
        text = "\n".join(
            f"{n} · строк после заголовка {len(v) - 1}" for n, v in sheets.items()
        )
        rows = _rows(next(iter(sheets.values())))
        if "Сводка" in sheets:
            text += "\n\n" + "\n".join(
                " · ".join(row) for row in _rows(sheets["Сводка"])
            )
    elif kind == "csv":
        cells = csv_rows(payload)
        text = f"Строк данных {len(cells) - 1}."
        rows = _rows(cells)
    elif name == BRIEF:
        text = payload.decode("utf-8-sig")
    else:
        return denied()
    return {
        "ok": True,
        "title": title,
        "text": text[:5000],
        "rows": rows,
        "links": links,
        "open_path": absolute,
        "sha256": checksum,
    }
