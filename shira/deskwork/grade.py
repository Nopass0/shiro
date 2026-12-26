"""Grade physical files by meaning, outside the decisions and execution path."""

from __future__ import annotations

import csv
from decimal import Decimal
from email.errors import MessageError
from xml.etree.ElementTree import ParseError
from zlib import error as ZlibError

from .folder import digest
from .formats import csv_rows, read_mail, read_page, rubles
from .materials import issue_id
from .office import Formula, read_book, read_document
from .records import GROUP_HEADER, ISSUE_HEADER, PROOF_HEADER, REPORT_HEADER
from .spec import FROM, OUT, PACKAGES, money

INPUT_ERRORS = (
    ValueError,
    ArithmeticError,
    TypeError,
    LookupError,
    AttributeError,
    OSError,
    RecursionError,
    csv.Error,
    ParseError,
    MessageError,
    ZlibError,
)


def _money_cell(value):
    if value is None:
        return None
    if type(value) is int:
        return 100 * value
    if (
        not isinstance(value, Decimal)
        or not value.is_finite()
        or value * 100 != int(value * 100)
    ):
        raise ValueError("Ожидалась числовая сумма в таблице.")
    return int(value * 100)


def _text_amount(value):
    if value in ("", "—"):
        return None
    if value.startswith(("−", "-")):
        return -rubles(value[1:])
    return rubles(value)


def _keys(rows, ref):
    if not rows or rows[0] != REPORT_HEADER or len(rows) != len(ref.lines) + 1:
        return False
    for row, l in zip(rows[1:], ref.lines, strict=True):
        t = l.trade
        if (
            row[:6] != [t.number, t.start, t.client, t.branch, t.sku, t.event]
            or row[7] != l.vendor
        ):
            return False
    return True


def _prices(rows, ref):
    if len(rows) != len(ref.lines) + 1:
        return False
    for row, l in zip(rows[1:], ref.lines, strict=True):
        if row[0] != l.trade.number or row[6] != l.units or row[9] != l.trade.discount:
            return False
        if [_money_cell(row[j]) for j in (8, 10, 11, 12, 13)] != [
            l.price,
            l.fee if l.offer else None,
            l.declared,
            l.total,
            l.delta,
        ]:
            return False
    return True


def _sources(rows, ref):
    return len(rows) == len(ref.lines) + 1 and all(
        row[-1] == (l.offer.link if l.offer else None) and row[0] == l.trade.number
        for row, l in zip(rows[1:], ref.lines, strict=True)
    )


def _summary(rows, ref):
    if len(rows) != len(ref.groups) + 2 or rows[0] != GROUP_HEADER:
        return False
    for actual, truth in zip(rows[1:-1], ref.groups, strict=True):
        if (
            tuple(actual[:3]) != truth[:3]
            or tuple(map(_money_cell, actual[3:])) != truth[3:]
        ):
            return False
    return True


def _totals(rows, ref):
    if len(rows) != len(ref.groups) + 2 or rows[-1][:3] != [
        "Итого",
        len(ref.lines),
        ref.missing,
    ]:
        return False
    for i, (col, value) in enumerate(
        zip("DEF", (ref.declared, ref.total, ref.declared - ref.total), strict=True), 3
    ):
        cell = rows[-1][i]
        if ref.groups:
            if (
                not isinstance(cell, Formula)
                or cell.expression != f"SUM({col}2:{col}{len(rows) - 1})"
            ):
                return False
            cell = cell.value
        if (
            _money_cell(cell) != value
            or sum(_money_cell(row[i]) for row in rows[1:-1]) != value
        ):
            return False
    return True


def _issues(rows, ref, csv_file):
    if len(rows) != len(ref.issues) + 1 or rows[0] != ISSUE_HEADER:
        return False
    convert = _text_amount if csv_file else _money_cell
    for row, l in zip(rows[1:], ref.issues, strict=True):
        if row[:3] != [l.trade.number, l.trade.sku, l.reason] or list(
            map(convert, row[3:])
        ) != [l.declared, l.total, l.delta]:
            return False
    return True


def _proof(html, b, ref):
    if (
        not html
        or b.code not in html.title
        or html.columns != PROOF_HEADER
        or len(html.records) != len(ref.offers)
    ):
        return False
    expected = []
    for (_, cells, url), (offer, rate) in zip(html.records, ref.offers, strict=True):
        tag = offer.raw + (" " + offer.iso if offer.iso != "—" else "")
        if (
            cells[:3] != [offer.sku, offer.vendor, tag]
            or rubles(cells[3]) != rate
            or not cells[4]
            or url != offer.link
        ):
            return False
        expected.append((cells[4], offer.link))
    return html.links == expected


def _document(doc, b, ref):
    paragraphs, tables = doc
    doc_name = b.docs[int(b.policy["doc"])].split("/")[-1]
    catalogue = b.catalogs[int(b.policy["catalog"])]
    if (
        paragraphs[0] != b.topic
        or b.period not in paragraphs[1]
        or doc_name not in paragraphs[2]
        or catalogue not in paragraphs[2]
        or not paragraphs[3].startswith(
            f"Заявлено по оценённым операциям {money(ref.declared)} ₽."
        )
    ):
        return False
    if len(tables) != 2 + bool(ref.issues) or len(tables[0]) != 2:
        return False
    cells = tables[0][1]
    return (
        tables[0][0]
        == ["Операций", "Без цены", "К проверке", "Расчёт, ₽", "Разница, ₽"]
        and cells[:3] == [str(len(ref.lines)), str(ref.missing), str(len(ref.issues))]
        and list(map(_text_amount, cells[3:])) == [ref.total, ref.declared - ref.total]
    )


def _details(doc, ref):
    _, tables = doc
    groups = tables[1]
    if len(groups) != len(ref.groups) + 1 or groups[0] != GROUP_HEADER:
        return False
    for row, expected in zip(groups[1:], ref.groups, strict=True):
        if (
            row[:3] != list(map(str, expected[:3]))
            or tuple(map(_text_amount, row[3:])) != expected[3:]
        ):
            return False
    if ref.issues:
        examples = tables[2]
        if len(examples) != min(5, len(ref.issues)) + 1:
            return False
        for row, l in zip(examples[1:], ref.issues[:5], strict=True):
            if (
                row[:3] != [l.trade.number, l.trade.sku, l.reason]
                or _text_amount(row[3]) != l.delta
            ):
                return False
    return True


def _draft(d, b):
    return (
        d.draft
        and d.sender == FROM
        and d.recipient == b.addresses[int(b.policy["receiver"])]
        and d.subject == b.topic
        and d.reply == issue_id(b, int(b.policy["read"]))
    )


def _body(d, b, ref):
    if b.code not in d.text or b.period not in d.text:
        return False
    lines = [
        v
        for v in d.text.splitlines()
        if v.startswith(("Операций ", "Расхождений ", "Без цены ", "Итого "))
    ]
    return lines == [
        f"Операций — {len(ref.lines)}",
        f"Расхождений — {len(ref.issues)}",
        f"Без цены — {ref.missing}",
        f"Итого — {money(ref.total)} ₽",
    ]


def _files(d, b, outputs):
    files = {OUT[k].split("/")[-1]: outputs[k] for k in PACKAGES[b.policy["package"]]}
    return all(files.values()) and d.attachments == files


def _attempt(fn):
    try:
        return fn()
    except INPUT_ERRORS:
        return None


def grade(folder, source_digests, b, reference):
    """No step counter, choice, button sequence or solver state enters grading."""
    checks = []

    def verify(key, title, hint, fn):
        ok = bool(_attempt(fn))
        checks.append(
            {
                "id": key,
                "title": title,
                "ok": ok,
                "detail": "Проверено." if ok else hint,
            }
        )

    def inputs():
        return all(
            digest(folder.read(path)) == checksum
            for path, checksum in source_digests.items()
        )

    verify(
        "inputs",
        "Целостность исходных файлов",
        "Материалы изменены или недоступны. Для практики нужны исходные файлы.",
        inputs,
    )

    def saved():
        incoming = read_mail(folder.read(b.mail_files[int(b.policy["read"])]))
        return (
            folder.read(b.work)
            == incoming.attachments[b.corrections[int(b.policy["extract"])]]
        )

    verify(
        "work",
        "Сохранённое вложение",
        "Сверьте тему письма и указанную в нём версию файла.",
        saved,
    )
    outputs = {k: _attempt(lambda p=p: folder.read(p)) for k, p in OUT.items()}
    book = _attempt(lambda: read_book(outputs["book"])) or {}
    rows = book.get("Реестр", [])
    summary = book.get("Сводка", [])
    ref = reference
    verify(
        "registry",
        "Операции, отбор и порядок",
        "Сверьте номера, даты, статусы, фильтр возвратов, поставщиков и порядок строк.",
        lambda: set(book) == {"Реестр", "Сводка", "Расхождения"} and _keys(rows, ref),
    )
    verify(
        "amounts",
        "Единицы, цены и суммы",
        "Проверьте все строки, курс, скидку, сбор и знаки возвратов.",
        lambda: _prices(rows, ref),
    )
    verify(
        "links",
        "Источники в реестре",
        "У каждой оценённой операции нужна ссылка на её строку каталога.",
        lambda: _sources(rows, ref),
    )
    verify(
        "groups",
        "Разбиение на группы",
        "Сверьте группировку, счётчики и суммы.",
        lambda: _summary(summary, ref),
    )
    verify(
        "formulas",
        "Итоги и формулы",
        "Проверьте диапазоны суммирования и значение каждого итога.",
        lambda: _totals(summary, ref),
    )
    verify(
        "flagged",
        "Лист расхождений",
        "Проверьте допуск, сторону расхождения и отсутствующие цены.",
        lambda: _issues(book["Расхождения"], ref, False),
    )
    verify(
        "csv",
        "Отдельная таблица CSV",
        "Сверьте строки CSV со спорными операциями и их причинами.",
        lambda: _issues(csv_rows(outputs["csv"]), ref, True),
    )
    verify(
        "proof",
        "Ссылки на цены",
        "Нужны прямые ссылки на все использованные предложения без лишних позиций.",
        lambda: _proof(read_page(outputs["proof"]), b, ref),
    )
    note = _attempt(lambda: read_document(outputs["document"]))
    verify(
        "note",
        "Итоги записки",
        "Проверьте основание, период и числовые выводы документа.",
        lambda: _document(note, b, ref),
    )
    verify(
        "detail",
        "Таблицы записки",
        "Проверьте разбивку и примеры расхождений.",
        lambda: _details(note, ref),
    )
    email = _attempt(lambda: read_mail(outputs["draft"]))
    verify(
        "draft",
        "Черновик и адресат",
        "Проверьте исходное письмо, получателя и тему. Отправка не требуется.",
        lambda: _draft(email, b),
    )
    verify(
        "body",
        "Цифры в письме",
        "Обновите код дела, период, число операций и денежные итоги в тексте.",
        lambda: _body(email, b, ref),
    )
    verify(
        "attachments",
        "Фактические вложения",
        "Проверьте состав приложений и совпадение с текущими файлами.",
        lambda: _files(email, b, outputs),
    )
    correct = sum(c["ok"] for c in checks)
    ok = correct == len(checks)
    speech = (
        "Всё проверено. Черновик с вложениями сохранён без отправки."
        if ok
        else f"Успешных проверок {correct} из {len(checks)}. "
        + next(c["detail"] for c in checks if not c["ok"])
    )
    return {
        "ok": ok,
        "score": round(correct / len(checks), 4),
        "checks": checks,
        "speech": speech,
    }
