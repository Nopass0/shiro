"""Повторная проверка сохранённой книги и обезличенная сводка для Word.

Нет имён файлов и доступа к диску источника. Из исходной таблицы в DOCX
могут перейти только подтверждённые названия столбцов и их агрегаты.
"""

from __future__ import annotations

import base64
import hashlib
import json
import sys
import unicodedata
import zlib
from decimal import Decimal
from xml.etree.ElementTree import ParseError

from shira.deskwork.office import document, read_book, read_document, workbook

from .totals import (
    LABELS,
    MAX_AUDIT,
    MAX_CENTS,
    MAX_COLS,
    MAX_OUT,
    MAX_ROWS,
    cents,
    key,
    money,
)

MAX_DOC = 64 << 10
MAX_COMMAND = 3_000_000
HEAD = ["Столбец", "Проверка", "Было", "По строкам", "Разница", "Чисел"]
FIELDS = ["Показатель", "Было", "По строкам", "Разница"]
TITLE = "Сверка итогов таблицы"
CAPTIONS = ("Все выбранные показатели", "Только расхождения")


def require(ok):
    if not ok:
        raise ValueError("Не удалось повторно подтвердить сводку.")


def decoded(value, limit):
    require(type(value) is str and 0 < len(value) <= ((limit + 2) // 3) * 4)
    raw = base64.b64decode(value, validate=True)
    require(raw.startswith(b"PK\x03\x04") and len(raw) <= limit)
    return raw


def integer(value):
    require(type(value) in (int, Decimal))
    n = cents(value)
    require(n is not None)
    return n


def valid_name(value):
    return (
        type(value) is str
        and 0 < len(value) <= 80
        and key(value)
        and not any(
            unicodedata.category(ch) in {"Cc", "Cf", "Cs", "Zl", "Zp"} for ch in value
        )
    )


def checked(book, audit, n, different):
    """Пересчёт в сотых по «Данным», сверка с двумя независимыми копиями итогов."""
    require(type(n) is int and 1 <= n <= MAX_ROWS and type(different) is bool)
    saved, short = read_book(book), read_book(audit)
    require(list(saved) == ["Данные", "Сверка"] and list(short) == ["Сверка"])
    rows, sums = saved.values()
    header = rows[0]
    require(
        2 <= len(header) <= MAX_COLS
        and all(valid_name(name) for name in header)
        and len(set(map(key, header))) == len(header)
        and n + 1 <= len(rows) <= n + 2
        and 2 <= len(sums) <= 1 + len(header)
        and sums[0] == [*HEAD, "Пропуски и ошибки", "Первые строки с ошибкой"]
    )
    footer = rows[-1] if len(rows) == n + 2 else None
    if footer:
        require(sum(key(v) in LABELS for v in footer) == 1)
    projected = [HEAD]
    seen = set()
    printable = []
    for row in sums[1:]:
        name, state, before, total, gap, count, errors, lines = row
        require(
            name in header
            and name not in seen
            and type(count) is int
            and count == n
            and type(errors) is int
            and errors == 0
            and lines is None
        )
        seen.add(name)
        j = header.index(name)
        actual = sum(integer(data[j]) for data in rows[1 : n + 1])
        require(integer(total) == actual)
        if footer:
            require(integer(footer[j]) == actual)
        else:
            require(state == "Посчитано")
        if before is None:
            require(
                gap is None and state in ("Посчитано", "Нет итога", "Итог не число")
            )
            prior, delta = None, None
        else:
            prior = integer(before)
            delta = actual - prior
            require(
                abs(delta) <= MAX_CENTS
                and integer(gap) == delta
                and state == ("Расхождение" if delta else "Совпало")
            )
        if different and not delta:
            continue
        projected.append(row[:6])
        printable.append(
            [name, money(prior) or "—", money(actual), money(delta) or "—"]
        )
    # Даже при пустом фильтре не выдаём другие столбцы или весь отчёт.
    require(printable and short["Сверка"] == projected)
    return printable


def sentences(rows, count):
    gaps = sum(row[-1] not in ("0,00", "—") for row in rows)
    unknown = sum(row[-1] == "—" for row in rows)
    same = len(rows) - gaps - unknown
    summary = (
        f"Расхождений в отчёте — {gaps}. "
        f"Совпадений — {same}. "
        f"Строк данных в расчёте — {count}."
    )
    note = []
    if gaps:
        note.append("Проверьте прежние итоги в строках с ненулевой разницей.")
    if gaps + same:
        note.append("Разница равна сумме по строкам за вычетом прежнего итога.")
    if unknown:
        note.append(
            f"Без числового итога для сравнения — {unknown}. Прочерк означает, "
            "что прежнего итога нет или его нельзя прочитать как число."
        )
    return [summary, " ".join(note)]


def compose(packet):
    require(
        type(packet) is dict and set(packet) == {"book", "audit", "count", "different"}
    )
    book = decoded(packet["book"], MAX_OUT)
    audit = decoded(packet["audit"], MAX_AUDIT)
    count, different = packet["count"], packet["different"]
    rows = checked(book, audit, count, different)
    caption = CAPTIONS[different]
    lines = sentences(rows, count)
    grid = [FIELDS, *rows]
    data = document(TITLE, lines, [(caption, grid)], ledger=True)
    require(
        len(data) <= MAX_DOC
        and read_document(data) == ([TITLE, *lines, caption], [grid])
    )
    return {
        "body": base64.b64encode(data).decode("ascii"),
        "sha256": hashlib.sha256(data).hexdigest(),
        "source": hashlib.sha256(book).hexdigest(),
        "audit": hashlib.sha256(audit).hexdigest(),
        "rows": rows,
        "lines": lines,
    }


def reopen(packet):
    """Сверка двух вложений клиента без доступа к исходным строкам.

    Здесь можно проверить совпадение сводок и арифметику разницы.
    Для пересчёта итогов требуется отдельное открытие исходной таблицы.
    """
    require(set(packet) == {"summary", "report"})
    data = decoded(packet["summary"], MAX_AUDIT)
    note = decoded(packet["report"], MAX_DOC)
    book = read_book(data)
    require(list(book) == ["Сверка"])
    tab = book["Сверка"]
    require(2 <= len(tab) <= MAX_COLS + 1 and tab[0] == HEAD)
    header, tables = read_document(note)
    require(
        len(header) == 4
        and header[0] == TITLE
        and header[3] in CAPTIONS
        and len(tables) == 1
    )
    changed = CAPTIONS.index(header[3]) == 1
    rows = []
    names = set()
    count = tab[1][-1]
    require(type(count) is int and 1 <= count <= MAX_ROWS)
    for row in tab[1:]:
        name, state, before, total, gap, n = row
        require(
            valid_name(name)
            and key(name) not in names
            and type(n) is int
            and n == count
            and type(total) is Decimal
        )
        names.add(key(name))
        current = integer(total)
        if before is None:
            require(
                gap is None and state in ("Посчитано", "Нет итога", "Итог не число")
            )
            old, delta = None, None
        else:
            require(type(before) is Decimal and type(gap) is Decimal)
            old = integer(before)
            delta = current - old
            require(
                integer(gap) == delta
                and state == ("Расхождение" if delta else "Совпало")
            )
        require(not changed or delta not in (None, 0))
        rows.append([name, money(old) or "—", money(current), money(delta) or "—"])
    lines = sentences(rows, count)
    grid = [FIELDS, *rows]
    # Побайтовая пересборка исключает лишние записи ZIP, скрытые строки и
    # метаданные. После смены формата старый файл потребует ручной сверки.
    require(
        header[1:3] == lines
        and tables == [grid]
        and workbook(book) == data
        and document(TITLE, lines, [(header[3], grid)], ledger=True) == note
    )
    return {
        "summary": hashlib.sha256(data).hexdigest(),
        "report": hashlib.sha256(note).hexdigest(),
        "different": changed,
        "count": count,
        "rows": rows,
    }


def process(raw):
    try:
        require(0 < len(raw) <= MAX_COMMAND)
        packet = json.loads(raw)
        if type(packet) is dict and "summary" in packet:
            return reopen(packet)
        return compose(packet)
    except (
        TypeError,
        ValueError,
        RuntimeError,
        LookupError,
        OSError,
        ParseError,
        EOFError,
        OverflowError,
        RecursionError,
        zlib.error,
    ):
        # Текст исключения может содержать название столбца из пользовательской книги.
        return {"ok": False}


if __name__ == "__main__":
    from .envelope import local_only

    sys.addaudithook(local_only)
    reply = process(sys.stdin.buffer.readline(MAX_COMMAND + 1))
    sys.stdout.buffer.write(json.dumps(reply, ensure_ascii=False).encode("utf8"))
