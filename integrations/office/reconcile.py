"""Сопоставление двух переданных выгрузок по выбранному ключу и показателю.

Байты поступают по каналу. Процесс не принимает имён файлов. Выходная
сводка для черновика не содержит исходных ключей или имён столбцов.
"""

import base64
import csv
import hashlib
import io
import json
import re
import sys
import zipfile
import zlib
from collections import defaultdict
from dataclasses import dataclass
from decimal import Decimal
from xml.etree.ElementTree import ParseError

from shira.deskwork.office import NS, _xml, read_book, workbook

from .totals import (
    LIMIT,
    MAX_AUDIT,
    MAX_CENTS,
    MAX_OUT,
    Invalid,
    cents,
    money,
    numeric,
    table,
    text,
)

IDENTIFIER = re.compile(
    r"(?:^|\b)(?:id|код|ключ|идентификатор|артикул|номер|заказ|сч[её]т|накладная|документ|sku|order)(?:\b|$)|№",
    re.IGNORECASE,
)
MEASURE = re.compile(
    r"сумм|стоимост|выручк|оплат|количеств|остат[ок]|цена|итог|объ[её]м|amount|total|qty|плат[её]ж",
    re.IGNORECASE,
)
UNITS = {
    "₽": r"₽|\b(?:руб|рубл(?:ь|я|ей)|rub|rur)\b",
    "$": r"\$|\b(?:доллар(?:ов|а)?|usd)\b",
    "€": r"€|\b(?:евро|eur)\b",
    "шт": r"\b(?:шт|штук[аи]?|pcs)\b",
    "кг": r"\b(?:кг|kg|килограмм(?:ов|а)?)\b",
    "ч": r"\b(?:ч|час(?:ов|а)?)\b",
    "л": r"\b(?:л|литр(?:а|ов)?)\b",
    "м": r"\b(?:м|метр(?:а|ов|ы)?)\b",
    "см": r"\b(?:см|сантиметр(?:а|ов|ы)?)\b",
    "км": r"\b(?:км|километр(?:а|ов|ы)?)\b",
    "мин": r"\b(?:мин|минут[аы]?)\b",
    "дн": r"\b(?:дн|день|дн[яи]|дней)\b",
}
SUFFIX = re.compile(
    r"(?<![a-zа-яё])(?:₽|\$|€|руб(?:\.|ля|ль|лей)?|rub|rur|доллар(?:ов|а)?|usd|евро|eur|шт\.?|штук[аи]?|pcs|кг|kg|килограмм(?:ов|а)?|ч|час(?:ов|а)?|л|литр(?:а|ов)?"
    r"|[ск]?м|(?:санти|кило)?метр(?:а|ов|ы)?|мин\.?|минут[аы]?|дн\.?|день|дн[яи]|дней)\s*$",
    re.IGNORECASE,
)
UNKNOWN = re.compile(
    r"%|[¥£₸₴₹₿²³]|(?<!\w)(?:тыс|млн|млрд|процент\w*|kzt|cny|gbp|uah|byn|тонн\w*|сек|мм|дм|кв|куб|квадратн\w*|кубическ\w*|[ск]?м\s*\^?[23])(?!\w)|/|(?:^|[ (])г(?:[ )]|$)",
    re.IGNORECASE,
)
STATES = (
    "Совпало",
    "Разные значения",
    "Только в первой",
    "Только во второй",
    "Дубликат",
    "Нет ключа",
    "Нет числа",
)
HEAD = [
    "Ключ",
    "Статус",
    "Строка в первой",
    "Строка во второй",
    "Первая",
    "Вторая",
    "Разница",
]
MAX_WIRE = 2_850_000


def sha(blob):
    return hashlib.sha256(blob).hexdigest()


def key_string(value):
    if value is None:
        return None
    if isinstance(value, Decimal):
        if value != int(value):
            raise Invalid(
                "Дробное число не подходит для ключа. Перенеси коды в текстовый столбец."
            )
        value = int(value)
    label = str(value)
    if not label.strip():
        return None
    if (
        len(label) > 120
        or any(c in label for c in "\r\n\t")
        or label.strip() != label
        or re.search(r"_x[0-9a-f]{4}_", label, re.IGNORECASE)
    ):
        raise Invalid(
            "Для ключей нужны значения до 120 знаков без переносов и пробелов по краям."
        )
    return label


def explicit_unit(label):
    value = label.casefold()
    # «Цена за день, ₽» и «Стоимость на минуту, ₽» указывают период тарифа.
    # Минуты и дни нельзя приравнивать к деньгам.
    value = re.sub(r"\b(?:за|на|в)\s+(?:день|минуту)\b", " ", value)
    detected = {unit for unit, rx in UNITS.items() if re.search(rx, value)}
    if len(detected) > 1 or UNKNOWN.search(value):
        return None
    return next(iter(detected), "")


def quantity(value):
    if isinstance(value, str):
        source = value.strip().replace("−", "-")
        neg = source.startswith("(") and source.endswith(")")
        if neg:
            source = source[1:-1].strip()
        found = SUFFIX.search(source)
        if found:
            word = found[0].casefold()
            unit = next((u for u, r in UNITS.items() if re.search(r, " " + word)), "")
            source = source[: found.start()].strip()
            if not unit or re.search("[A-Za-zА-Яа-яЁё₽$€]", source):
                raise Invalid("В ячейке одновременно указаны разные единицы.")
            value = "(" + source + ")" if neg else source
            return cents(value), unit
        if re.search(r"\d", value) and re.search(r"[A-Za-zА-Яа-яЁё%₽$€¥£₸₴₹]", value):
            raise Invalid(
                "Проверь обозначения единиц и числовой формат выбранных значений."
            )
    return cents(value), ""


@dataclass
class Export:
    sha256: str
    tabs: list
    tab: int
    codec: str
    headers: list
    rows: list
    last: list | None

    def metadata(self):
        candidates = []
        keys = []
        amounts = []
        for i, label in enumerate(self.headers):
            unit = explicit_unit(label)
            if IDENTIFIER.search(label) and not MEASURE.search(label):
                keys.append(i)
            if unit is not None and (MEASURE.search(label) or unit) and i not in keys:
                amounts.append(i)
            candidates.append(unit)
        sample = [
            [re.sub(r"[\r\n\t]", " ", text(v))[:80] for v in row]
            for row in self.rows[:2]
        ]
        return {
            "sha256": self.sha256,
            "tabs": self.tabs,
            "tab": self.tab,
            "codec": self.codec,
            "headers": self.headers,
            "sample": sample,
            "rows": len(self.rows),
            "footer": self.last is not None,
            "units": candidates,
            "suggest_key": keys[0] if len(keys) == 1 else None,
            "suggest_value": amounts[0] if len(amounts) == 1 else None,
        }


def styles(raw):
    """Не переносим число с невидимой валютой, масштабом либо ведущими нулями."""
    # Уже разобрана guarded_book() с лимитами частей, сжатия и размерности.
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        if "xl/styles.xml" not in z.namelist():
            return
        root = _xml(z.read("xl/styles.xml"))
        unsafe = {"5", "6", "7", "8", "42", "44"}
        for row in root.iter(NS + "numFmt"):
            style = row.get("formatCode", "")
            if (
                any(symbol in style for symbol in "₽€$£¥₸₴₹")
                or re.search(r"(?:руб|USD|RUB|EUR|шт|кг|тыс|млн)", style, re.IGNORECASE)
                or any(
                    re.search(pattern, style.casefold()) for pattern in UNITS.values()
                )
                or re.search(r"[0#],+(?=[^0#,]|$)", style)
                or re.search(r"(?<![.,0])0{2,}(?![0.,])", style)
            ):
                unsafe.add(row.get("numFmtId"))
        ids = {
            str(i)
            for i, m in enumerate(root.findall(NS + "cellXfs/" + NS + "xf"))
            if m.get("numFmtId") in unsafe
        }
        if not ids:
            return
        for name in z.namelist():
            if re.fullmatch(r"xl/worksheets/sheet[0-9]+\.xml", name):
                sheet = _xml(z.read(name))
                if any(
                    c.get("s", "0") in ids and c.get("t", "n") == "n"
                    for c in sheet.iter(NS + "c")
                ):
                    raise Invalid(
                        "Числовой формат меняет вид кодов или единиц. Сохрани видимые значения в CSV."
                    )


def load(item, alternatives=None):
    if not isinstance(item, dict) or set(item) != {
        "kind",
        "sheet",
        "encoding",
        "separator",
        "data",
    }:
        raise Invalid("Ожидается одна копия CSV или XLSX.")
    kind, tab, enc, sep, wire = (
        item[name] for name in ("kind", "sheet", "encoding", "separator", "data")
    )
    if (
        kind not in ("csv", "xlsx")
        or type(tab) is not int
        or enc not in ("auto", "cp1251")
        or sep not in ("auto", ";", ",", "\t")
        or not isinstance(wire, str)
        or kind == "xlsx"
        and (enc != "auto" or sep != "auto")
    ):
        raise Invalid("Уточни формат выбранной копии.")
    raw = base64.b64decode(wire, validate=True)
    if not 0 < len(raw) <= LIMIT:
        raise Invalid("Максимальный размер каждой копии — 1 МиБ.")
    names, codec, headers, rows, last = table(raw, kind, tab, enc, sep, alternatives)
    if kind == "xlsx":
        styles(raw)
    return Export(sha(raw), names, tab, codec, headers, rows, last)


def index(export, mapping, units):
    if not (
        isinstance(mapping, list)
        and len(mapping) == 2
        and all(type(n) is int and 0 <= n < len(export.headers) for n in mapping)
        and mapping[0] != mapping[1]
    ):
        raise Invalid("Выбери разные столбцы для ключа и сравниваемого показателя.")
    key, col = mapping
    unit = explicit_unit(export.headers[col])
    if unit is None:
        raise Invalid("Составные и неоднозначные единицы не поддерживаются.")
    if unit:
        units.add(unit)
    joined = defaultdict(list)
    all_values = []
    missing = []
    for number, row in enumerate(export.rows, 2):
        value, local = quantity(row[col])
        if local:
            units.add(local)
        ident = key_string(row[key])
        all_values.append(value)
        if ident is None:
            missing.append((number, value))
        else:
            joined[ident].append((number, value))
    if all(v is None for v in all_values):
        raise Invalid("В выбранном столбце нет чисел. Проверь выбор показателя.")
    total = None if None in all_values else sum(all_values)
    previous = None
    if export.last is not None:
        previous, local = quantity(export.last[col])
        if local:
            units.add(local)
    if "шт" in units and any(
        v is not None and v % 100 for v in [*all_values, previous]
    ):
        raise Invalid("Штуки сравниваются только целыми числами.")
    return joined, missing, total, previous


def money_cell(value):
    if value is not None and abs(value) > MAX_CENTS:
        raise Invalid("Сумма или разность выходит за пределы точности таблицы.")
    return numeric(value)


def make(sheets, limit):
    raw = workbook(sheets)
    if len(raw) > limit or read_book(raw) != sheets:
        raise Invalid("Не удалось заново проверить выгрузку. Раздели данные на части.")
    return {"sha256": sha(raw), "data": base64.b64encode(raw).decode("ascii")}


def join(left, right, mapping, confirm_unit, *, condition=None):
    if (
        not isinstance(mapping, list)
        or len(mapping) != 2
        or type(confirm_unit) is not bool
    ):
        raise Invalid("Укажи ключ и показатель в каждой выгрузке.")
    a, b = set(), set()
    first, empty1, sum1, old1 = index(left, mapping[0], a)
    second, empty2, sum2, old2 = index(right, mapping[1], b)
    if len(a | b) > 1:
        raise Invalid(
            "Единицы измерения различаются. Приведи значения к одной единице до сопоставления."
        )
    known = all(
        explicit_unit(export.headers[pair[1]])
        for export, pair in zip([left, right], mapping, strict=True)
    )
    if not known and not confirm_unit:
        raise Invalid("Подтверди, что оба показателя измерены в одинаковых единицах.")
    unit = next(iter(a | b), "")
    if condition is not None:
        from .subset import Query

        query = Query.parse(condition, unit, known)
    if unit == "шт" and any(v is not None and v % 100 for v in [old1, old2]):
        raise Invalid("Штуки сравниваются только целыми числами.")
    counts = [0] * len(STATES)
    rows = []

    def record(name, category, x, y):
        i, v = x or (None, None)
        j, w = y or (None, None)
        gap = None if category > 1 else w - v
        if unit == "шт" and any(s is not None and s % 100 for s in [v, w]):
            raise Invalid("Штуки сравниваются только целыми числами.")
        counts[category] += 1
        rows.append(
            [
                name,
                STATES[category],
                i,
                j,
                money_cell(v),
                money_cell(w),
                money_cell(gap),
            ]
        )

    for key in dict.fromkeys([*first, *second]):
        lrows = first.get(key, [])
        rrows = second.get(key, [])
        if len(lrows) > 1 or len(rrows) > 1:
            # Не приклеиваем дубли к произвольной строке из другого файла.
            for row in lrows:
                record(key, 4, row, None)
            for row in rrows:
                record(key, 4, None, row)
        elif not lrows:
            record(key, 3, None, rrows[0])
        elif not rrows:
            record(key, 2, lrows[0], None)
        elif lrows[0][1] is None or rrows[0][1] is None:
            record(key, 6, lrows[0], rrows[0])
        elif lrows[0][1] == rrows[0][1]:
            record(key, 0, lrows[0], rrows[0])
        else:
            record(key, 1, lrows[0], rrows[0])
    for row in empty1:
        record(None, 5, row, None)
    for row in empty2:
        record(None, 5, None, row)
    rows.sort(key=lambda row: row[1] == STATES[0])
    delta = None if sum1 is None or sum2 is None else sum2 - sum1
    previous = [
        None if value is None or prior is None else value - prior
        for value, prior in [(sum1, old1), (sum2, old2)]
    ]
    # Сверяем, что каждая исходная строка участвует ровно один раз.
    for offset, export, total in [(2, left, sum1), (3, right, sum2)]:
        source = {r[offset]: r[offset + 2] for r in rows if r[offset] is not None}
        if (
            len(source) != len(export.rows)
            or set(source) != set(range(2, len(export.rows) + 2))
            or total is not None
            and sum(source.values()) != numeric(total)
        ):
            raise Invalid("Не сошёлся контроль числа строк и итогов.")
    summary = [
        ["Проверка", "Значение"],
        ["Единица", unit or "Задана пользователем"],
        ["Строк в первой", len(left.rows)],
        ["Строк во второй", len(right.rows)],
        *[[state, n] for state, n in zip(STATES, counts, strict=True)],
        ["Первая по строкам", money_cell(sum1)],
        ["Вторая по строкам", money_cell(sum2)],
        ["Вторая минус первая", money_cell(delta)],
        ["Первая по прежнему итогу", money_cell(old1)],
        ["Вторая по прежнему итогу", money_cell(old2)],
        ["Отклонение первой", money_cell(previous[0])],
        ["Отклонение второй", money_cell(previous[1])],
    ]
    selection = rows
    subset = None
    if condition is not None:
        selection, description, subset, short = query.select(rows, STATES)
        summary.extend([["Отбор", description], ["Подходит строк", len(selection)]])
    pages = {"Итоги": summary}
    if condition is not None:
        for i in range(0, len(selection), 4095):
            name = "Отбор" if i == 0 else "Отбор 2"
            pages[name] = [HEAD, *selection[i : i + 4095]]
    for i in range(0, len(rows), 4095):
        name = "Сверка" if i == 0 else "Сверка 2"
        pages[name] = [HEAD, *rows[i : i + 4095]]
    output = make(pages, MAX_OUT)
    review = sum(counts[1:]) + sum(
        1
        for delta, src in zip(previous, [left, right], strict=True)
        if src.last is not None and delta != 0
    )
    audit = None
    if condition is not None:
        if short:
            audit = make({"Сверка": short}, MAX_AUDIT)
    elif review:
        aggregates = [["Что проверить", "Число записей"]]
        aggregates.extend(
            [label, count]
            for label, count in zip(STATES[1:], counts[1:], strict=True)
            if count
        )
        for i, (deviation, src) in enumerate(zip(previous, [left, right], strict=True)):
            if src.last is not None and deviation != 0:
                aggregates.append(["Итог первой" if not i else "Итог второй", 1])
        audit = make({"Сверка": aggregates}, MAX_AUDIT)
    sample = [
        [text(v) if n < 4 else money(cents(v)) for n, v in enumerate(r)]
        for r in selection[:10]
    ]
    return {
        "counts": counts,
        "unit": unit,
        "unit_confirmed": not known,
        "totals": [sum1, sum2, delta],
        "prior": [old1, old2],
        "sample": sample,
        "review": review,
        "output": output,
        "audit": audit,
        **({"subset": subset} if subset else {}),
    }


def inspect(req):
    if (
        not isinstance(req, dict)
        or set(req) - {"condition"} != {"files", "mapping", "confirm_unit"}
        or "condition" in req
        and (
            not isinstance(req["condition"], dict)
            or not isinstance(req["mapping"], list)
        )
        or not isinstance(req["files"], list)
        or type(req["confirm_unit"]) is not bool
        or len(req["files"]) != (1 if req["mapping"] is None else 2)
    ):
        raise Invalid("Не удалось подтвердить состав запроса.")
    alternatives = [] if req["mapping"] is None else None
    try:
        files = [load(f, alternatives) for f in req["files"]]
    except Invalid as exc:
        if alternatives:
            return {"ok": False, "error": str(exc), "sheets": alternatives}
        raise
    result = {
        "ok": True,
        "files": [item.metadata() for item in files],
        "comparison": None,
    }
    if len(files) == 2 and req["mapping"] == "suggest":
        if req["confirm_unit"]:
            raise Invalid(
                "Сначала подбери поля, затем отдельно проверь единицы измерения."
            )
        from .matching import MISSING, suggest

        suggestion = suggest(*files)
        if suggestion is None:
            raise Invalid(MISSING)
        result["suggestion"] = suggestion
    elif len(files) == 2:
        result["comparison"] = join(
            files[0],
            files[1],
            req["mapping"],
            req["confirm_unit"],
            condition=req.get("condition"),
        )
    return result


def process(line):
    try:
        if len(line) > MAX_WIRE:
            raise Invalid("Выбери две выгрузки до 1 МиБ каждая.")
        return inspect(json.loads(line))
    except Invalid as exc:
        return {"ok": False, "error": str(exc)}
    except (
        ValueError,
        TypeError,
        KeyError,
        IndexError,
        ArithmeticError,
        RecursionError,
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
            "error": "Не удалось прочитать копию. Выбери простой CSV или XLSX без макросов и внешних ссылок.",
        }


if __name__ == "__main__":
    response = process(sys.stdin.buffer.readline(MAX_WIRE + 1))
    sys.stdout.buffer.write(
        (json.dumps(response, ensure_ascii=False, separators=(",", ":")) + "\n").encode(
            "utf8"
        )
    )
