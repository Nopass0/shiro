"""Publish actual, human-readable artifacts from the current choices."""

from __future__ import annotations

from datetime import timedelta

from .formats import Mail, csv_bytes, decimal, encode_mail, page
from .office import Formula, document, workbook
from .records import GROUP_HEADER, ISSUE_HEADER, PROOF_HEADER, REPORT_HEADER
from .spec import FROM, money


def register(rows):
    result = [REPORT_HEADER]
    for l in rows:
        t = l.trade
        result.append(
            [
                t.number,
                t.start,
                t.client,
                t.branch,
                t.sku,
                t.event,
                l.units,
                l.vendor,
                decimal(l.price),
                t.discount,
                decimal(l.fee) if l.offer else None,
                decimal(l.declared),
                decimal(l.total),
                decimal(l.delta),
                l.url or None,
            ]
        )
    return result


def _sum(col, n, kop):
    return Formula(f"SUM({col}2:{col}{n + 1})", decimal(kop)) if n else decimal(0)


def summary(grouped):
    table = [GROUP_HEADER]
    for key, count, missing, stated, expected, delta in grouped:
        table.append(
            [key, count, missing, decimal(stated), decimal(expected), decimal(delta)]
        )
    n = len(grouped)
    table.append(
        [
            "Итого",
            sum(g[1] for g in grouped),
            sum(g[2] for g in grouped),
            *[
                _sum(col, n, sum(g[ix] for g in grouped))
                for ix, col in enumerate("DEF", 3)
            ],
        ]
    )
    return table


def issues(values, as_text=False):
    text = lambda x: "" if x is None else money(x)
    convert = text if as_text else decimal
    rows = [ISSUE_HEADER]
    for l in values:
        rows.append(
            [
                l.trade.number,
                l.trade.sku,
                l.reason,
                convert(l.declared),
                convert(l.total),
                convert(l.delta),
            ]
        )
    return rows


def spreadsheet(result):
    return workbook(
        {
            "Реестр": register(result.lines),
            "Сводка": summary(result.groups),
            "Расхождения": issues(result.issues),
        }
    )


def separate(lines):
    return csv_bytes(issues(lines, True))


def proof(brief, offers):
    rows = []
    for i, (offer, rate) in enumerate(offers, 1):
        raw = offer.raw + (" " + offer.iso if offer.iso != "—" else "")
        rows.append(
            (
                f"ref-{i}",
                [offer.sku, offer.vendor, raw, money(rate), "Открыть цену"],
                offer.link,
            )
        )
    return page(
        f"Источники · {brief.code}",
        f"{brief.scenario.title}. Период {brief.period}. Каждая ссылка ведёт на использованную строку каталога.",
        columns=PROOF_HEADER,
        records=rows,
    )


def memo(brief, result, agreement, catalog):
    n = len(result.lines)
    x = len(result.issues)
    unknown = result.missing
    entries = [
        ["Операций", "Без цены", "К проверке", "Расчёт, ₽", "Разница, ₽"],
        [
            str(n),
            str(unknown),
            str(x),
            money(result.total),
            money(result.declared - result.total),
        ],
    ]
    groups = [GROUP_HEADER]
    for key, count, missing, stated, calculated, delta in result.groups:
        groups.append(
            [
                key,
                str(count),
                str(missing),
                money(stated),
                money(calculated),
                money(delta),
            ]
        )
    example_rows = [["Номер", "Артикул", "Причина", "Разница, ₽"]]
    for l in result.issues[:5]:
        example_rows.append(
            [
                l.trade.number,
                l.trade.sku,
                l.reason,
                "—" if l.delta is None else money(l.delta),
            ]
        )
    details = [
        f"Период {brief.period}. Номера сверены после объединения двух частей реестра.",
        f"Основание — {agreement}. Каталог — {catalog}.",
        f"Заявлено по оценённым операциям {money(result.declared)} ₽. Суммы возвратов учтены со знаком минус.",
        "Положительная разница означает завышение заявленной суммы. Неоценённые позиции исключены из денежных итогов.",
    ]
    tabs = [("Итоги", entries), ("Разбивка по группам", groups)]
    if x:
        tabs.append(("Первые позиции для проверки", example_rows))
    return document(brief.topic, details, tabs)


def draft(brief, source, address, result):
    text = (
        "Добрый день!\n\n"
        f"Подготовлена сверка по делу {brief.code} за период {brief.period}.\n"
        f"Операций — {len(result.lines)}\n"
        f"Расхождений — {len(result.issues)}\n"
        f"Без цены — {result.missing}\n"
        f"Итого — {money(result.total)} ₽\n\n"
        "Прошу проверить отмеченные позиции. Неоценённые операции в денежный итог не входят.\n\n"
        "Учебная служба сверки"
    )
    mail = Mail(
        FROM,
        address,
        brief.topic,
        f"<draft-{brief.code}@case.example.invalid>",
        source.uid,
        True,
        text,
        {},
    )
    return encode_mail(mail, brief.end + timedelta(days=5))
