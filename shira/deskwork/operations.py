"""Office actions. Inputs are decoded files and explicit choices, never a target plan."""

from __future__ import annotations

from dataclasses import dataclass, replace
from decimal import ROUND_HALF_UP, Decimal

from .formats import integer, parse_date, price, rubles
from .records import (
    CHANGE_FIELDS,
    CHANGE_HEADER,
    CLOSED,
    FINAL,
    OFFER_HEADER,
    PENDING,
    RETURN,
    SALE,
    SIGNED,
    TRADE_HEADER,
    VOID,
    Change,
    Line,
    Offer,
    Trade,
)


@dataclass(frozen=True)
class Terms:
    text: str
    rates: dict
    start: object
    end: object
    block: int
    tolerance: int


def contract(paragraphs, tables):
    rates, settings = tables
    base = dict(settings[1:])
    return Terms(
        "\n".join(paragraphs[1:-2]),
        {
            "contract": {row[0]: rubles(row[1]) for row in rates[1:]},
            "billing": {row[0]: rubles(row[2]) for row in rates[1:]},
        },
        parse_date(base["Начало"]),
        parse_date(base["Конец"]),
        integer(base["Единиц в блоке"], 1, 100),
        rubles(base["Допуск, ₽"]),
    )


def ledger(data):
    if not data or data[0] != TRADE_HEADER:
        raise ValueError("Неверный заголовок реестра.")
    out = []
    for row in data[1:]:
        (
            number,
            v,
            start,
            end,
            name,
            branch,
            sku,
            q,
            balance,
            discount,
            event,
            status,
            amount,
            note,
        ) = row
        if status not in {PENDING, CLOSED, VOID} or event not in {RETURN, SALE}:
            raise ValueError("Неизвестный статус операции.")
        t = Trade(
            number,
            integer(v, 1),
            parse_date(start),
            parse_date(end),
            name,
            branch,
            sku,
            integer(q),
            integer(balance),
            integer(discount, 0, 100),
            event,
            status,
            rubles(amount),
            note,
        )
        if t.end < t.start:
            raise ValueError("Дата окончания предшествует дате начала.")
        out.append(t)
    return out


def parse_changes(data):
    if not data or data[0] != CHANGE_HEADER:
        raise ValueError("Вложение не содержит таблицу исправлений.")
    out = []
    for number, v, field, value, decision in data[1:]:
        if field == "Заявлено":
            value = rubles(value)
        elif field in ("Количество", "Скидка"):
            value = integer(value, 0, 100 if field == "Скидка" else 100000)
        elif field not in CHANGE_FIELDS:
            raise ValueError("Неизвестная поправка.")
        out.append(Change(number, integer(v, 1), field, value, decision))
    return out


def quotes(page, path):
    if page.columns != OFFER_HEADER:
        raise ValueError("На странице нет нужного прайс-листа.")
    result = []
    for anchor, fields, _ in page.records:
        sku, name, vendor, raw, iso, stock, days, fee, available = fields
        try:
            cents, code = price(raw, iso)
        except ValueError:
            cents, code = None, ""
        result.append(
            Offer(
                sku,
                name,
                vendor,
                raw,
                iso,
                integer(stock),
                integer(days),
                rubles(fee),
                available == "Да",
                f"../{path}#{anchor}",
                cents,
                code,
            )
        )
    return result


def collapse(entries, rule):
    out = {}
    for row in entries:
        old = out.get(row.number)
        if old and old.revision == row.revision and row != old:
            raise ValueError("Строки с одинаковой версией противоречат друг другу.")
        if old is None or (
            row.revision != old.revision
            and (row.revision > old.revision) == (rule == "last")
        ):
            out[row.number] = row
    return list(out.values())


def correct(entries, changes, rule):
    grouped = {t.number: t for t in entries}
    applied = 0
    for c in changes:
        t = grouped.get(c.number)
        if t is None or c.revision != t.revision:
            continue
        if rule == "skip" or not (
            c.decision == FINAL or rule == "approved" and c.decision == SIGNED
        ):
            continue
        grouped[c.number] = replace(t, **{CHANGE_FIELDS[c.field]: c.value})
        applied += 1
    return list(grouped.values()), applied


def filter_period(entries, terms, rule):
    valid = {"closed": CLOSED, "pending": PENDING, "both": None}[rule]
    return [
        t
        for t in entries
        if terms.start <= t.start <= terms.end
        and t.status != VOID
        and (not valid or t.status == valid)
    ]


def filter_returns(entries, rule):
    keep = {"sales": SALE, "refunds": RETURN, "net": None}[rule]
    return [t for t in entries if keep is None or t.event == keep]


def quantities(entries, terms, rule):
    out = []
    for t in entries:
        q = t.quantity
        if rule in ("stock", "pack"):
            q = max(q - t.balance, 0)
        if rule in ("day", "night"):
            q *= (t.end - t.start).days + (1 if rule == "day" else 0)
        if rule in ("pack", "block"):
            q = (q + terms.block - 1) // terms.block
        out.append((t, q))
    return out


def _round(cents):
    return int(cents.to_integral_value(rounding=ROUND_HALF_UP))


def convert(offers, rates):
    values = {}
    for o in offers:
        if o.enabled and o.minor is not None and o.currency in rates:
            cents = _round(Decimal(o.minor) * rates[o.currency] / 100)
            values.setdefault(o.sku, []).append((o, cents))
    return values


def pair(quantities, offers, rule):
    def order(x):
        o, cost = x
        first = {"cheap": cost, "fast": o.days, "reserve": -o.stock}[rule]
        return first, cost, o.days, o.vendor

    return [
        (
            trade,
            q,
            *min(
                [item for item in offers.get(trade.sku, ()) if item[0].stock >= q],
                key=order,
                default=(None, None),
            ),
        )
        for trade, q in quantities
    ]


def amounts(pairs, fee_rule):
    rows = []
    for trade, q, offer, cost in pairs:
        ret = trade.event == RETURN
        stated = -trade.declared if ret else trade.declared
        fee = 0
        amount = delta = None
        if offer is not None:
            if fee_rule == "once" and q > 0 and not ret:
                fee = offer.fee
            raw = Decimal(q * cost) * (100 - trade.discount) / 100
            amount = _round(raw) + fee
            if ret:
                amount = -amount
            delta = stated - amount
        rows.append(Line(trade, q, offer, cost, fee, stated, amount, delta))
    return rows


def flag(entries, tolerance, rule):
    ids = set()
    for l in entries:
        if l.delta is None or (
            abs(l.delta) > tolerance
            and (rule == "any" or (rule == "excess") == (l.delta > 0))
        ):
            ids.add(l.trade.number)
    return ids


def summarize(rows, rule):
    groups = {}
    for row in rows:
        label = row.vendor if rule == "vendor" else getattr(row.trade, rule)
        g = groups.setdefault(label, [0, 0, 0, 0, 0])
        g[0] += 1
        if row.total is None:
            g[1] += 1
        else:
            g[2] += row.declared
            g[3] += row.total
            g[4] += row.delta
    return [(key, *values) for key, values in sorted(groups.items())]


def ordered(rows, rule):
    def key(l):
        if rule == "date":
            return l.trade.start
        if rule == "error":
            return -abs(l.delta or 0)
        if rule == "total":
            return -(l.total or 0)
        return l.trade.number

    result = sorted(rows, key=lambda l: l.trade.number)
    result.sort(key=key)
    result.sort(key=lambda l: l.total is None)
    return result


def selected_offers(pairs):
    offers = {o.link: (o, cost) for _, _, o, cost in pairs if o}
    return sorted(offers.values(), key=lambda v: (v[0].sku, v[0].vendor, v[0].link))
