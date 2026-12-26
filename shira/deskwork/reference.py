"""Independent reference over canonical synthetic records, outside the step engine.

Uses integer arithmetic on minor units and a separate selection and grouping
implementation. Nothing in this module is sent in a planner observation.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import replace
from itertools import groupby

from .records import (
    CHANGE_FIELDS,
    CLOSED,
    FINAL,
    PENDING,
    RETURN,
    SALE,
    SIGNED,
    Line,
    Result,
)


def line(b, trade, listings):
    p = b.policy
    days = (trade.end - trade.start).days
    shortage = max(0, trade.quantity - trade.balance)
    q = {
        "unit": trade.quantity,
        "stock": shortage,
        "pack": -(-shortage // b.block),
        "day": trade.quantity * (days + 1),
        "night": trade.quantity * days,
        "block": -(-trade.quantity // b.block),
    }[p["basis"]]
    sign = -1 if trade.event == RETURN else 1
    stated = sign * trade.declared
    candidates = []
    for offer in listings:
        if (
            offer.sku != trade.sku
            or offer.minor is None
            or not offer.enabled
            or offer.stock < q
        ):
            continue
        cost = (offer.minor * b.rates[p["fx"]][offer.currency] + 50) // 100
        key = {
            "cheap": (cost, offer.days),
            "fast": (offer.days, cost),
            "reserve": (-offer.stock, cost, offer.days),
        }[p["offer"]]
        candidates.append(((*key, offer.vendor), offer, cost))
    if not candidates:
        return Line(trade, q, None, None, 0, stated, None, None)
    _, offer, cost = min(candidates, key=lambda v: v[0])
    charge = offer.fee if p["fee"] == "once" and q and sign == 1 else 0
    amount = sign * ((cost * q * (100 - trade.discount) + 50) // 100 + charge)
    return Line(trade, q, offer, cost, charge, stated, amount, stated - amount)


def expected(b, source):
    """Solve separately from the office actions, starting with unique revisions."""
    p = b.policy
    edits = defaultdict(dict)
    for c in source.changes:
        if c.decision == FINAL or (
            c.decision == SIGNED and p["correction"] == "approved"
        ):
            edits[(c.number, c.revision)][CHANGE_FIELDS[c.field]] = c.value
    merged = sorted(source.left + source.right, key=lambda t: (t.number, t.revision))
    statuses = {"closed": {CLOSED}, "pending": {PENDING}, "both": {CLOSED, PENDING}}[
        p["status"]
    ]
    events = {"net": {SALE, RETURN}, "sales": {SALE}, "refunds": {RETURN}}[p["returns"]]
    lines = []
    for _, collection in groupby(merged, key=lambda t: t.number):
        stack = list(collection)
        entry = stack[0 if p["revision"] == "first" else -1]
        entry = replace(entry, **edits[(entry.number, entry.revision)])
        if (
            b.start <= entry.start <= b.end
            and entry.status in statuses
            and entry.event in events
        ):
            lines.append(line(b, entry, source.offers))

    def order(l):
        value = {
            "number": l.trade.number,
            "date": l.trade.start,
            "error": -abs(l.delta or 0),
            "total": -(l.total or 0),
        }[p["order"]]
        return l.offer is None, value, l.trade.number

    lines.sort(key=order)

    def alert(delta):
        if delta is None:
            return True
        if p["trigger"] == "excess":
            return delta > b.tolerance
        if p["trigger"] == "short":
            return delta < -b.tolerance
        return abs(delta) > b.tolerance

    issues = [l for l in lines if alert(l.delta)]
    grouped = defaultdict(list)
    for l in lines:
        label = {
            "branch": l.trade.branch,
            "client": l.trade.client,
            "sku": l.trade.sku,
            "vendor": l.vendor,
        }[p["group"]]
        grouped[label].append(l)
    groups = []
    for key, group in sorted(grouped.items()):
        priced = [l for l in group if l.offer]
        declared = sum(l.declared for l in priced)
        total = sum(l.total for l in priced)
        groups.append(
            (
                key,
                len(group),
                len(group) - len(priced),
                declared,
                total,
                declared - total,
            )
        )
    sources = sorted(
        {(l.offer, l.price) for l in lines if l.offer},
        key=lambda v: (v[0].sku, v[0].vendor, v[0].link),
    )
    return Result(
        lines,
        issues,
        groups,
        sum(row[4] for row in groups),
        sum(row[3] for row in groups),
        sum(row[2] for row in groups),
        sources,
    )
