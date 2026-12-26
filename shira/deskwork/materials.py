"""Create deterministic, fictional source materials in standard desktop formats."""

from __future__ import annotations

import random
from dataclasses import dataclass, replace
from datetime import timedelta

from .formats import Mail, csv_bytes, decimal, encode_mail, page
from .office import document, workbook
from .records import (
    CHANGE_HEADER,
    CLOSED,
    DRAFT,
    FINAL,
    OFFER_HEADER,
    PENDING,
    RETURN,
    SALE,
    SIGNED,
    TRADE_HEADER,
    VOID,
    Change,
    Offer,
    Trade,
)
from .reference import line
from .spec import (
    BRANCHES,
    BRIEF,
    FROM,
    INDEX,
    LEDGER_BOOK,
    LEDGER_CSV,
    SUPPLIERS,
    money,
)


@dataclass(frozen=True)
class Source:
    left: list[Trade]
    right: list[Trade]
    changes: list[Change]
    offers: list[Offer]


def catalog_name(which, part):
    return f"catalog-{int(which) + 1}-{part}.html"


def issue_id(b, i):
    return f"<in-{i}-{b.code}@case.example.invalid>"


def _money(kop, i):
    text = money(kop)
    if i % 4 == 1:
        return text.replace(" ", "\u00a0")
    if i % 4 == 2:
        return text.replace(" ", "").replace(",", ".")
    if i % 4 == 3:
        return text.replace(" ", "\u202f")
    return text


def _date(d, i):
    return d.strftime(("%d.%m.%Y", "%Y-%m-%d", "%d/%m/%Y")[i % 3])


def _skus(b):
    count = min(42, max(12, b.rows // 9))
    return [f"{b.code[:3]}-{i:03d}" for i in range(1, count + 1)]


def _catalog(b, which):
    r = random.Random(f"{b.code}/{b.seed}/catalog/{which}")
    products = b.scenario.products.split("|")
    skus = _skus(b) + ["CUR-000"]
    offers = []
    for j, sku in enumerate(skus):
        name = f"{products[j % len(products)]} · {j + 1:02d}"
        for k, provider in enumerate(SUPPLIERS):
            part = 1 + (j + k) % 2
            link = f"../Сайт/{catalog_name(which, part)}#p{j + 1:03d}-{k + 1}"
            currency = ("RUB", "USD", "EUR")[(j + k) % 3]
            base = r.randint(10000, 79000)
            minor = base if currency == "RUB" else r.randint(120, 930)
            iso = currency
            symbol = {"RUB": "₽", "USD": "$", "EUR": "€"}[iso]
            raw = _money(minor, j + k)
            raw = f"{raw} {symbol}" if (j + k) % 2 else f"{symbol} {raw}"
            if currency != "USD" and (j + k) % 5 == 0:
                iso = "—"
            stock = 900 - 150 * k if j < 5 else r.choice((0, 4, 9, 32, 80, 360, 1000))
            days = (6, 1, 4)[k] if j < 5 else r.randint(1, 10)
            fee = r.randint(3, 95) * 100
            enabled = j < 5 or r.random() > 0.13
            if sku == "CUR-000" or (j > 5 and j % 5 == 0 and k == 1):
                raw, iso, minor, currency = [
                    ("$ 12,50", "—", None, ""),
                    ("15,99 €", "USD", None, ""),
                    ("по запросу", "RUB", None, ""),
                ][k]
            offers.append(
                Offer(
                    sku,
                    name,
                    provider,
                    raw,
                    iso,
                    stock,
                    days,
                    fee,
                    enabled,
                    link,
                    minor,
                    currency,
                )
            )
    r.shuffle(offers)
    return offers


def records(b):
    r = random.Random(f"{b.code}/{b.seed}/rows")
    p = b.policy
    skus = _skus(b)
    offers = _catalog(b, p["catalog"])
    left, right, changes = [], [], []
    selected_status = {"closed": CLOSED, "pending": PENDING, "both": CLOSED}[
        p["status"]
    ]
    clients = ("Клевер", "Бумага", "Скала", "Линия", "Фьорд", "Лира", "Утро", "Точка")
    for i in range(b.rows):
        short = i < 12
        d = b.start + timedelta(
            days=r.randint(0, (b.end - b.start).days) if short else r.randint(-6, 34)
        )
        end = d + timedelta(days=r.randint(1, 5 if short else 20))
        quantity = r.randint(3, 9) if short else r.randint(1, 28)
        balance = r.randrange(quantity) if short else r.randint(0, 12)
        status = (
            selected_status
            if short
            else r.choice((CLOSED, CLOSED, PENDING, PENDING, VOID))
        )
        kind = (
            {"net": (SALE, RETURN)[i % 2], "sales": SALE, "refunds": RETURN}[
                p["returns"]
            ]
            if short
            else r.choice((SALE, SALE, RETURN))
        )
        if i == 11:
            status = PENDING if selected_status == CLOSED else CLOSED
        sku = skus[i % 4] if short else r.choice(skus)
        if i == 8 or i % 41 == 31:
            sku = "ABS-000"
        if i == 9 or i % 43 == 36:
            sku = "CUR-000"
        number = f"{b.code[:3]}-{i + 1:05d}"
        client = f"Учебный «{r.choice(clients)}-{r.randint(1, 3)}»"
        note = (
            f'Метка {i + 1}, секция "{i % 6 + 1}"\nПроверка; учебная строка'
            if i % 7 == 0
            else f"Серия {i % 12 + 1}"
        )
        original = Trade(
            number,
            1,
            d,
            end,
            client,
            r.choice(BRANCHES),
            sku,
            quantity,
            balance,
            r.choice((0, 5, 10, 12, 15)),
            kind,
            status,
            0,
            note,
        )
        versions = [original]
        if i % 4 == 0 or i == 3:
            versions.append(
                replace(
                    original,
                    revision=2,
                    quantity=quantity + 3,
                    discount=(original.discount + 5) % 25,
                )
            )
        for t in versions:
            estimated = line(b, t, offers).total
            amount = abs(estimated) if estimated is not None else r.randint(50, 80000)
            diff = {
                0: 1800,
                1: 0,
                4: b.tolerance,
                5: -b.tolerance,
                6: b.tolerance + 1,
                7: -b.tolerance - 1,
            }.get(i, r.choice((0, 0, 0, 0, 50, -70, 1001, -1290, 6053, -8032)))
            declared = max(0, amount + (diff if t.event == SALE else -diff))
            changed = replace(t, declared=declared)
            (left if (i + t.revision) % 2 else right).append(changed)
            if i % 19 == 0:
                (right if (i + t.revision) % 2 else left).append(changed)
        target = versions[-1 if p["revision"] == "last" else 0]
        if i in (2, 3) or (i >= 12 and i % 5 == 2):
            decision = (
                FINAL
                if i == 2
                else SIGNED
                if i == 3
                else r.choice((FINAL, SIGNED, DRAFT))
            )
            field, value = r.choice(
                [
                    ("Статус", selected_status),
                    ("Количество", quantity + 2),
                    ("Скидка", 25),
                    ("Артикул", skus[0]),
                    ("Заявлено", r.randint(30, 80000)),
                ]
            )
            if short:
                field, value = "Количество", quantity + 8
            changes.append(Change(number, target.revision, field, value, decision))
        if i % 15 == 1:
            changes.append(Change(number, target.revision + 9, "Статус", VOID, FINAL))
    changes.extend(
        [
            Change("XXX-90900", 1, "Количество", 10, FINAL),
            Change(f"{b.code[:3]}-00005", 1, "Скидка", 65, DRAFT),
        ]
    )
    r.shuffle(changes)
    r.shuffle(left)
    r.shuffle(right)
    return Source(left, right, changes, offers)


def _ledger(entries, book):
    rows = [TRADE_HEADER]
    for i, t in enumerate(entries):
        start = t.start if book else _date(t.start, i)
        end = t.end if book else _date(t.end, i + 1)
        amount = decimal(t.declared) if book else _money(t.declared, i)
        rows.append(
            [
                t.number,
                t.revision,
                start,
                end,
                t.client,
                t.branch,
                t.sku,
                t.quantity,
                t.balance,
                t.discount,
                t.event,
                t.status,
                amount,
                t.note,
            ]
        )
    return workbook({"Операции": rows}) if book else csv_bytes(rows)


def _change_table(changes, book):
    rows = [CHANGE_HEADER]
    for i, c in enumerate(changes):
        value = c.value
        if c.field == "Заявлено":
            value = decimal(value) if book else _money(value, i)
        rows.append([c.number, c.revision, c.field, value, c.decision])
    return workbook({"Исправления": rows}) if book else csv_bytes(rows, ",")


def offer_pages(b, which, offers):
    title = b.catalogs[int(which)]
    pages = {}
    for part in (1, 2):
        path = catalog_name(which, part)
        rows = []
        for t in offers:
            if t.link.split("#")[0] != "../Сайт/" + path:
                continue
            data = [
                t.sku,
                t.name,
                t.vendor,
                t.raw,
                t.iso,
                t.stock,
                t.days,
                money(t.fee),
                "Да" if t.enabled else "Нет",
            ]
            rows.append((t.link.split("#")[1], data, ""))
        buttons = [("К оглавлению", "index.html")]
        if part == 1:
            buttons.append(("Следующая страница", catalog_name(which, 2)))
        else:
            buttons.append(("Предыдущая страница", catalog_name(which, 1)))
        pages["Сайт/" + path] = page(
            title + f" · {part} из 2",
            f"По делу {b.code}. Цены указаны за расчётную единицу. Запас указан в тех же единицах.",
            buttons,
            OFFER_HEADER,
            rows,
        )
    return pages


def inputs(b, source):
    """Construct only inputs and distractors. No solved file is ever staged."""
    out = {
        BRIEF: b.task.encode("utf-8-sig"),
        LEDGER_CSV: _ledger(source.left, False),
        LEDGER_BOOK: _ledger(source.right, True),
    }
    for i, filename in enumerate(b.docs):
        is_current = str(i) == b.policy["doc"]
        rates = [["Код", "Договор, ₽", "Счёт, ₽"]]
        for currency in ("RUB", "USD", "EUR"):
            extra = 0 if is_current or currency == "RUB" else 560
            rates.append(
                [
                    currency,
                    *[
                        money(b.rates[key][currency] + extra)
                        for key in ("contract", "billing")
                    ],
                ]
            )
        parameters = [
            ["Показатель", "Значение"],
            ["Единиц в блоке", str(b.block if is_current else b.block + 2)],
            ["Начало", str(b.start)],
            ["Конец", str(b.end)],
            ["Допуск, ₽", money(b.tolerance)],
        ]
        title = filename.split("/")[-1][:-5] + " · " + b.scenario.title
        text = (
            b.memo
            if is_current
            else b.memo.replace("на день договора", "на день выставления счёта")
        )
        out[filename] = document(
            title,
            text.splitlines(),
            [("Курсы валют", rates), ("Параметры сверки", parameters)],
        )
    out[INDEX] = page(
        "Каталоги поставщиков",
        f"Документы проекта {b.code}. Откройте согласованный выпуск.",
        [(label, catalog_name(i, 1)) for i, label in enumerate(b.catalogs)],
    )
    for i in range(len(b.catalogs)):
        items = source.offers if str(i) == b.policy["catalog"] else _catalog(b, i)
        out.update(offer_pages(b, i, items))
    for i, name in enumerate(b.mail_files):
        items = {}
        current = b.policy["read"] == str(i)
        for j, filename in enumerate(b.corrections):
            active = current and b.policy["extract"] == str(j)
            changes = (
                source.changes
                if active
                else [
                    replace(c, value=c.value + 11 + i + j)
                    if c.field == "Количество"
                    else c
                    for c in source.changes
                ]
            )
            items[filename] = _change_table(changes, filename.endswith(".xlsx"))
        text = (
            b.letter
            if current
            else b.letter.replace("Коллеги", "Участники проверки").replace(
                "самая поздняя", "самая ранняя"
            )
        )
        email = Mail(
            b.addresses[i], FROM, b.subjects[i], issue_id(b, i), "", False, text, items
        )
        out[name] = encode_mail(email, b.end + timedelta(days=1 + i))
    return out
