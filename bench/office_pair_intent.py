"""Голосом выбрать два разных показателя на одной паре таблиц. Без отправки."""

from __future__ import annotations

import argparse
import json
import random
from decimal import Decimal as D
from pathlib import Path

from integrations.office.matching import MISSING

from . import office_subset_workflow as route
from .office_match_verify import SHA, WEIGHTS, request
from .office_outbox import digest, read, require

SOURCE = b"shiro-office-intent-01"
# Одинаковый предикат у двух запросов. Единственное основание изменить ответ
# — другие названия. В обоих случаях две колонки точно совпадают в 10 строках.
SPEC = (
    (
        19,
        681220,
        "focused",
        "Сравни цену и тариф. В письмо разницы больше ста рублей.",
        route.LABEL,
        "price",
    ),
    (
        20,
        650802,
        "focused",
        "Сравни выручку с поступлениями. В письмо разницы больше ста рублей.",
        route.LABEL,
        "amount",
    ),
)
PAIR = {19: [0, 2], 20: [2, 0]}
FORMS = (
    (
        21,
        630019,
        "focused",
        "Сравни цены с тарифами. В письмо разницы больше ста рублей.",
        route.LABEL,
        "price",
    ),
    (
        22,
        630018,
        "neutral",
        "Сравни расходы и выплаты. В письмо разницы больше ста рублей.",
        route.LABEL,
        "amount",
    ),
)
FORMS_SOURCE = b"shiro-office-forms-01"


def example(seed):
    raw, book = route.example(seed)
    rng = random.Random(seed ^ 0x50172026)
    table = [row.split(";") for row in raw.decode().splitlines()]
    left = [["Цена ₽", "Номер заказа", "Выручка ₽"]]
    by_key = {}
    diff = [10000, -10000, 2973, -2973, 1, -1] + [0] * 10
    rng.shuffle(diff)
    for (_, key, revenue), cents in zip(table[1:], diff, strict=True):
        price = D(rng.randint(25001, 199999)) / 100
        left.append([f"{price:.2f}".replace(".", ","), key, revenue])
        by_key[key] = price + D(cents) / 100
    right = [["Поступления ₽", "Код заказа", "Тариф ₽"]]
    right.extend([amount, key, by_key[key]] for amount, key, _ in book[1:])
    return "".join(";".join(row) + "\r\n" for row in left).encode(), right


def prompt(spec, raw):
    ref = route.prompt(spec, raw)
    if spec[0] in (21, 22):
        ref["expected"].update(fields=PAIR[spec[0] - 2], forms=True)
    else:
        ref["expected"]["fields"] = PAIR[spec[0]]
    return ref


def declined(seed):
    raw, book = example(seed)
    lines = raw.decode().splitlines(keepends=True)
    lines[0] = "Цена ₽;Номер заказа;Расход ₽\r\n"
    book[0] = ["Выплата ₽", "Код заказа", "Тариф ₽"]
    return "".join(lines).encode(), book


def variant(forms):
    return (declined, FORMS_SOURCE, FORMS) if forms else (example, SOURCE, SPEC)


def contrast(folder, *, forms=False):
    """Без голоса модель обязана сообщить неоднозначность. Эталон по каждому ключу."""
    table, marker, _ = variant(forms)
    seed = route.source_check(folder, table=table, marker=marker)
    a, b = [read(folder / name, 1 << 20) for name in route.INPUTS]
    auto = request(a, b)
    require(
        digest(WEIGHTS.read_bytes()) == SHA
        and not auto["ok"]
        and auto["error"] == MISSING,
        "Нужен явный отказ от выбора только по данным",
    )
    _, right = table(seed)
    left = [line.split(";") for line in a.decode().splitlines()[1:]]
    by_key = {row[1]: row for row in right[1:]}
    summary = []
    for x, y in PAIR.values():
        delta = [by_key[row[1]][y] - D(row[x].replace(",", ".")) for row in left]
        summary.append(
            {
                "fields": [x, y],
                "matched": delta.count(0),
                "differences": sum(n != 0 for n in delta),
                "delta": f"{sum(delta):.2f}",
                "selected": sum(abs(n) > 100 for n in delta),
            }
        )
    for i, group in enumerate(summary):
        require(
            group["matched"] == 10
            and group["differences"] == 6
            and group["delta"] == "0.00"
            and group["selected"] == 2 * i,
            "Не различаются две задачи",
        )
    return seed, summary


def prepare(folder, seed, base, *, forms=False):
    table, marker, specs = variant(forms)
    route.prepare(folder, seed, table=table, marker=marker)
    contrast(folder, forms=forms)
    route.synthesize(folder, base, specs=specs, reference=prompt)


def verify(folder, *, windows=False, forms=False):
    table, _, specs = variant(forms)
    seed, summary = contrast(folder, forms=forms)
    events = route.evidence(folder, windows, specs=specs, reference=prompt, named=True)
    files = route.products(folder, seed, table=table)
    if forms:
        events["morphology"] = {
            name: digest((Path("models") / name).read_bytes())
            for name in ("office-inflect.bin", "office-endings.bin")
        }
    return dict(
        seed=seed,
        weights=SHA,
        source="Учебный синтез cl15. Поток T-One по 32 мс, без аудиоустройства.",
        baseline_refused=True,
        cases=summary,
        **events,
        **files,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("--base", type=Path, default=Path(".local/models"))
    cli.add_argument("--windows", action="store_true")
    cli.add_argument("--forms", action="store_true")
    modes = cli.add_mutually_exclusive_group(required=True)
    modes.add_argument("--prepare", type=int)
    modes.add_argument("--verify", action="store_true")
    args = cli.parse_args()
    if args.prepare is not None:
        prepare(args.folder, args.prepare, args.base, forms=args.forms)
    else:
        report = verify(args.folder, windows=args.windows, forms=args.forms)
        with (args.folder / "verified.json").open("x", encoding="utf8") as out:
            json.dump(report, out, indent=2, ensure_ascii=False)
        print(
            report["transport"], report["frames"], report["cases"], report["recipients"]
        )
