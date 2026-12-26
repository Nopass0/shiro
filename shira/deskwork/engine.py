"""Apply one visible office operation against local material."""

from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import timedelta

from . import deliverables, operations
from .formats import csv_rows, encode_mail, read_mail, read_page
from .office import read_book, read_document
from .records import Result
from .spec import BRIEF, INDEX, LEDGER_BOOK, LEDGER_CSV, OUT, PACKAGES, money


@dataclass(frozen=True)
class Step:
    value: object
    message: str
    output: tuple[str, bytes] | None = None


def _issues(values):
    selected = values["trigger"]
    return [entry for entry in values["order"] if entry.trade.number in selected]


def _result(values):
    lines = values["order"]
    groups = values["group"]
    return Result(
        lines,
        _issues(values),
        groups,
        sum(row[4] for row in groups),
        sum(row[3] for row in groups),
        sum(row[2] for row in groups),
        operations.selected_offers(values["offer"]),
    )


def _load_changes(payload, work):
    rows = (
        csv_rows(payload)
        if work.endswith(".csv")
        else read_book(payload)["Исправления"]
    )
    return operations.parse_changes(rows)


def _link(links, label):
    choices = [url for text, url in links if text == label]
    if len(choices) != 1 or not choices[0].endswith(".html") or "/" in choices[0]:
        raise ValueError("Ссылка в каталоге не найдена.")
    return "Сайт/" + choices[0]


def apply(stage, option, b, selected, v, source, working):
    """Source and working are bounded readers. Only Step.output may be published."""
    if stage == "scan":
        return Step(
            source(BRIEF).decode("utf-8-sig"),
            "Папка открыта. Найдены две части реестра, договоры, письма и каталог.",
        )
    if stage == "doc":
        name = b.docs[int(option)]
        terms = operations.contract(*read_document(source(name)))
        return Step(
            terms, "Открыт " + name.split("/")[-1] + ". Прочитаны условия и курсы."
        )
    if stage == "inbox":
        subjects = tuple(read_mail(source(p)).subject for p in b.mail_files)
        return Step(subjects, f"Получены темы писем. Во входящих {len(subjects)}.")
    if stage == "read":
        mail = read_mail(source(b.mail_files[int(option)]))
        return Step(
            mail, f"Открыто письмо «{mail.subject}». Вложений {len(mail.attachments)}."
        )
    if stage == "extract":
        name = b.corrections[int(option)]
        data = v["read"].attachments[name]
        changes = _load_changes(data, b.work)
        return Step(
            changes,
            f"Вложение «{name}» сохранено. Загружено поправок {len(changes)}.",
            (b.work, data),
        )
    if stage == "index":
        page = read_page(source(INDEX))
        return Step(page.links, f"В каталоге найдено выпусков {len(page.links)}.")
    if stage == "catalog":
        label = b.catalogs[int(option)]
        path = _link(v["index"], label)
        page = read_page(source(path))
        return Step(
            (page.links, operations.quotes(page, path)),
            f"Открыт «{label}». Предложений на первой странице {len(page.records)}.",
        )
    if stage == "follow":
        links, first = v["catalog"]
        path = _link(links, "Следующая страница")
        second = operations.quotes(read_page(source(path)), path)
        count = sum(t.minor is None for t in first + second)
        return Step(
            first + second,
            f"Предложений {len(first) + len(second)}. Исключено из-за цены или валюты {count}.",
        )
    if stage == "csv":
        rows = operations.ledger(csv_rows(source(LEDGER_CSV)))
        return Step(
            rows,
            f"Переносы внутри полей учтены. Из CSV прочитано операций {len(rows)}.",
        )
    if stage == "book":
        rows = operations.ledger(read_book(source(LEDGER_BOOK))["Операции"])
        return Step(rows, f"Книга прочитана. В таблице {len(rows)} строк данных.")
    if stage == "revision":
        entries = v["csv"] + v["book"]
        rows = operations.collapse(entries, option)
        return Step(
            rows,
            f"Уникальных номеров {len(rows)}. Убрано повторов и других версий {len(entries) - len(rows)}.",
        )
    if stage == "correction":
        changes = _load_changes(working(b.work), b.work)
        rows, used = operations.correct(v["revision"], changes, option)
        return Step(rows, f"Применено правок {used}. Пропущено {len(changes) - used}.")
    if stage == "status":
        rows = operations.filter_period(v["correction"], v["doc"], option)
        return Step(
            rows, f"За выбранный период и статус осталось операций {len(rows)}."
        )
    if stage == "returns":
        rows = operations.filter_returns(v["status"], option)
        return Step(rows, f"С учётом отбора по возвратам осталось строк {len(rows)}.")
    if stage == "basis":
        rows = operations.quantities(v["returns"], v["doc"], option)
        return Step(
            rows, f"Расчётных единиц без изменения знака {sum(q for _, q in rows)}."
        )
    if stage == "fx":
        rates = operations.convert(v["follow"], v["doc"].rates[option])
        return Step(
            rates, f"Есть однозначные цены в рублях для {len(rates)} артикулов."
        )
    if stage == "offer":
        pairs = operations.pair(v["basis"], v["fx"], option)
        return Step(
            pairs,
            f"Без допустимого предложения осталось строк {sum(o is None for _, _, o, _ in pairs)}.",
        )
    if stage == "fee":
        fees = sum(
            o.fee
            for t, q, o, _ in v["offer"]
            if o and q and t.event == "Продажа" and option == "once"
        )
        return Step(fees, f"Сборы составляют {money(fees)} ₽.")
    if stage == "compute":
        rows = operations.amounts(v["offer"], selected["fee"])
        return Step(
            rows,
            f"Итого по операциям с ценой {money(sum(t.total or 0 for t in rows))} ₽.",
        )
    if stage == "trigger":
        result = operations.flag(v["compute"], v["doc"].tolerance, option)
        return Step(result, f"Для отдельной проверки отобрано строк {len(result)}.")
    if stage == "group":
        groups = operations.summarize(v["compute"], option)
        return Step(groups, f"Подготовлена сводка. Групп {len(groups)}.")
    if stage == "order":
        rows = operations.ordered(v["compute"], option)
        return Step(rows, "Сортировка завершена. Операции без цены помещены в конец.")
    if stage == "register":
        result = _result(v)
        return Step(
            result,
            "Сохранена книга с реестром, сводкой и расхождениями.",
            (OUT["book"], deliverables.spreadsheet(result)),
        )
    if stage == "exceptions":
        data = deliverables.separate(_issues(v))
        return Step(
            None, "Отдельная таблица расхождений сохранена.", (OUT["csv"], data)
        )
    if stage == "proof":
        links = operations.selected_offers(v["offer"])
        return Step(
            None,
            f"Ссылок на использованные предложения {len(links)}.",
            (OUT["proof"], deliverables.proof(b, links)),
        )
    if stage == "memo":
        for name in ("book", "proof", "csv"):
            working(OUT[name])
        file = b.docs[int(selected["doc"])].split("/")[-1]
        label = b.catalogs[int(selected["catalog"])]
        data = deliverables.memo(b, v["register"], file, label)
        return Step(
            None,
            "Записка с итогами и примерами расхождений сохранена.",
            (OUT["document"], data),
        )
    if stage == "receiver":
        working(OUT["document"])
        source_mail = v["read"]
        data = deliverables.draft(
            b, source_mail, b.addresses[int(option)], v["register"]
        )
        return Step(
            None,
            "Создан локальный черновик ответа. Письмо не отправлено.",
            (OUT["draft"], data),
        )
    if stage == "package":
        mail = read_mail(working(OUT["draft"]))
        attachments = {OUT[k].split("/")[-1]: working(OUT[k]) for k in PACKAGES[option]}
        data = encode_mail(
            replace(mail, attachments=attachments), b.end + timedelta(days=5)
        )
        return Step(
            None,
            f"В черновике вложений {len(attachments)}. Отправка отключена.",
            (OUT["draft"], data),
        )
    raise ValueError("Неизвестная операция.")


def facts(values):
    """Compact public information for the current observation, without binary payloads."""
    info = {}
    if "doc" in values:
        terms = values["doc"]
        info["document"] = terms.text
        info["rates"] = terms.rates
        info["block"] = terms.block
        info["tolerance_kop"] = terms.tolerance
    if "read" in values:
        mail = values["read"]
        info["letter"] = mail.text
        info["attachments"] = list(mail.attachments)
    if "inbox" in values:
        info["subjects"] = list(values["inbox"])
    if "index" in values:
        info["catalogs"] = [v[0] for v in values["index"]]
    if "compute" in values:
        info["total_kop"] = sum(t.total or 0 for t in values["compute"])
        info["unpriced"] = sum(t.total is None for t in values["compute"])
    info["counts"] = {
        name: len(values[name])
        for name in (
            "csv",
            "book",
            "follow",
            "revision",
            "extract",
            "status",
            "returns",
            "compute",
            "trigger",
            "group",
        )
        if name in values
    }
    return info
