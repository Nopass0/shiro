"""Visible actions. This layer has no access to grading results or target choices."""

from __future__ import annotations

import random

from .spec import PACKAGES, names

# stage, application, action kind, prerequisites, title and explanation.
_FLOW = (
    (
        "scan",
        "files",
        "read",
        "",
        "Открыть папку задания",
        "Посмотреть входящие файлы и определить состав работы.",
    ),
    (
        "doc",
        "document",
        "select",
        "scan",
        "Условия",
        "Прочитать договор и его таблицу курсов.",
    ),
    (
        "inbox",
        "mail",
        "read",
        "scan",
        "Проверить входящие",
        "Собрать темы учебных писем.",
    ),
    (
        "read",
        "mail",
        "select",
        "inbox",
        "Открыть письмо",
        "Прочитать условия сверки и проверить вложения.",
    ),
    (
        "extract",
        "files",
        "select",
        "read",
        "Сохранить правки",
        "Скопировать вложение в рабочую папку без изменения входящего письма.",
    ),
    (
        "index",
        "browser",
        "read",
        "scan",
        "Открыть стартовую страницу",
        "Найти ссылки на каталоги поставщиков.",
    ),
    (
        "catalog",
        "browser",
        "select",
        "index",
        "Открыть выпуск",
        "Перейти к первой странице выбранного каталога.",
    ),
    (
        "follow",
        "browser",
        "read",
        "catalog",
        "Пройти по ссылке на продолжение",
        "Собрать цены с обеих страниц и проверить валюты, остатки и сроки.",
    ),
    (
        "csv",
        "sheet",
        "read",
        "scan",
        "Импортировать Операции.csv",
        "Разобрать разделители, переносы, даты и копейки.",
    ),
    (
        "book",
        "sheet",
        "read",
        "scan",
        "Прочитать Реестр.xlsx",
        "Загрузить все строки реестра из книги.",
    ),
    (
        "revision",
        "sheet",
        "select",
        "csv book read",
        "Разобрать повторы",
        "Свести операции с одинаковым номером к одной версии.",
    ),
    (
        "correction",
        "sheet",
        "select",
        "revision extract",
        "Внести исправления",
        "Сопоставить вложение по номеру и версии.",
    ),
    (
        "status",
        "sheet",
        "select",
        "correction doc",
        "Применить период и статус",
        "Выбрать строки основного реестра после исключения отменённых.",
    ),
    (
        "returns",
        "sheet",
        "select",
        "status",
        "Учесть возвраты",
        "Установить состав операций и знак сумм.",
    ),
    (
        "basis",
        "sheet",
        "select",
        "doc returns",
        "Рассчитать объёмы",
        "Перевести количества, остатки и даты в расчётные единицы.",
    ),
    (
        "fx",
        "sheet",
        "select",
        "doc follow",
        "Привести валюты к рублям",
        "Применить курс договора к ценам. Округлить цену единицы до копеек.",
    ),
    (
        "offer",
        "sheet",
        "select",
        "basis fx",
        "Сопоставить предложения",
        "Проверить артикулы и достаточность запасов, выбрать предложение.",
    ),
    (
        "fee",
        "sheet",
        "select",
        "offer",
        "Учесть сбор",
        "Проверить, нужен ли сбор после скидки.",
    ),
    (
        "compute",
        "sheet",
        "compute",
        "fee",
        "Рассчитать суммы",
        "Применить скидки, определить заявленные суммы со знаком и разницы.",
    ),
    (
        "trigger",
        "sheet",
        "select",
        "compute",
        "Найти расхождения",
        "Отобрать суммы за пределами допуска и все операции без цены.",
    ),
    (
        "group",
        "sheet",
        "select",
        "compute",
        "Подготовить сводку",
        "Собрать число операций и денежные итоги по группам.",
    ),
    (
        "order",
        "sheet",
        "select",
        "compute",
        "Упорядочить строки",
        "Расположить операции в реестре с учётом совпадений.",
    ),
    (
        "register",
        "sheet",
        "write",
        "trigger group order",
        "Сохранить Сверка.xlsx",
        "Сформировать книгу с реестром, итогами и деталями расхождений.",
    ),
    (
        "exceptions",
        "files",
        "write",
        "trigger order",
        "Выгрузить Расхождения.csv",
        "Подготовить отдельную таблицу для проверки спорных операций.",
    ),
    (
        "proof",
        "browser",
        "write",
        "offer",
        "Собрать Источники.html",
        "Сохранить ссылки на конкретные предложения с подтверждением цены.",
    ),
    (
        "memo",
        "document",
        "write",
        "register exceptions proof",
        "Оформить Записка.docx",
        "Изложить выводы, сверить сводку и привести примеры расхождений.",
    ),
    (
        "receiver",
        "mail",
        "select",
        "memo",
        "Создать черновик ответа",
        "Вставить фактические итоги и указать получателя. Доставка отключена.",
    ),
    (
        "package",
        "mail",
        "select",
        "receiver",
        "Приложить документы",
        "Прикрепить выбранный набор файлов к черновику без отправки.",
    ),
    (
        "verify",
        "review",
        "review",
        "package",
        "Проверить весь результат",
        "Сверить документы, суммы, ссылки, адресата и содержимое вложений.",
    ),
)

FLOW = {
    key: (app, kind, tuple(deps.split()), title, desc)
    for key, app, kind, deps, title, desc in _FLOW
}
LABELS = {
    "revision": {
        "last": "Оставить наибольший номер версии",
        "first": "Оставить наименьший номер версии",
    },
    "correction": {
        "approved": "Применить обе согласованные категории",
        "final": "Только с окончательным утверждением",
        "skip": "Сохранить данные исходного реестра",
    },
    "status": {
        "closed": "Только проведённые",
        "pending": "Только на проверке",
        "both": "Оба рабочих статуса",
    },
    "returns": {
        "sales": "Отчёт о продажах",
        "refunds": "Отчёт о возвратах",
        "net": "Продажи за вычетом возвратов",
    },
    "basis": {
        "unit": "Каждая единица целиком",
        "stock": "Разница между потребностью и запасом",
        "pack": "Упаковки для покрытия недостачи",
        "day": "Календарные дни с датой окончания",
        "night": "Ночёвки без даты выезда",
        "block": "Начатые партии без вычета запаса",
    },
    "fx": {
        "contract": "По курсу при заключении договора",
        "billing": "По курсу на дату счёта",
    },
    "offer": {
        "cheap": "Приоритет низкой цены",
        "fast": "Приоритет короткого срока",
        "reserve": "Приоритет большого остатка",
    },
    "fee": {"once": "Один сбор с продажи", "none": "Без сбора за доставку"},
    "trigger": {
        "any": "Все значимые отклонения",
        "excess": "Только превышение расчётной суммы заявленной",
        "short": "Только недостача в заявленной сумме",
    },
    "group": {
        "branch": "Разрез по филиалам",
        "client": "Разрез по контрагентам",
        "vendor": "Разрез по поставщикам",
        "sku": "Разрез по артикулам",
    },
    "order": {
        "date": "Дата по возрастанию",
        "total": "Сумма по убыванию",
        "error": "Абсолютная разница по убыванию",
        "number": "Номер по возрастанию",
    },
    "package": {k: names(k) for k in PACKAGES},
}


def options(b):
    def listed(values):
        return {str(i): v for i, v in enumerate(values)}

    return {
        **LABELS,
        "doc": listed([x.split("/")[-1] for x in b.docs]),
        "read": listed(b.subjects),
        "extract": listed(b.corrections),
        "catalog": listed(b.catalogs),
        "receiver": listed(b.addresses),
    }


def action(app, stage, kind, title, description):
    return {
        "id": f"{app}.{stage}",
        "app": app,
        "kind": kind,
        "title": title,
        "description": description,
    }


def choices(selections, labels, token, modify=False):
    """Menu order is independent of which variants satisfy a brief."""
    items = []
    for stage, (app, kind, deps, title, desc) in FLOW.items():
        if modify:
            if stage in selections and stage in labels:
                old = labels[stage][selections[stage]]
                items.append(
                    action(
                        "review",
                        "change." + stage,
                        "review",
                        "Изменить · " + title,
                        "Выбрано «"
                        + old
                        + "». Зависимые результаты потребуется обновить.",
                    )
                )
        elif stage not in selections and all(d in selections for d in deps):
            if stage in labels:
                for variant, label in labels[stage].items():
                    items.append(action(app, stage + "." + variant, kind, label, desc))
            else:
                items.append(action(app, stage, kind, title, desc))
    random.Random(token).shuffle(items)
    if modify:
        items.append(
            action(
                "review",
                "back",
                "review",
                "Вернуться к работе",
                "Оставить все решения без изменений.",
            )
        )
    elif any(s in labels for s in selections):
        items.append(
            action(
                "review",
                "reconsider",
                "review",
                "Пересмотреть выбор",
                "Сменить документ, правило, получателя или состав вложений.",
            )
        )
    return items


def remaining(selected, changed):
    """A new input invalidates only its downstream operations."""
    kept = {}
    for stage, (_, _, deps, _, _) in FLOW.items():
        if stage != changed and stage in selected and all(d in kept for d in deps):
            kept[stage] = selected[stage]
    return kept


def observe(
    b,
    selected,
    labels,
    *,
    revision=0,
    steps=0,
    app="files",
    message="",
    speech="",
    ok=True,
    status="active",
    modify=False,
    files=None,
    facts=None,
):
    items = (
        choices(selected, labels, b.code + "/" + str(revision), modify)
        if status == "active"
        else []
    )
    return {
        "ok": ok,
        "scenario": b.scenario.id,
        "title": b.title,
        "task": b.task,
        "status": status,
        "revision": revision,
        "steps": steps,
        "app": app,
        "message": message,
        "speech": speech,
        "progress": round(len(selected) / len(FLOW), 4) if status != "done" else 1.0,
        "facts": {"selected": dict(selected), **(facts or {})},
        "files": files or [],
        "candidates": items,
    }
