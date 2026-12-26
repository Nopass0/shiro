"""A literal, text-driven demonstrator for the closed office practice.

This module intentionally has no dependency on fixtures, grading or model state.
A wrong earlier decision counts as an error unless corrected explicitly.
"""

from __future__ import annotations

import re


def _clean(text):
    return " ".join(text.casefold().replace("ё", "е").split())


# Ambiguity is an error, not a reason to consult the generator.
_RULES = {
    "revision": {
        "first": (
            "самая ранняя",
            "меньший номер версии",
            "используй первоначальную",
            "приоритет принадлежит первой",
        ),
        "last": (
            "самая поздняя",
            "больший номер версии",
            "наиболее свежую",
            "приоритет принадлежит последней",
        ),
    },
    "correction": {
        "approved": ("примите оба", "обе отметки", "и подтверждение", "двух уровней"),
        "final": (
            "исключительно изменения",
            "одна отметка",
            "лишь итоговое",
            "высшего уровня",
        ),
    },
    "status": {
        "closed": (
            "только проведенные",
            "статус должен быть «проведено»",
            "уже проведенные",
            "завершенные проводки",
        ),
        "pending": (
            "только операции на проверке",
            "статус должен быть «на проверке»",
            "еще не проверенные",
            "ожидающими проверки",
        ),
        "both": (
            "и проведенные, и",
            "оставьте два статуса",
            "все, кроме отмененных",
            "лишь аннулированные",
        ),
    },
    "returns": {
        "net": (
            "вычтите возвраты",
            "продажи за минусом",
            "из выручки вычти",
            "оба вида операций",
        ),
        "sales": (
            "только продажи",
            "продажи без возвращенных",
            "выручка до возвратов",
            "строки возврата из выборки",
        ),
        "refunds": (
            "только возвраты",
            "одни возвраты",
            "минусом лишь то",
            "строки продаж исключить",
        ),
    },
    "basis": {
        "unit": (
            "равны количеству",
            "количество без пересчета",
            "по полному количеству",
            "со значением графы «количество»",
        ),
        "stock": (
            "нехватка в штуках",
            "вычтите наличие",
            "недостающие штуки",
            "поштучная потребность",
        ),
        "pack": (
            "целого числа упаковок",
            "полные упаковки",
            "вверх до коробок",
            "целыми пачками",
        ),
        "day": (
            "календарных дней",
            "оба граничных дня",
            "вместе с последним днем",
            "с включением конечной",
        ),
        "night": (
            "число ночей",
            "дни до даты выезда",
            "умножаем на ночевки",
            "разности дат без прибавления",
        ),
        "block": (
            "число начатых блоков",
            "начатые партии",
            "дели исходный объем",
            "квота на блок",
        ),
    },
    "fx": {
        "contract": (
            "на день договора",
            "договорный курс",
            "курсу при подписании",
            "заключение договора",
        ),
        "billing": (
            "на день выставления",
            "курс из счета",
            "из выставленного счета",
            "выпуск счета",
        ),
    },
    "offer": {
        "cheap": (
            "наименьшую цену",
            "сначала сравните стоимость",
            "самый дешевый",
            "возрастанию рублевой цены",
        ),
        "fast": (
            "самое быстрое",
            "сначала сравните срок",
            "успеть быстрее",
            "возрастанию срока",
        ),
        "reserve": (
            "наибольший доступный",
            "максимум запаса",
            "где товара больше",
            "убывание доступного остатка",
        ),
    },
    "fee": {
        "once": (
            "прибавьте сбор",
            "сбор взимается однократно",
            "один сбор за продажу",
            "доплата начисляется",
        ),
        "none": (
            "самовывозом",
            "сбор опустите",
            "доплаты нет",
            "доплата за доставку исключена",
        ),
    },
    "trigger": {
        "any": (
            "отклонения в обе стороны",
            "обоих знаков",
            "любой знак разницы",
            "знак не ограничен",
        ),
        "excess": (
            "завышения заявленной",
            "со знаком плюс",
            "заявили больше",
            "превышение заявкой расчета",
        ),
        "short": (
            "занижения заявленной",
            "расхождения со знаком минус",
            "заявили меньше",
            "превышение расчетом заявки",
        ),
    },
    "group": {
        "branch": (
            "по филиалам",
            "в разрезе филиалов",
            "каждого филиала",
            "графы «филиал»",
        ),
        "client": (
            "по контрагентам",
            "в разрезе контрагентов",
            "каждого клиента",
            "графе «контрагент»",
        ),
        "vendor": (
            "по поставщикам",
            "в разрезе поставщиков",
            "каждого поставщика",
            "графы «поставщик»",
        ),
        "sku": (
            "по артикулам",
            "в разрезе артикулов",
            "каждого артикула",
            "графы «артикул»",
        ),
    },
    "order": {
        "date": (
            "по дате от ранней",
            "ранние даты",
            "старые операции",
            "возрастание даты начала",
        ),
        "total": (
            "по расчетной сумме от большей",
            "крупные расчетные",
            "большие итоги строк",
            "убывание рассчитанного платежа",
        ),
        "error": (
            "по модулю отклонения от большего",
            "большие расхождения по модулю",
            "по величине ошибки",
            "убывание абсолютной разности",
        ),
        "number": (
            "по номеру от меньшего",
            "сначала меньшие номера",
            "наименьшие номера",
            "возрастание идентификатора",
        ),
    },
}


def _target(stage, task, memo, letter, items):
    if stage == "package":
        bundles = {
            e["id"]: set(re.findall("«([^»]+)»", _clean(e["title"]))) for e in items
        }
        wanted = set(re.findall("«([^»]+)»", letter)) & set.union(*bundles.values())
        keys = [ident for ident, files in bundles.items() if files == wanted]
    elif stage in {"doc", "read", "catalog", "extract", "receiver"}:
        source = letter if stage in {"extract", "receiver"} else task
        keys = [e["id"] for e in items if _clean(e["title"]) in source]
    else:
        if stage in {"revision", "correction"}:
            text = letter
        elif stage in {"basis", "fx", "offer", "fee"}:
            text = memo
        else:
            text = task
        endings = [
            kind
            for kind, parts in _RULES[stage].items()
            if any(x in text for x in parts)
        ]
        keys = [
            item["id"] for item in items if item["id"].rsplit(".", 1)[-1] in endings
        ]
    if len(keys) != 1:
        raise ValueError(
            "Не удалось однозначно прочитать условие для этапа " + stage + "."
        )
    return keys[0]


def choose(observation):
    """Return one visible candidate ID, or None when paused or finished."""
    if observation["status"] != "active":
        return None
    task = _clean(observation["task"])
    facts = observation["facts"]
    letter = _clean(facts.get("letter", ""))
    memo = _clean(facts.get("document", ""))
    available = {}
    for item in observation["candidates"]:
        key = item["id"].split(".")[1]
        available.setdefault(key, []).append(item)
    # Respect the order in which the principal sources appear in the request.
    blocks = [
        ("«договор ", ("doc",)),
        (r"«[a-z]{3}-[0-9]{4} · ", ("inbox", "read", "extract")),
        ("«выпуск ", ("index", "catalog", "follow")),
        ("«операции.csv", ("csv", "book")),
    ]
    order = ["back", "scan"]

    def location(block):
        found = re.search(block[0], task)
        return found.start() if found else len(task)

    for _, stages in sorted(blocks, key=location):
        order.extend(stages)
    order.extend(
        (
            "revision",
            "correction",
            "status",
            "returns",
            "basis",
            "fx",
            "offer",
            "fee",
            "compute",
            "trigger",
            "group",
            "order",
            "register",
            "exceptions",
            "proof",
            "memo",
            "receiver",
            "package",
            "verify",
        )
    )
    for stage in order:
        if stage not in available:
            continue
        items = available[stage]
        if len(items) == 1:
            return items[0]["id"]
        return _target(stage, task, memo, letter, items)
    raise ValueError("Нет доступного шага демонстратора.")
