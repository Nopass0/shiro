"""Contextual option ranking for local office practice.

A learned reader over the shared input table scores a clause jointly for its
operation and its value. Numeric examples can be checked directly. No task
identifier, expected output, directory or access to a browser is needed.
"""

from __future__ import annotations

import json
import re
from collections import OrderedDict
from pathlib import Path

import numpy as np

from .ocr import session
from .work_meaning import (
    OPTIONS,
    WorkMeaning,
    _find,
    _rejected,
    _symbolic,
    clauses,
    normalized,
    signature,
)

LABELS = tuple(
    stage + "." + kind for stage, names in OPTIONS.items() for kind in names.split()
)
TOPICS = tuple(OPTIONS)
WIDTH = len(LABELS) + len(TOPICS) + 2

# Restricted to ordinary examples comparing counts, not actual currency parsing.
_CARDINAL = (
    "ноль нуль",
    "один одна одно",
    "два две пару пара",
    "три",
    "четыре",
    "пять",
    "шесть",
    "семь",
    "восемь",
    "девять",
    "десять десяток",
    "одиннадцать",
    "двенадцать",
    "тринадцать",
    "четырнадцать",
    "пятнадцать",
    "шестнадцать",
    "семнадцать",
    "восемнадцать",
    "девятнадцать",
    "двадцать",
)
_VALUES = {word: v for v, forms in enumerate(_CARDINAL) for word in forms.split()}
_VALUES.update({"тридцать": 30, "сорок": 40, "пятьдесят": 50, "сто": 100})
_DIGIT = re.compile(r"(?<![\d.])\d{1,7}(?:[,.]\d{1,2})?(?!\d)|[а-я]+")


def numbers(s):
    if re.search(r"\d{1,4}[./]\d{1,2}[./]\d{1,4}", s):
        return []
    result = []
    digits = []
    for item in _DIGIT.finditer(s):
        word = item.group()
        if word[0].isdigit():
            result.append(float(word.replace(",", ".")))
            digits.append(result[-1])
        elif word in _VALUES:
            result.append(_VALUES[word])
    return digits if len(digits) >= 3 else result


def _fields(s, a, b):
    left = _find(s, a)
    right = _find(s, b)
    if not (left and right):
        return None
    return left.start() < right.start()


def arithmetic(stage, s):
    """Compare operands of a worked example. Ambiguous examples cast no vote."""
    if stage in ("order", "group", "correction"):
        return None
    vals = numbers(s)
    if len(vals) == 3:
        a, b, c = vals
        if a == b or min(a, b) <= 0:
            return None
        if (
            stage == "revision"
            and _find(s, "дубл|запис|ревиз|редакци|копи|верси|экземпляр|номер")
            and c in (a, b)
        ):
            return "first" if c == min(a, b) else "last"
        if stage == "returns" and _find(
            s, "продал|реализац|верну|возврат|выруч|продаж|сдал"
        ):
            if c == abs(a - b) and c not in (a, b):
                return "net"
            if c in (a, b) and c != abs(a - b):
                return "sales" if c == max(a, b) else "refunds"
        if stage == "status":
            first_closed = _fields(
                s, "провел|проведен|проводк|заверш|закрыт", "провер|ожидан|очеред"
            )
            if first_closed is not None:
                if c == a + b:
                    return "both"
                if c in (a, b):
                    return "closed" if first_closed == (a == c) else "pending"
        if stage == "fx" and c in (a, b):
            first_contract = _fields(
                s, "договор|контракт|заключен|подпис|сделк", "счет|выставл|выписк"
            )
            if first_contract is not None:
                return "contract" if first_contract == (a == c) else "billing"
        if stage == "fee" and _find(s, "доставк|сбор|надбав|доплат|привоз|перевоз"):
            if abs((a + b) - c) < 0.001:
                return "once"
            if c == max(a, b):
                return "none"
        if stage == "offer" and c in (a, b):
            if c == max(a, b) and _find(s, "штук|остат|запас|хват|налич|на складе"):
                return "reserve"
            if _find(s, "завтра|скор|быстр|срок|дешев|раньш|цен") and _find(
                s, "выбор|приоритет|между|бер[еи]|возьм|выбер|нуж|предпоч"
            ):
                return "cheap" if c == min(a, b) else "fast"
        if (
            stage == "basis"
            and _find(s, "склад|запас|лежит|остат|налич")
            and _find(s, "штук|единиц|заяв|заказ|нехват|объем|тариф|плат")
        ):
            if _find(s, "формат|дней|по дат|цена сч"):
                return None
            if c == max(a, b):
                return "unit"
            if c == abs(a - b):
                return "stock"
        if (
            stage == "basis"
            and _find(
                s,
                "сут|дн|числ|дат|ноч|прибы|заезд|закрыт|день|тариф|предмет|календар|оплат",
            )
            and b > a
            and c in (b - a, b - a + 1)
        ):
            return "day" if c == b - a + 1 else "night"
    if (
        stage == "trigger"
        and len(vals) in (2, 4)
        and _find(
            s, "расхож|ошиб|спор|отклон|отмет|претенз|нужн|включ|вынес|отбор|превыш"
        )
    ):
        first_declared = _fields(
            s,
            "счет|заяв|запрос|претенз|исходн|выстав|требова|предъяв",
            "расчет|вычисл|должн|полага|насчита|посчита|рассчит",
        )
        if first_declared is not None and vals[0] != vals[1]:
            if len(vals) == 4:
                return "any" if vals[:2] == vals[:1:-1] else None
            return "excess" if first_declared == (vals[0] > vals[1]) else "short"
    return None


def _priority(s):
    # Separate the primary criterion from independent tie-breaking conditions.
    if not _find(
        s,
        "выбер|выбир|бери|предпоч|приоритет|побежд|важн|миним|максим|эконом|быстр|дешев|меньш|наибольш|раньш|лидер|лучше|кратч|перв|главн|скорост|короче",
    ):
        return None
    if _find(s, "обмен|курс|валют|сбор|по алфавит|закрыт|единиц\\w* измерен"):
        return None
    indicators = {
        "cheap": _find(
            s, "стоимост|цен|расцен|эконом|выгодн|дешев|деньг|бюджет|расход|рублев"
        ),
        "fast": _find(
            s,
            "быстр|срок|оператив|прибыт|ожидан|скорост|времен|раньш|сроч|момент|длительност",
        ),
        "reserve": _find(s, "склад|наличи|обеспеч|запас|остат|доступно|богат"),
    }
    valid = [(m.start(), k) for k, m in indicators.items() if m and not _rejected(s, m)]
    if not valid:
        return None
    if indicators["reserve"] and not _find(
        s,
        "максим|крупн|наибол|больш|высш|мног|больше|обеспеч|богат|лид|побогач|доступн",
    ):
        valid = [(pos, k) for pos, k in valid if k != "reserve"]
    if not valid:
        return None
    valid.sort()
    if len(valid) > 1:
        first, other = valid[:2]
        if _find(s[first[0] : other[0]], "втор|уступа|уступи|менее важ|после") or _find(
            s[: first[0]], "вторич|неваж|только при"
        ):
            return other[1]
        if _find(s[other[0] :], "важнее|приоритетнее|главнее") and not _find(
            s[: other[0]], "важнее|приоритетнее|главнее"
        ):
            return other[1]
    return valid[0][1]


def _secondary(stage, s):
    """Discard bookkeeping directions which do not specify a choice."""
    if stage in ("offer", "basis", "fx", "fee") and _find(
        s,
        "копеек|округл\\w* цен|арифмет|знак\\w* валют|неоднознач|валют\\w* символ|код\\w* валют|алфавит|без цен",
    ):
        return True
    if stage == "order":
        if _find(
            s, "лексикограф|приоритет|основн\\w* (?:значен|сорт|поряд|признак)"
        ) and _find(s, "номер|поле|запис"):
            return False
        return bool(
            _find(
                s,
                "ничь|при одинаков|при совпа|при равн|если равн|равн\\w* значен|при прочих|одинаков\\w* значен|равн\\w* по|вторичн|без цен|с равн",
            )
        )
    if stage == "offer" and re.match(
        r"^(?:далее|следом|затем|втор\w+|при равн|при одинаков|после этого|если \w+ совпада|из равн|между равн|из одинаков|при прочих|между одинаков|если одинаков)",
        s,
    ):
        return True
    if stage == "fee" and _find(s, "возврат|верну"):
        return True
    if stage == "basis" and _find(
        s, "предложен|поставщик|кандидат|доставк|дата счет|формат"
    ):
        return True
    if stage == "fx" and not _find(
        s,
        "валют|рубл|обмен|котировк|курс|счет|договор|подпис|конвер|платеж|расценк|ставк",
    ):
        return True
    return bool(
        stage == "status"
        and _find(s, "проведени")
        and not _find(s, "операц|запис|статус|строк|проверк")
    )


CUES = {
    "revision": "верси|редакц|дубл|повторя|идентификатор|ревизи|переизда|перевыпус|обновлени|экземпляр|совпадающ",
    "correction": "согласова|подтвер|утверд|утверж|подписи|визу|визы|одобр|поправ|правк|чернов|допуск",
    "returns": "реализац|продаж|выруч|продал|обратн|верну|возвращ|возврат|возмещ|оборот|продан|приход|противоположн\\w* знак|оба вида",
    "status": "статус|провел|проведен|проводи|проводк|проверяем|на проверк|ожидающ|состояни|отменен|аннулир|проверяю",
    "group": "филиал|заказчик|клиент|контрагент|подразделен|групп|артикул|покупател|продавц|поставщ|номенклат|разбивк",
    "order": "порядок|порядке|очередност|сортир|сортиров|отсортир|располож|упорядоч|впереди|сперва|прежде|хронолог|растущ|ниже всех|выше всех|перв\\w* строк|вверх|наверх|сверху|возраста|убыва|перед|начни|раньше|по номеру|первыми",
    "trigger": "превыс|превыш|перебор|недобор|сверх|расхож|спор|ошибк|погрешн|допуск|порог|разноглас|разниц|отклон|завыш|заниж|недооцен|претенз|излиш",
    "basis": "дневн|оплачиваем|исходн\\w* объем|период|вернул|времени|сутк|суток|количеств|штук|запрос|потребност|заказа|заявк|недоста|нехват|дефицит|аренд|ноч|начат|упаков|пачк|остаток|партии|короб",
    "fee": "сбор|надбав|доплат|транспорт|доставк|самовывоз|сопутствующ|перевоз|привоз|разов|плат[уаеы]\\b",
    "fx": "договор|сделк|счет|доллар|евро|обмен|конверт|паритет|соотношен|котировк|валют|курс|контракт|плате|выстав",
    "offer": "выбер|выбир|выбор|предпоч|предложени|наибольш|дешев|срок|быстр|скорост|привез|дороже|выгодн|скором|доставк|из поставщик|выгод|побеж|выигрыва|суток|времени|поставщик|запас",
}


def passages(body):
    """Read local clauses. Keep brief paragraphs when later phrases clarify the first."""
    units = []
    for paragraph in body.splitlines():
        pieces = clauses(paragraph)
        if not pieces:
            continue
        units.extend((s, False) for s in pieces)
        if 1 < len(pieces) <= 4:
            block = ". ".join(pieces)
            if len(block.split()) <= 46 and len(block) < 1100:
                units.append((block, True))
        if len(units) >= 56:
            break
    return units[:56]


def _constraint(stage, text):
    if (selected := arithmetic(stage, text)) is not None:
        return selected, 4.0
    if stage == "revision" and _find(text, CUES[stage]):
        direction = _symbolic(stage, text)
        if direction and _find(
            text,
            "миним|наименьш|максим|наибольш|наивыс|ранн|самая поздн|меньш|больш|ниже|выше",
        ):
            return next(iter(direction)), 1.4
    if stage == "trigger":
        for part in text.split(". "):
            relation = _symbolic(stage, part)
            if (
                relation
                and max(relation.values()) >= 1.0
                and _find(part, "заяв|исходн|счет|предъяв|выстав|требован|проси")
                and _find(part, "расчет|насчит|положен|вычисл|должн|рассчит")
                and not _find(part, "допуск|порог")
            ):
                return next(iter(relation)), 2.6
    if (
        stage == "order"
        and _find(text, "лексикограф|номерн|номер\\w* операц|по номер|нумерац")
        and _find(text, "приоритет|главн|перв|основ|порядок|нараст|возраста")
    ):
        return "number", 1.9
    if stage == "fx":
        bill = _find(text, "выписк|выпис[аы]|выставл|предъяв|счет|платежн")
        deal = _find(text, "подпис|договор|контракт|сделк|соглашен")
        if (
            bill
            and not deal
            and _find(
                text,
                "соотношен|валют|пересчет|кур[сз]|котировк|перевод|платеж|дата|дату|день|ставк",
            )
            and (
                _find(text, "пока|когда|не раньше|при\\b|момент")
                or not _rejected(text, bill)
            )
        ):
            return "billing", 1.8
        if (
            deal
            and not bill
            and _find(text, "курс|пересчет|валют|соотношен|обмен|котировк|заключ|рубл")
        ):
            if re.search(
                r"\bне\s+(?:год|подход|нуж|примен|действ|брать|использ|бери|учитыв|имеет)",
                text,
            ):
                return "billing", 1.0
            if not _rejected(text, deal):
                return "contract", 1.5
    if stage == "offer":
        if _find(text, "ранжир|сортир|убыв|возраста"):
            criteria = _symbolic(stage, text)
            if criteria:
                return next(iter(criteria)), 1.2
        if _find(
            text,
            "одинаков\\w* (?:скор|быстр|оператив)|равн\\w* (?:скор|быстр|оператив)",
        ) and _find(text, "эконом|дешев|цен|стоимост"):
            return "fast", 1.55
        if _find(
            text,
            "одинаков\\w* (?:скорост|срок|длительност)|равн\\w* (?:скорост|срок|длительност)",
        ) and _find(text, "эконом|дешев|цен|стоимост"):
            return "fast", 0.8
        if _find(
            text,
            "не оправд|не перепла|экономн|сэконом|не соглаш\\w* плат|на день быстр",
        ) and _find(text, "перепла|скорост|срок|цен|копейк|доставк"):
            return "cheap", 1.65
        if _find(text, "срок|скорост|раньш|быстр|суток|времени") and _find(
            text, "опозд|спеш|решающ|наименьш|минимальн\\w* числ|приоритет|срыв"
        ):
            return "fast", 1.6
        if _find(
            text, "внушительн|наибольш|побогач|можно дозаказ|максимальн"
        ) and _find(text, "запас|остат|налич|склад|доступн"):
            return "reserve", 1.6
        primary = re.split(
            r"[,.;]?\s+\b(?:далее|затем|дальше|если\s+равн\w*|при\s+(?:одинаков\w*|равн\w*|совпаден\w*))\b",
            text,
            1,
        )[0]
        result = _priority(primary)
        if result:
            return result, 1.0
    if stage == "correction":
        confirm = _find(text, "подтв|предварительн")
        final = _find(text, "утверд|утверж|финальн|окончательн")
        if confirm and _find(
            text, "недостат|не достат|не хват|мало|не име|силы не|ни\\b|не год"
        ):
            return "final", 1.5
        if confirm and _find(
            text,
            "оба|обе|достаточ|не теря|не потер|наряду|наравне|подходят|люб|также|равноцен|не исключ|равноправ|уже есть|не пропа|не теря|не отбра|даже если|пошли|заодно",
        ):
            return "approved", 1.8
        if (
            final
            and not _rejected(text, final)
            and _find(text, "строго|лишь|только|исключительн|ничего кроме|высш|наивыс")
        ):
            return "final", 1.2
    if stage == "status":
        if _find(
            text,
            "промежуточ|в промежутк|между|до проведени|еще не провели|не проведен|не завершил|не успе",
        ) and _find(text, "запис|проведе|заявк|операц|провер|проводк|состояни"):
            return "pending", 1.8
        if (
            _find(
                text,
                "сверш|состоявш|совершивш|полностью|уже прошедш|уже проведенн|успешн",
            )
            and _find(text, "проведен|проводк|провел|прошед")
            and not _find(text, "также|вместе|об[ае]|не только")
        ):
            return "closed", 1.35
        if _find(text, "стади|статус|состояни|аннулир|отмен") and _find(
            text, "независимо|степени|обе|обоих|всех|все\\b|действующ"
        ):
            return "both", 1.0
        if _find(
            text,
            "очередь|очереди|ждущ|ожидаю|ожидан|промежуточн|еще не прове|не успел|не законч",
        ):
            return "pending", 0.9
        if _find(
            text, "состоявш|сверш|совершив|прошедш|проведенн|успешн|завершенн"
        ) and not _find(text, "ожида|вместе"):
            return "closed", 0.9
    if stage == "basis":
        if _find(
            text,
            "переход|день заверш|день закрыт|день выезд|дат\\w* окончан|последн\\w* дат",
        ) and _find(
            text, "не брать|не выставл|не опла|не начисл|не входит|бесплат|без доплат"
        ):
            return "night", 1.9
        if (
            _find(text, "вычит|отним|отнять|уменьш")
            and _find(text, "запас|склад|остат|налич")
            and re.search(r"\bне\s+(?:надо|нужн|следу|стоит|вычита|учиты)", text)
            and not _find(text, "парт|пакет|короб|квот|блок|групп|пачк|тар[аыеу]\\b")
        ):
            return "unit", 1.15
        if _find(
            text,
            "за кажд\\w* \\d+|на каждые \\d+|кажд\\w* (?:полн|начат)|полная тари|число дол|тариф\\w* дол",
        ) and _find(text, "объем|единиц|тариф|дол[еи]|не вычита"):
            return "block", 1.7
        if (
            _find(text, "только|лишь|исключит")
            and _find(text, "единиц|часть|штук|заявк")
            and _find(text, "налич|остат|склад|запас")
            and not _find(text, "парт|пачк|короб|комплект|набор|упаков")
        ):
            return "stock", 1.45
        if _find(
            text,
            "полуинтервал|полуоткрыт|ночев|прожит\\w* ноч|прав\\w* границ|полноч|суток|разност\\w* дат",
        ):
            return "night", 1.45
        if (
            _find(text, "дат|сутк|дни|день|дневн")
            and _find(text, "счет|отсчет|оплат|тариф")
            and _find(text, "начал|заверш|закрыти|крайн|последн|окончан")
            and not _find(text, "без|не\\b|только|минус|вычет")
        ):
            return "day", 0.95
        if _find(
            text,
            "никак\\w* бесплатн|включительно|обеими дат|оба дня|включая последн|по день окончан",
        ):
            return "day", 1.1
        if _find(
            text,
            "парт|порци|дол[ияе]|тарифн\\w* интервал|упаков|блок|квот|фасов|комплект|короб|тар[аыеу]\\b|пачк|групп\\w* по",
        ):
            if _find(
                text,
                "без вычет|не вычит|независимо|целиком|на весь|всей заявк|пропуст|не учит|исходн\\w* объем|всего объем|на полн|не влия",
            ):
                return "block", 1.25
            if _find(
                text,
                "недоста|налич|нехват|таким образ|остатк|вычт|покры|пополн|докуп|склад|воспол|неудовлетвор",
            ):
                return "pack", 1.15
        if _find(text, "поштуч|объем|количеств|штук|единиц") and _find(
            text,
            "без измен|не вли|не учитыва|не вычита|без пересчет|без поправ|не надо вычит|не действ|один к одному|натуральн",
        ):
            return "unit", 1.4
        if _find(
            text,
            "единиц|штук|склад|количеств|издели|поштуч|налич|остат|оплат|объем|потребност|запас|заявк",
        ) and _find(
            text,
            "нехват|недостаю|дефицит|не покры|не смогл|чего нет|чего не|не хвата|непокры",
        ):
            return "stock", 1.1
    if stage == "order":
        if _find(
            text, "хронолог|календар|по дат|ранн\\w* дат|ранн\\w* начал|дат\\w* старта"
        ):
            return "date", 1.1
        if _find(
            text, "между|расхож|разошл|отклон|ошибк|модул|разниц|отличи|расстоян"
        ) and _find(text, CUES["order"]):
            return "error", 1.0
        if _find(
            text,
            "расчетн\\w* сумм|сумм\\w*\\s+(?:расчет|вычисл)|итогов\\w* стоимост|рассчитан|сумме|дороги|платеж",
        ) and _find(text, CUES["order"]):
            return "total", 1.05
    if stage == "fee":
        if _find(
            text,
            "нул\\w* плат|ноль|не влия|не действ|не участв|не примен|самовывоз|без надбав|своими силами|заберем сами|не добавля",
        ):
            return "none", 1.25
        if _find(text, "однократ|один раз|разов|одна плат|единораз|фиксир"):
            return "once", 1.25
    return None, 0.0


def _logp(x):
    x = x - x.max(axis=1, keepdims=True)
    return x - np.log(np.exp(x).sum(axis=1, keepdims=True))


def language_features(logits, stage, units):
    cols = [j for j, label in enumerate(LABELS) if label.startswith(stage + ".")]
    ops = [LABELS[j].split(".")[1] for j in cols]
    raw = logits[:, : len(LABELS) + 1]
    values = _logp(raw * 0.7)[:, cols]
    roles = _logp(logits[:, len(LABELS) + 1 :] * 0.5)[:, TOPICS.index(stage)]
    markers = []
    for text, joined in units:
        rules = _symbolic(stage, text)
        exact, weight = _constraint(stage, text)
        active = bool(_find(text, CUES[stage]))
        secondary = _secondary(stage, text)
        markers.append(
            [
                [
                    rules.get(k, 0.0),
                    weight if exact == k else 0.0,
                    float(active),
                    float(secondary),
                    float(joined),
                ]
                for k in ops
            ]
        )
    meta = np.array(markers, np.float32)
    score = np.stack([values, np.broadcast_to(roles[:, None], values.shape)], axis=-1)
    return np.concatenate((score, meta), axis=-1)


WEIGHTS = np.array([1.0, 0.5, 0.75, 2.1, 0.75, -2.5, 0.6], "f4")


def read_passages(meaning, reader, texts):
    """Bound padding costs, and never silently truncate the end of a paragraph."""
    out = np.zeros((len(texts), WIDTH), "f4")
    counts = np.zeros((len(texts), 1), "f4")
    ready = []
    pending = list(enumerate(texts))
    while pending:
        idx, line = pending.pop()
        ids = meaning.tokenize([line])[0]
        if ids.size >= 96 and len(line.split()) > 1:
            words = line.split()
            mid = len(words) // 2
            pending.extend([(idx, " ".join(words[:mid])), (idx, " ".join(words[mid:]))])
            continue
        ready.append((idx, ids))
    ready.sort(key=lambda pair: len(pair[1]))
    for begin in range(0, len(ready), 12):
        batch = ready[begin : begin + 12]
        tokens = np.zeros((len(batch), len(batch[-1][1])), dtype=np.int64)
        for row, (_, ids) in zip(tokens, batch, strict=True):
            row[: len(ids)] = ids
        x = meaning.table[tokens].astype("f4") * meaning.scale[tokens]
        result = reader.run(None, {"x": x, "mask": (tokens != 0).astype("f4")})[0]
        if result.shape != (len(batch), WIDTH) or not np.isfinite(result).all():
            raise ValueError("Не удалось прочитать условие операции.")
        for (index, ids), row in zip(batch, result, strict=True):
            out[index] += row * len(ids)
            counts[index] += len(ids)
    return out / np.maximum(counts, 1.0)


class WorkTransfer(WorkMeaning):
    """Rerank within a known operation only. WorkPolicy remains the reference guard."""

    def __init__(self, policy, path, meaning, *, priors=None):
        path = Path(path)
        prior_path = Path(priors) if priors else path.with_name("work_meaning.npz")
        super().__init__(policy, prior_path, meaning)
        self.reader = session(path, threads=1)
        meta = self.reader.get_modelmeta().custom_metadata_map
        if (
            meta.get("shiro_reader") != "1"
            or json.loads(meta.get("classes", "[]")) != list(LABELS)
            or json.loads(meta.get("topics", "[]")) != list(TOPICS)
            or [x.name for x in self.reader.get_inputs()] != ["x", "mask"]
            or self.reader.get_outputs()[0].shape[-1] != WIDTH
        ):
            raise ValueError("Несовместимая модель условий.")
        self._passages = OrderedDict()

    def reset(self):
        super().reset()
        self._passages.clear()

    def _reader_output(self, units):
        keys = [signature(s) for s, _ in units]
        new = {
            k: s
            for k, (s, _) in zip(keys, units, strict=True)
            if k not in self._passages
        }
        if new:
            values = read_passages(self.model, self.reader, list(new.values()))
            self._passages.update(zip(new, values, strict=True))
        out = np.stack([self._passages[key] for key in keys])
        while len(self._passages) > 192:
            self._passages.popitem(last=False)
        return out

    def _score(self, stage, body):
        if not isinstance(body, str) or len(body) > 6000:
            return None
        key = (self.parts, signature(body))
        if stage in self._last and self._last[stage][0] == key:
            return self._last[stage][1]
        units = passages(body)
        if not units:
            return None
        if self.parts == "full":
            matches = {
                self.anchors.get((stage, signature(normalized(s))))
                for s, j in units
                if not j
            }
            matches.discard(None)
            if len(matches) > 1:
                return None
            if len(matches) == 1:
                answer = ("familiar", next(iter(matches)))
                self._last[stage] = (key, answer)
                return answer
        if self.parts == "clauses":
            units = [u for u in units if not u[1]]
        output = self._reader_output(units)
        features = language_features(output, stage, units)
        # Conflicting worked examples or incompatible revision orders require
        # a human clarification instead of a decision based on menu position.
        if self.parts != "reader":
            unique = features[[not joined for _, joined in units], :, 3]
            threshold = 1.4 if stage == "revision" else 4.0
            if np.count_nonzero((unique >= threshold).any(axis=0)) > 1:
                return None
        if self.parts == "reader":
            scores = features[:, :, :2] @ WEIGHTS[:2]
        else:
            scores = features @ WEIGHTS
        best = scores.max(0)
        peak = best.max()
        relevant = features[:, :, 4].any() or features[:, :, 2:4].any()
        if not relevant and peak < -0.65 or peak < -1.85:
            answer = None
        else:
            options = OPTIONS[stage].split()
            # A softmax with a fixed scale is a ranking measure, not a statistical
            # guarantee that a long sequence of actions will pass verification.
            values = 10.0 + 2.0 * (best - peak)
            answer = ("semantic", dict(zip(options, values, strict=True)))
        self._last[stage] = (key, answer)
        return answer
