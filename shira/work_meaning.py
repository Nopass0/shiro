"""Semantic value disambiguation within a visible office operation.

The surrounding WorkPolicy still decides which application and operation to use.
This extension does not choose files, send a message, read a workspace or access
a solution. Only the current public request, contract and incoming letter enter
the language model. No user text, embedding or prediction is persisted.
"""

from __future__ import annotations

import hashlib
import re
import zlib
from collections import OrderedDict
from pathlib import Path

import numpy as np

from .semantic import Meaning

ROLE = {
    "revision": "letter",
    "correction": "letter",
    "basis": "document",
    "offer": "document",
    "fx": "document",
    "fee": "document",
    "status": "task",
    "returns": "task",
    "trigger": "task",
    "group": "task",
    "order": "task",
}
TOKEN = re.compile(r"[а-яa-z]+|\d+")
STOPS = {
    "в",
    "во",
    "на",
    "о",
    "к",
    "за",
    "по",
    "мне",
    "нас",
    "их",
    "у",
    "и",
    "или",
    "мы",
    "вы",
    "я",
    "ты",
    "бы",
    "для",
    "что",
    "как",
    "то",
    "когда",
    "из",
    "со",
    "с",
    "это",
    "все",
    "вот",
    "при",
}


def clauses(text):
    """Bounded input, sentence boundaries, no splitting decimal amounts or dates."""
    text = str(text)[:6000].casefold().replace("ё", "е")
    text = re.sub(r"\S{256,}", " ", text)
    text = re.sub(r"\b\S+@\S+|\b[a-z]{2,6}-\d{3,8}\b", " ", text)
    text = re.sub(r"«[^»\n]{0,120}\.(?:xlsx|csv|docx|html)»", " ", text)
    parts = []
    for phrase in re.split(r"[?!;\r\n]+|\.(?=\s|$)", text):
        cleaned = " ".join(phrase.split())
        if len(TOKEN.findall(cleaned)) < 2:
            continue
        words = cleaned.split()
        for i in range(0, len(words), 32):
            parts.append(" ".join(words[i : i + 36]))
            if len(parts) >= 48:
                return parts
    return parts


def normalized(text):
    return " ".join(re.sub(r"\d+", "0", text).split())


def signature(s):
    return int.from_bytes(
        hashlib.blake2b(s.encode("utf8"), digest_size=8).digest(), "little"
    )


def lexical(text):
    words = [w for w in TOKEN.findall(text) if w not in STOPS]
    terms = set()
    for i, w in enumerate(words):
        terms.add(w[:4])
        terms.add("=" + w[:7])
        if i:
            terms.add(words[i - 1][:4] + " " + w[:4])
    return sorted({zlib.crc32(t.encode("utf8")) for t in terms})


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-7)


def encode(model, texts):
    """Back off to smaller pieces if a tokenizer would clip a long clause."""
    out = np.zeros((len(texts), 312), np.float32)
    pending = [(i, v) for i, v in enumerate(texts)]
    while pending:
        batch, pending = pending[:24], pending[24:]
        ids = model.tokenize([v for _, v in batch])
        z = model.embed(ids)
        for (row, s), tokens, v in zip(batch, ids, z, strict=True):
            words = s.split()
            if (len(s) > 1500 or np.count_nonzero(tokens) >= 96) and len(words) > 1:
                midpoint = len(words) // 2
                pending.extend(
                    [
                        (row, " ".join(words[:midpoint])),
                        (row, " ".join(words[midpoint:])),
                    ]
                )
            else:
                out[row] += v * len(words)
    return unit(out)


# Clause-level semantic relations. No fixed office prompt or case identifier.
# These are features, not executable actions. Their weights are learned below.
def _find(text, roots):
    return re.search(r"\b(?:" + roots + r")\w*", text)


def _rejected(text, match):
    """A local negation scoped to one side of a conjunction or comma."""
    a = re.split(r"[,.!?;]|\b(?:но|зато|однако|а|и|либо|или)\b", text[: match.start()])[
        -1
    ]
    b = re.split(r"[,.!?;]|\b(?:но|зато|однако|а|и|либо|или)\b", text[match.end() :])[0]
    pre = " ".join(a.split()[-4:])
    if re.search(
        r"\bне\s+(?:потер|забуд|теря|отбрас|выки|огранич|завис|исключ|вычерк|перезапис|отказ|вычеркив)",
        pre,
    ):
        return False
    if re.search(
        r"\b(?:не|без|кроме|вместо|исключи(?:ть|те)?|исключа\w*|независимо|забуд\w*|откин\w*|убрат\w*|несмотря|убер\w*|вычерк\w*|отброс\w*|пропуст\w*|удал\w*|опуст\w*)\b",
        pre,
    ):
        return True
    post = " ".join(b.split()[:5])
    return bool(
        re.search(
            r"\b(?:за\s+скобк|откаж|исключа|исключи(?:ть|те)?\b|вычерк\w*|не\s+(?:нуж|треб|использ|вход|учит|бер|оплач|взим|примен|действ|надо|рассматри|интерес|показы|включ|хоч)|убер\w*|пропуст\w*|нельзя)",
            post,
        )
    )


def _pair(text, first, second, yes, no):
    a = _find(text, first)
    b = _find(text, second)
    if not a and not b:
        return {}
    positive = float(bool(a and not _rejected(text, a))) + float(
        bool(b and _rejected(text, b))
    )
    negative = float(bool(b and not _rejected(text, b))) + float(
        bool(a and _rejected(text, a))
    )
    if abs(positive - negative) < 0.5:
        return {}
    return {yes if positive > negative else no: 1.0}


def _comparison(s):
    """Interpret signed discrepancy as declared amount minus calculated amount."""
    if not _find(
        s,
        "ошиб|спор|претенз|расхож|разниц|отклон|расчет|вычисл|заявлен|сумм|недобор|переплат|заниж|завыш|допуск|порог|разрыв|разност|коридор",
    ):
        return {}
    if _find(
        s,
        "упорядоч|сортир|отсортир|вверху|наверх|порядок|очередност|ранжир|сначала|при вывод|располож|убыв|в начало|возрастан",
    ) or _find(s, "возвра|реализац|продаж|обратно|верну"):
        return {}
    plus = _find(s, "излиш|лишн|избыт|перебор|завыш|переплат|положит|плюс|вверх")
    minus = _find(s, "заниж|недо(?:оцен|бор|плат|начис)|недостач|отрицат|минус|вниз")
    if (
        _find(s, "обоих|обоим|обе|симметр|люб\\w* знак|люб\\w* сторон")
        or re.search(
            r"(?:без|независимо|неваж\w*)\s+(?:\w+\s+){0,2}(?:знак|направлен)", s
        )
        or re.search(r"знак\s+не\b", s)
    ):
        return {"any": 1.0}
    if _find(s, "выше") and _find(s, "ниже"):
        return {"any": 0.98}
    if plus and minus and re.search(r"\bминус\s+(?:вычисл|рассчит|расчет)", s):
        minus = None  # Formula names the operands, the sign is a separate condition.
    decl = _find(s, "заяв|исходн|выстав|предъяв|запросил|указан|потребов|прос[ия]")
    calc = _find(s, "расчет|насчит|положен|причита|вычисл|исчисл|калькуляц|рассчит")
    rel = _find(s, "больш|меньш|выш|ниж|недоста|превыш|превыс|перевеш|отста|не хват")
    if (
        decl
        and calc
        and not (plus or minus)
        and _find(s, "отмет|пример|выдел|отбер|возьм|покаж|включ|нужн")
    ):

        def nearby(subject):
            match = re.match(
                r"[^\d,;.!?]{0,12}(\d{1,8}(?:[.,]\d\d?)?)(?!\d)", s[subject.end() :]
            )
            return float(match[1].replace(",", ".")) if match else None

        asked, priced = nearby(decl), nearby(calc)
        if asked is not None and priced is not None and asked != priced:
            return {"excess" if asked > priced else "short": 0.97}
    if (
        decl
        and calc
        and rel
        and not (plus or minus)
        and (
            rel.start() < max(decl.start(), calc.start())
            or rel.start() - max(decl.end(), calc.end()) < 16
        )
    ):
        inc = rel.group().startswith(("больш", "выш", "превыш", "превыс", "перевеш"))
        if re.search(r"\bне\s+$", s[: rel.start()]):
            inc = not inc
        left = decl.start() < calc.start()
        return {"excess" if inc == left else "short": 1.0}
    if decl and not (plus or minus) and _find(s, "меньш|маленьк|слишком мал"):
        return {"short": 0.88}
    if decl and not (plus or minus) and _find(s, "больш|велика|велико|велики"):
        return {"excess": 0.88}
    if plus and minus and _rejected(s, plus) == _rejected(s, minus):
        return {"any": 1.0}
    if plus or minus:
        m = plus or minus
        return {"excess" if bool(plus) != _rejected(s, m) else "short": 0.92}
    if _find(s, "коридор|модул|абсолют|обеих|полны|люб"):
        return {"any": 0.52}
    return {}


def _basis(s):
    if _find(
        s,
        "валют|курс|ценник|знак|стоимост|скидк|сбор|выигрыва|предложен|поставк|доставк|выбер|лидер|наибольш|максимальн\\w* количеств",
    ):
        return {}
    if _find(s, "поставщик") and not _find(s, "нехват|дефиц|докуп|упаков"):
        return {}
    dates = _find(
        s, "дат|ноч|сут|дн|день|полноч|календар|ежеднев|посуточ|заезд|выезд|отъезд"
    )
    if dates and not _find(s, "курс|достав|поставщ|записан|формат|валют|падеж"):
        overnight = _find(s, "ноч|полноч|выезд|отъезд|ночев|полуинтервал|переход")
        inclusive = _find(
            s,
            "включ|об[аеи]|прибав|плюс|крайн|гранич|последн|конечн|заверш|окончан|закрыти|все дат|все дн|оплачиваем",
        )
        if overnight:
            if overnight.group().startswith(("выезд", "отъезд")):
                add = _find(s, "включ|тоже|также|оплачи|прибав|платн")
                if add and not _rejected(s, add) and not _rejected(s, overnight):
                    return {"day": 0.97}
            return {"night": 0.95}
        if _find(s, "разниц|разност|вычт|отним"):
            add = _find(s, "прибав|добав|плюс")
            return {"day" if add and not _rejected(s, add) else "night": 1.0}
        if inclusive:
            ruled_out = _rejected(s, inclusive) or re.search(
                r"\bне\s+(?:опла|тариф|включ|начис)", s
            )
            return {"night" if ruled_out else "day": 0.93}
    packs = _find(
        s,
        "упаков|комплект|короб|пач|парт|фасов|блок|квот|ступен|порци|кратност|тарифн\\w* интервал|отрез|групп",
    )
    need = _find(
        s, "дефиц|нехват|недоста|докуп|неудовлетв|добрат|недобор|не хват|снижа"
    )
    stock = _find(s, "запас|остат|наличи|склад|имеющ")
    if _find(s, "закрыт\\w* позиц|кандидат|выбира|предложен"):
        return {}
    if (
        stock
        and not need
        and _find(
            s,
            "вычет|вычт|вычита|отним|отня|разност|разниц|дефицит|закрыт|покро|часть|оставш|дополнительно",
        )
    ):
        neg = _find(s, "без (?:вычета|учета)|независ|не (?:вычит|отним|уменьш)")
        if not neg:
            need = stock
    if packs and not _rejected(s, packs):
        if need or (stock and _find(s, "вместе|покры|необходим|хватил|достаточн")):
            return {"pack": 1.0}
        return {"block": 0.88}
    if need:
        return {"stock": 0.9}
    if _find(
        s,
        "поштуч|кажд\\w* (?:заказанн\\w* )?единицу|единиц\\w* заявк|первоначальн\\w* объем",
    ) and not _find(s, "ноч|сутк|включит|выезд"):
        return {"unit": 0.88}
    if (
        _find(s, "поштуч|штук|количеств|исходн\\w* объем")
        and not dates
        and not _find(s, "сбор|выбир|знак|постав|курс|ставка")
    ):
        return {"unit": 0.73}
    return {}


def _returns(s):
    sale = _find(s, "продаж|продан|реализ|выруч|прям\\w* оборот|прям\\w* операц")
    ret = _find(s, "возвра|возмещ|верну|верн[еуа]|обратн|компенсац")
    if _find(
        s, "сальдо|взаимозач|нетто|чист\\w* оборот|за минус|после вычет"
    ) or re.search(r"\bоб[ае]\s+(?:вида|тип|поток|оборот)", s):
        return {"net": 1.0}
    if not sale and not ret:
        return {}
    if _find(s, "если|пример|допустим"):
        nums = [int(n) for n in re.findall(r"(?<!\d)\d{1,6}(?!\d)", s)]
        if len(nums) == 3 and nums[0] > nums[1] > 0:
            a, b, c = nums
            if c == a - b and b != c:
                return {"net": 1.0}
            if c in (a, b) and c != a - b:
                return {"sales" if c == a else "refunds": 1.0}
    if sale and ret and _find(s, "положит|плюс") and _find(s, "отрицат|минус"):
        return {"net": 0.95}
    if sale and ret and _find(s, "до корректировк"):
        return {"sales": 0.95}
    if sale and _rejected(s, sale) and not _find(s, "нетто|вычт"):
        return {"refunds": 0.95}
    if ret and (_rejected(s, ret) or re.search(r"\bдо\s+(?:\w+\s+)?возврат", s)):
        return {"sales": 0.95}
    if ret and _find(s, "отрицат|исключительн") and not _find(s, "вместе|обоих"):
        return {"refunds": 0.9}
    if ret and sale and not _find(s, "отдельн"):
        return {"net": 0.87}
    if ret and _find(
        s, "отдель|единств|отрицат|минус|лишь|одн|исключительн|только|расход"
    ):
        return {"refunds": 0.9}
    if sale:
        return {"sales": 0.62}
    return {}


def _symbolic(stage, s):
    if stage == "basis":
        return _basis(s)
    if stage == "returns":
        return _returns(s)
    if stage == "trigger":
        return _comparison(s)
    if stage == "revision":
        if not _find(
            s,
            "верси|редакц|экземпляр|ревизи|дубл|копи|повтор|номер|перевыпуск|обновлен|вариант",
        ):
            return {}
        nums = [int(n) for n in re.findall(r"(?<!\d)\d{1,3}(?!\d)", s)]
        if len(nums) == 3 and nums[0] != nums[1] and nums[2] in nums[:2]:
            return {"first" if nums[2] == min(nums) else "last": 1.0}
        sort = _find(s, "убыван|возрастан")
        top = _find(s, "перв|верх|последн|нижн")
        if sort and top:
            return {
                "first"
                if sort.group().startswith("возрастан")
                == top.group().startswith(("перв", "верх"))
                else "last": 0.95
            }
        if _find(s, "не перезапис|до остальн"):
            return {"first": 0.94}
        return _pair(
            s,
            "ранн|перв|исходн|наименьш|меньш|миним|изначал|старейш|маленьк|стар[аыу]",
            "поздн|позже|последн|свеж|обновлен|итогов|наибольш|больш|максим|нов[аоуые]|высш|наивыс|актуальн|финальн|старш",
            "first",
            "last",
        )
    if stage == "correction":
        if not _find(
            s,
            "утверд|утверж|согласован|подтверж|подтверд|виз[ауые]|категори|уровн|правк|заявк|поправк|согласующ",
        ):
            return {}
        if _find(s, "об[ае]\\b|обои|двух|люб|наравн|равноправ"):
            return {"approved": 1.0}
        a = _find(s, "подтверж|подтверд")
        b = _find(s, "утверж|утверд|окончательн|финаль|итогов")
        if a and _rejected(s, a):
            return {"final": 0.96}
        if a and b and _find(s, "или|либо|и\\b|наравне|равн"):
            return {"approved": 0.89}
        if a and _find(s, "не отбрасыв|не игнорир|достаточн"):
            return {"approved": 0.87}
        if b or _find(
            s, "высш|последн|только|лишь|исключительн|единств|наивыс|недостат|одн"
        ):
            return {"final": 0.94}
        return {}
    if stage == "status":
        if _find(s, "обратн\\w* проводк"):
            return {}
        # A noun for hosting an event is not an accounting status.
        if _find(s, "проведени") and not _find(
            s,
            "статус|провер|операц|запис|строк|фильтр|заказ|платеж|заявк|реестр|проводк",
        ):
            return {}
        closed = _find(s, "проведен|провел|проводк|провест|прошедш")
        pending = _find(s, "проверк|проверя|очеред|ожидан")
        cancelled = _find(s, "отмен|аннулир|неотмен|неаннулир")
        if _find(s, "статус") and _find(s, "оба|обе|дв[ауе]|люб|независим"):
            return {"both": 1.0}
        if cancelled and not closed and not pending:
            return {"both": 0.8}
        if (
            cancelled
            and _find(s, "отсутств|даже|включая|неотмен|неаннулир|всех|люб")
            and not closed
        ):
            return {"both": 0.94}
        if pending and _find(s, "независимо|вся активн|весь активн"):
            return {"both": 0.92}
        if closed and pending and _find(s, "сними|обе|оба|любо|включая|наравне"):
            return {"both": 0.95}
        if closed and pending and re.search(r"до\s+(?:их\s+)?проведени", s):
            return {"pending": 0.96}
        if (
            closed
            and _find(s, "не бери|не включ|исключ|откин|откаж|нельзя")
            and _find(s, "не получил|не прош|провер|откаж")
        ):
            return {"closed": 0.91}
        if closed and pending:
            if _rejected(s, pending) and not _rejected(s, closed):
                return {"closed": 0.95}
            if _rejected(s, closed) and not _rejected(s, pending):
                return {"pending": 0.95}
            return {"both": 0.93}
        if closed:
            if _find(s, "удалось|успешн"):
                return {"closed": 0.95}
            return {"pending" if _rejected(s, closed) else "closed": 0.95}
        if pending and _find(
            s,
            "жд|ожида|очеред|только|промеж|незаверш|состояни|наход|статус|отбор|пока|проход|все еще",
        ):
            return {"pending": 0.92}
        return {}
    if stage == "fx":
        if _find(s, "дни|обе дат|в счет\\b") or not _find(
            s,
            "курс|ставк|валют|перевод|конверт|котировк|рубл|дат|паритет|переоцен|обмен",
        ):
            return {}
        for pattern, label in [
            ("на дат\\w* заключ|по договор|оговорен|на момент подпис", "contract"),
            (
                "при предъявлен|при выставлен|в момент выставлен|на день выставлен",
                "billing",
            ),
        ]:
            where = _find(s, pattern)
            if where and not _rejected(s, where):
                return {label: 0.93}
        return _pair(
            s,
            "договор|контракт|подпис|соглашен|сделк",
            "счет|выписк|выставл|платежн",
            "contract",
            "billing",
        )
    if stage == "fee":
        if _find(
            s,
            "возврат|верну|обратн|заказыва|наибольш|максим|дни|день|дню|дат|ночи|одинаков",
        ) or not _find(
            s,
            "сбор|доставк|доплат|плат[ауые]\\b|надбавк|самовывоз|перевоз|отгруз|транспорт",
        ):
            return {}
        if (
            _find(
                s,
                "самовывоз|исключ|опуст|пропуст|пропуска|бесплат|освобожд|включен|нул(?!ев|я\\b)|забер|убер|удал|отсутств|закрыт",
            )
            or (
                not _find(s, "скидк")
                and re.search(
                    r"\bне\s+(?:нуж|включ|надо|бер|примен|прибав|действ|треб|взим|начис|участв|плат|предусмотрен)",
                    s,
                )
            )
            or re.search(r"\bбез\s+(?:\w+\s+)?(?:сбор|доплат|доставк)", s)
        ):
            return {"none": 0.95}
        if _find(
            s,
            "раз|один|одн[аоу]|един|надбав|прибав|взимает|добав|отдель|фиксир|начисл|сверх|приплюс|не забуд",
        ):
            return {"once": 0.95}
        return {}
    if stage == "offer":
        if _find(
            s,
            "курс|перевод\\w* иностран|вычет|закрыт\\w* позиц|упаков|блок|добав|скидк|интервал",
        ) or (_find(s, "сбор|валют") and not _find(s, "цен|выгодн|эконом|дешев")):
            return {}
        price = _find(s, "цен|расцен|дешев|стоимост|тариф|эконом|бюджет|выгодн")
        speed = _find(s, "быстр|раньш|оператив|сроч|срок|скорост|коротк|суток|ожидан")
        reserve = _find(s, "запас|наличи|остат|склад|доступн|останется|обеспечен")
        if (
            reserve
            and not _rejected(s, reserve)
            and _find(
                s,
                "больш|наибольш|крупн|максим|внушитель|приоритет|много|убыван|наиболее|лидер|глубина|полнее",
            )
        ):
            return {"reserve": 1.0}
        if not _find(
            s,
            "выбир|выбер|миним|меньш|наименьш|быстр|кратч|коротк|ниже|дешев|эконом|бюджет|ранжир|низк|приоритет|выигр|предпоч|скорост|раньш|сравн|достоин|перв|важн|сроч|поставщик|выгодн|сэконом",
        ):
            return {}
        if price and _rejected(s, price):
            price = None
        if speed and _rejected(s, speed):
            speed = None
        if price and speed:
            return {"cheap" if price.start() < speed.start() else "fast": 0.88}
        if speed:
            return {"fast": 0.86}
        if price:
            return {"cheap": 0.86}
        return {}
    if stage == "group":
        if not _find(
            s,
            "групп|сгрупп|разлож|сведи|кажд|укрупн|разбей|считаем|отдель|разрез|агрег|разбивк|свод|итог|вместе|раздел|отвед|распред|суммиру|в одну сумм|личн|индивид|пофилиал|поартикул|объедин",
        ):
            return {}
        concepts = {
            "sku": "артикул|поартикул|sku|номенклатур|товарн\\w* код|код\\w* (?:товар|позиц|продукц|издел)",
            "vendor": "поставщ|поставля|снабжа|продав|исполнител|предложен|размещаем",
            "branch": "филиал|подразделен|отделен",
            "client": "контрагент|заказчик|клиент|покупател",
        }
        fields = [
            (m.start(), k)
            for k, roots in concepts.items()
            if (m := _find(s, roots)) and not _rejected(s, m)
        ]
        if fields:
            return {min(fields)[1]: 1.0}
    if stage == "order":
        # A tie-break rule is subordinate to the primary ordering.
        s = re.split(
            r",\s*(?:а\s+|и\s+)?(?:при\s+(?:равенств|совпаден)|равн\w*\s+значен|если\s+\w+\s+равн)",
            s,
            maxsplit=1,
        )[0]
        if _find(
            s,
            "равенств|равн\\w* значен|при совпаден|ничь|совпали|спор|допуск|претензи|отдельн\\w* итог",
        ) or not _find(
            s,
            "сортир|отсортир|упоряд|поряд|последоват|сначал|наверх|растущ|убыв|возраст|хронолог|ранжир|верх|сверху|перв|перед|раньш|крупн|маленьк|вверху|движен|дорог|видеть|выстрой|располож|начни|нараста|дороже|листать|размест|в начало|при вывод|от больш|от меньш|от ранн|по календар|наименьш\\w* номер",
        ):
            return {}
        concepts = {
            "error": "ошиб|расхож|отклон|несовпад|модул|разниц|разрыв|расстоян|разност|разошл|от совпаден",
            "date": "дат|хронолог|календар|стар\\w* операц|давн\\w* операц|начал\\w* ран",
            "number": "номер|нумерац|идентификатор",
            "total": "сумм|итог|платеж|стоимост|дорог|дороже|расчет",
        }
        for k, roots in concepts.items():
            if (m := _find(s, roots)) and not _rejected(s, m):
                return {k: 0.87}
    return {}


def _features(texts, weights, model):
    indices = weights["terms"]
    n = len(texts)
    scores = np.zeros((n, len(weights["labels"])), np.float32)
    emb = encode(model, texts)
    dense = unit(emb - weights["center"]) @ weights["meaning"].astype(np.float32)
    for i, text in enumerate(texts):
        keys = np.asarray(lexical(text), np.uint32)
        pos = np.searchsorted(indices, keys).clip(max=len(indices) - 1)
        used = pos[indices[pos] == keys]
        if len(used):
            vals = weights["idf"][used].astype(np.float32)
            scores[i] = (
                vals @ weights["lexical"][used].astype(np.float32)
            ) / np.linalg.norm(vals)
    return dense, scores


OPTIONS = {
    "revision": "first last",
    "correction": "approved final",
    "status": "closed pending both",
    "returns": "net sales refunds",
    "basis": "unit stock pack day night block",
    "fx": "contract billing",
    "offer": "cheap fast reserve",
    "fee": "once none",
    "trigger": "any excess short",
    "group": "branch client vendor sku",
    "order": "date number total error",
}


def _load(path):
    """Reject mismatched heads before scoring any observation."""
    with np.load(path, allow_pickle=False) as f:
        w = dict(f)
    invalid = ValueError("Неверный набор весов смыслового ранжирования.")
    try:
        labels = {
            f"{stage}.{choice}"
            for stage, names in OPTIONS.items()
            for choice in names.split()
        }
        d, n, m = len(labels), w["terms"].size, w["known"].size
        shapes = {
            "version": (),
            "labels": (d,),
            "center": (312,),
            "meaning": (312, d),
            "lexical": (n, d),
            "idf": (n,),
            "terms": (n,),
            "known": (m,),
            "columns": (m,),
            "scale": (2,),
        }
        if (
            n < 1
            or set(w) != set(shapes)
            or any(w[k].shape != size for k, size in shapes.items())
        ):
            raise invalid
        if int(w["version"]) != 1 or set(w["labels"].tolist()) != labels:
            raise invalid
        if any(
            w[k].dtype.kind != "f" or not np.isfinite(w[k]).all()
            for k in ("center", "meaning", "lexical", "idf", "scale")
        ):
            raise invalid
        if (
            any(w[k].dtype.kind != "u" for k in ("terms", "known", "columns"))
            or (w["columns"] >= d).any()
        ):
            raise invalid
        if (
            not (w["terms"][1:] > w["terms"][:-1]).all()
            or (w["idf"] <= 0).any()
            or not ((w["scale"] > 0) & (w["scale"] <= 32)).all()
        ):
            raise invalid
    except (KeyError, TypeError, OverflowError) as e:
        raise invalid from e
    return w


class WorkMeaning:
    """Optional, deterministic value selector. The base policy controls stage order."""

    def __init__(self, policy, path, meaning):
        self.policy = policy
        self.w = _load(path)
        self.model = (
            Meaning(Path(meaning), threads=1)
            if isinstance(meaning, (Path, str))
            else meaning
        )
        self.labels = self.w["labels"].tolist()
        self.groups = {}
        for j, text in enumerate(self.labels):
            stage, kind = text.split(".")
            self.groups.setdefault(stage, {})[kind] = j
        self.anchors = {}
        for k, column in zip(self.w["known"], self.w["columns"], strict=True):
            category = self.labels[int(column)].split(".")[0]
            self.anchors[category, int(k)] = int(column)
        self._cache = OrderedDict()
        self._last = {}
        self.parts = "full"  # Alternative heads are only used in the evaluation script.

    def reset(self):
        self.policy.reset()
        self._cache.clear()
        self._last.clear()

    def _vectors(self, lines):
        missing = {signature(s): s for s in lines if signature(s) not in self._cache}
        if missing:
            x, y = _features(list(missing.values()), self.w, self.model)
            for key, a, b in zip(missing, x, y, strict=True):
                self._cache[key] = (a, b)
        out = [self._cache[signature(s)] for s in lines]
        while len(self._cache) > 128:
            self._cache.popitem(last=False)
        return np.stack([a for a, _ in out]), np.stack([b for _, b in out])

    def _score(self, stage, body):
        if not isinstance(body, str) or len(body) > 6000:
            return None
        key = (self.parts, signature(body))
        if stage in self._last and self._last[stage][0] == key:
            return self._last[stage][1]
        raw = clauses(body)
        if not raw:
            return None
        lines = [normalized(s) for s in raw]
        options = self.groups[stage]
        cols = list(options.values())
        if self.parts == "full":
            fixed = {self.anchors.get((stage, signature(text))) for text in lines}
            fixed.discard(None)
            if len(fixed) > 1:
                return None
            if len(fixed) == 1:
                answer = ("familiar", next(iter(fixed)))
                self._last[stage] = (key, answer)
                return answer
        alpha, beta = self.w["scale"]
        score = np.zeros((len(lines), len(cols)), np.float32)
        if self.parts != "analytic":
            dense, words = self._vectors(lines)
            combined = {"embedding": dense, "lexical": words}.get(self.parts)
            if combined is None:
                combined = dense + words
            score = alpha * combined[:, cols]
        if self.parts in ("full", "no-anchors", "analytic"):
            grammar = (_symbolic(stage, s) for s in raw)
            score += beta * np.asarray(
                [[e.get(k, 0) for k in options] for e in grammar], dtype=np.float32
            )
        values = score.max(0)
        answer = ("semantic", dict(zip(options, values, strict=True)))
        self._last[stage] = (key, answer)
        return answer

    def _adjust(self, obs, choices, logits):
        if not len(choices):
            return logits, None
        winner = choices[int(np.argmax(logits))]
        operation, stage, *_ = winner["id"].split(".")
        if operation != "sheet" or stage not in ROLE:
            return logits, None
        ids = [
            i
            for i, c in enumerate(choices)
            if c["id"].startswith("sheet." + stage + ".")
        ]
        if len(ids) < 2:
            return logits, None
        source = ROLE[stage]
        body = obs.get("task") if source == "task" else obs.get("facts", {}).get(source)
        result = self._score(stage, body)
        if (
            result
            and result[0] == "familiar"
            and winner["id"] == "sheet." + self.labels[result[1]]
        ):
            return logits, None
        out = np.asarray(logits, dtype=np.float32).copy()
        if not result:
            out[ids] = out.max()
            return out, ""
        if result[0] == "familiar":
            values = {self.labels[result[1]].split(".")[1]: 12.0}
        else:
            values = result[1]
        ranks = np.asarray(
            [values.get(choices[i]["id"].rsplit(".", 1)[-1], -12.0) for i in ids],
            np.float32,
        )
        peak = float(ranks.max())
        if peak < 1.0 or not np.isfinite(ranks).all() or (ranks == peak).sum() != 1:
            out[ids] = out.max()
            return out, ""
        # Keep the top logit unchanged. WorkPolicy applies a factor of .72.
        out[ids] = out.max() + np.clip((ranks - peak) / 0.72, -20, 0)
        return out, stage

    def rerank(self, obs, choices, logits, geo=None):
        return self._adjust(obs, choices, logits)[0]

    def scores(self, obs):
        base = self.policy.scores(obs)
        if base is None:
            return None
        choices, logits, geo = base
        return choices, self.rerank(obs, choices, logits, geo), geo

    def suggest(self, obs):
        if not obs.get("ok") or obs.get("status") != "active":
            return None
        base = self.policy.scores(obs)
        if not base:
            return None
        choices, original, _ = base
        logits, stage = self._adjust(obs, choices, original)
        if stage is None:
            return self.policy.suggest(obs)
        if not stage:
            return None
        best = int(logits.argmax())
        if not choices[best]["id"].startswith("sheet." + stage + "."):
            return None
        confidence = 1.0 / float(np.exp((logits - logits[best]) * 0.72).sum())
        source = {"task": "поручения", "letter": "письма", "document": "договора"}[
            ROLE[stage]
        ]
        return {
            "candidate": choices[best]["id"],
            "confidence": round(confidence, 6),
            "reason": "Вариант по смыслу " + source + ".",
        }
