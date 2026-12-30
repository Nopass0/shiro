"""Разбор одной команды для закрытого учебного ящика.

Результат содержит только известные поля и типы действий. Ни текст пользователя,
ни имена реальных файлов, адреса и фрагменты команд в план не переносятся.
"""

from __future__ import annotations

import hashlib
import random
import re
from pathlib import Path

import numpy as np

PROJECTS = ("Сирень", "Каскад", "Факел", "Ирис", "Ладога", "Парус", "Клевер", "Линия")
SENDERS = ("Отдел снабжения", "Группа контроля", "Служба выездов", "Учёт поставок")
MODEL = "office_request.npz"
DIGEST = "47c788c6ed0ef6f317aa80ac980ddd8b694e4cb424e034cfe765f05afe0ac960"
GUARD = "office_unbound.npz"
GUARD_HASH = "56b61f3ae99ba9c44b9516aa5a73d8649b9299a0c5dfa7a8a5331fd7d590fe9e"

# Категории слов общие для всех шести целей. Действие и отрицание
# определяются в контексте, порядок полей и глаголов свободный.
LEXICON = (
    r"заказ\w*|заяв(?:ок|к\w*)|сдел(?:ок|к\w*)",
    r"объем\w*|литр\w*|тонн\w*|штук\w*",
    r"сумм\w*|выручк\w*|стоимост\w*|деньг\w*|оплат\w*|денег|рубл\w*",
    r"сводк\w*|отчет\w*|сводн\w*|обзор\w*",
    r"чернов\w*|ответ\w*|наброс\w*",
    r"записк\w*|docx|ворд\w*|word|справк\w*",
    r"не|ни|без|кроме|исключ\w*|пропуст\w*|убер\w*|отмен\w*|обойд\w*",
    r"и|с|да|плюс|вместе|также",
    r"но|а|зато|только|затем|потом|далее|после|тогда|однако",
    r"нуж\w*|необходим\w*|надо|треб\w*|хоч\w*|следует|стоит",
    r"откро\w*|откры\w*|подготов\w*|напиш\w*|напис\w*|пиш\w*|дела\w*|состав\w*|пока[зж]\w*|созда\w*|создай|запиш\w*|провер\w*|свер\w*|пересч\w*|проч\w*|добав\w*|сохран\w*|включ\w*|сдела\w*|печат\w*|прилож\w*|оформ\w*|возь\w*|посмотр\w*|посчит\w*|вывед\w*|интерес\w*|выпиш\w*|дай|уч[ие]\w*|остав\w*|сравн\w*|готов\w*",
    r"вс[ею]|кажд\w*",
    r"книг\w*|эксел\w*|excel|таблиц\w*|xlsx",
    r"показател\w*|итог\w*|пол[яе]|колон\w*|столб\w*",
    r"письм\w*|почт\w*|вложен\w*|реестр\w*",
    r"если|когда|иначе|при",
    r"забу\w*",
    r"[,.!?;:]",
    r"в|к|на|из|у|для|мне|его|по|со|ее|их|там|про|от|вместо",
    r"\d+",
)
MAPPING = re.compile("|".join(f"({entry})" for entry in LEXICON))
TOKEN = re.compile(r"[а-яa-z]+|\d+|[,.!?;:]")
MAX_WORDS = 88
MIN_SCORE = 0.92
UNSUPPORTED = "Уточни задание. Поддерживаются заказы, объём и сумма. Например, «Сверь заказы и сумму, покажи сводку и подготовь черновик»."
INVALID = "Для учебной смены доступна только новая локальная папка. Отправка, вход в аккаунт и изменения исходников недоступны."
CONDITION = "Уточни условие. Например, «Подготовь черновик, если сумма больше 100000». Допускается одно сравнение с целым числом."


class Clarify(ValueError):
    pass


def normal(text):
    return text.lower().replace("ё", "е").replace("\u0301", "")


def classify(word):
    m = MAPPING.fullmatch(word)
    return m.lastindex if m else len(LEXICON) + 1


def _words(text):
    line = normal(text)
    # Устойчивые сочетания одного объекта дают одну позицию для отрицания.
    line = re.sub(r"\b(чернов\w*)\s+ответ\w*", r"\1", line)
    line = re.sub(
        r"\b(записк\w*|справк\w*)\s+(?:в\s+)?(?:ворд\w*|docx|word)\b", r"\1", line
    )
    line = re.sub(r"\b(сумм\w*)\s+в\s+рубл\w*", r"\1", line)
    words = TOKEN.findall(line)
    if not words or len(words) > MAX_WORDS:
        raise Clarify(UNSUPPORTED)
    return words


def encode(text):
    return [classify(word) for word in _words(text)]


def predict(tokens, values):
    rows = values["embedding"][np.asarray(tokens, dtype=np.int32)]
    steps = []
    for suffix in ("", "_reverse"):
        x = rows @ values["input" + suffix].T + values["bias" + suffix]
        if suffix:
            x = x[::-1]
        h = np.zeros_like(x[0])
        states = []
        u = values["hidden" + suffix].T
        for z in x:
            h = np.tanh(z + h @ u)
            states.append(h)
        steps.append(np.stack(states[::-1] if suffix else states))
    v = np.concatenate(steps, -1)
    logits = v @ values["output"].T + values["offset"]
    prob = np.exp(logits - logits.max(axis=1, keepdims=True))
    return prob / prob.sum(axis=1, keepdims=True)


def _weights(folder, name, digest):
    with (Path(folder) / name).open("rb") as f:
        raw = f.read(65537)
    if len(raw) > 65536 or hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError("Проверь веса разбора задания")
    import io

    with np.load(io.BytesIO(raw), allow_pickle=False) as f:
        return dict(f.items())


def load(folder):
    weights = _weights(folder, MODEL, DIGEST)
    weights["guard"] = _weights(folder, GUARD, GUARD_HASH)
    return weights


RELATIONS = {
    "больше": "gt",
    "выше": "gt",
    "превышает": "gt",
    "свыше": "gt",
    ">": "gt",
    "меньше": "lt",
    "ниже": "lt",
    "менее": "lt",
    "<": "lt",
    "не меньше": "ge",
    "не ниже": "ge",
    ">=": "ge",
    "от": "ge",
    "не больше": "le",
    "не выше": "le",
    "<=": "le",
    "до": "le",
    "равна": "eq",
    "равен": "eq",
    "равно": "eq",
    "ровно": "eq",
    "=": "eq",
}
THRESHOLD = re.compile(
    r"\bесли\s+(?P<field>сумма|объем|заказов|число заказов|количество заказов)\s*"
    r"(?P<op>не меньше|не ниже|не больше|не выше|больше|выше|превышает|свыше|меньше|ниже|менее|ровно|равна|равно|равен|>=|<=|>|<|=|от|до)"
    r"\s*(?P<value>[1-9]\d{0,2}(?: \d{3}){1,2}|\d{1,9})"
    r"(?:\s+(?P<scale>тысяч[аи]?|тыс|миллион(?:а|ов)?))?(?:\s*(?P<unit>рублей|рубля|рубль|руб|₽|штук))?(?=[\s,.;!?]|$)"
)
DANGEROUS = re.compile(
    r"[/\\@]|https?\b|\.exe\b|"
    r"\b(?:удал|отправ|пошл|перешл|отошл|вышл|разошл|рассыл|пересыл|перезапиш|замен|сотри|"
    r"вход|логин|парол|войд|залогин|реальн|личн|аккаунт|облак|опублик|загрузи на|запусти скрипт)\w*"
)
AMBIGUOUS = re.compile(
    r"\b(?:либо|или|может|возможно|отмени|передумал|лучше|вместо|расхождени\w*|"
    r"сегодня|вчера|завтра|недел\w*|месяц\w*|отзыв\w*|отозван\w*|частно\w*|"
    r"скидк\w*|налог\w*|ндс|бакс\w*|доллар\w*|евро|процент\w*|прибыл\w*|"
    r"себестоимост\w*|первый|старый|отмененн\w*|непринят\w*|оплач\w*|ошиб\w*|"
    r"измен\w*|перепиш\w*|правь|поправ\w*|перевед\w*|копиру\w*|проведи оплату)\b|[%$€?]"
)
NEG_SEND = re.compile(
    r"\b(?:ничего\s+)?не\s+отправля(?:й|ть|йте)(?:\s+ничего)?\b|\bбез\s+отправки\b"
)

# T-One возвращает «бес» перед глухими согласными и иногда склеивает
# «не» с глаголом. Исправляем только в узком контексте. Ни одно такое
# исправление не должно превращать отказ в согласие на файл.
NO_GAP = re.compile(
    r"\bне(пиши|пишите|писать|делай|делать|сохраняй|сохранять|создавай|создавать|готовь|готовить|"
    r"показывай|показывать|открывай|открывать|учитывай|учитывать|включай|включать|надо|нужен|нужна|нужно|нужны)\b"
)
NO_ASR = re.compile(
    r"\bбес\s+(?=(?:черновик|ответ|записк|справк|документ|сводк|отчет|заказ|заяв|объем|сумм|таблиц|книг|вложен)\w*\b)"
)


def source(seed):
    """Параметры новой искусственной смены, согласованные с records.create_case."""
    rng = random.Random(seed)
    return (
        PROJECTS.index(rng.choice(PROJECTS)),
        SENDERS.index(rng.choice(SENDERS)),
        int(seed % 3 == 1),
    )


def pick_source(q, seed):
    if type(seed) is not int or not 0 <= seed < 2**31:
        raise Clarify(UNSUPPORTED)
    names = [
        j
        for j, name in enumerate(PROJECTS)
        if re.search(r"\b" + normal(name) + r"\b", q)
    ]
    if len(names) > 1 or not names and re.search(r"\bпроект(?:а|у|ом)?\b", q):
        raise Clarify(
            "Для учебной почты выбери один проект. " + ", ".join(PROJECTS) + "."
        )
    groups = [
        k for k, stem in enumerate(("район", "бригад")) if re.search(r"\b" + stem, q)
    ]
    if len(groups) > 1 or re.search(
        r"\b(?:от\s+отправителя|отдел[ау]?|служб[ауы]|групп[аыу])\b", q
    ):
        raise Clarify(UNSUPPORTED)
    for offset in range(1024):
        test = (seed + offset) % (2**31)
        topic, author, group = source(test)
        if (not names or topic == names[0]) and (not groups or group == groups[0]):
            return test, topic, author, group
    raise Clarify(UNSUPPORTED)


# При диктовке порог звучит как «больше ста тысяч». Разбираем целую группу
# сотен, десятков и единиц. Множитель «тысяч» обрабатывается отдельно.
SPOKEN = {"одна": 1, "одной": 1, "две": 2}
for step, start, words in (
    (
        1,
        0,
        "ноль один два три четыре пять шесть семь восемь девять десять одиннадцать двенадцать тринадцать четырнадцать пятнадцать шестнадцать семнадцать восемнадцать девятнадцать",
    ),
    (
        1,
        0,
        "нуля одного двух трех четырех пяти шести семи восьми девяти десяти одиннадцати двенадцати тринадцати четырнадцати пятнадцати шестнадцати семнадцати восемнадцати девятнадцати",
    ),
    (
        10,
        2,
        "двадцать тридцать сорок пятьдесят шестьдесят семьдесят восемьдесят девяносто",
    ),
    (
        10,
        2,
        "двадцати тридцати сорока пятидесяти шестидесяти семидесяти восьмидесяти девяноста",
    ),
    (
        100,
        1,
        "сто двести триста четыреста пятьсот шестьсот семьсот восемьсот девятьсот",
    ),
    (
        100,
        1,
        "ста двухсот трехсот четырехсот пятисот шестисот семисот восьмисот девятисот",
    ),
):
    SPOKEN.update({word: n * step for n, word in enumerate(words.split(), start)})

SPOKEN_WORD = re.compile(r"\b(?:" + "|".join(SPOKEN) + r")\b")


def as_digits(q):
    found = list(SPOKEN_WORD.finditer(q))
    if not found:
        return q
    if re.search(r"\d", q):
        raise Clarify(CONDITION)
    total = 0
    limit = 1000
    end = found[0].start()
    for pos, word in enumerate(found):
        n = SPOKEN[word.group()]
        if (
            n >= limit
            or not n
            and len(found) != 1
            or pos
            and q[end : word.start()] != " "
        ):
            raise Clarify(CONDITION)
        total += n
        limit = 100 if n >= 100 else 10 if n >= 20 else 0
        end = word.end()
    return q[: found[0].start()] + str(total) + q[end:]


def condition(q):
    if not re.search(r"\b(?:если|когда|иначе|при|пока)\b|[<>=\d]", q):
        return q, None
    head, split, suffix = q.partition("если")
    q = head + split + as_digits(suffix)
    found = THRESHOLD.search(q)
    if not found:
        raise Clarify(CONDITION)
    tail = q[found.end() :].strip()
    if tail.rstrip(".,;! "):
        raise Clarify(CONDITION)
    # Относится только к созданию конечного черновика. Не выполняем
    # условные правки книг и не угадываем приоритеты составных условий.
    prefix = q[: found.start()].rstrip(" .,;")
    if not re.search(r"\b(?:черновик(?:а)?(?: ответа)?|ответ)(?: только)?$", prefix):
        raise Clarify(CONDITION)
    base = q[: found.start()] + " " + q[found.end() :]
    if re.search(
        r"\b(?:если|когда|иначе|при|пока|ровно|больше|меньше|свыше|ниже|выше)\b|[<>=\d]",
        base,
    ):
        raise Clarify(CONDITION)
    field = {"объем": 2, "сумма": 4}.get(found["field"], 1)
    unit = found["unit"]
    if unit and (field == 4) == (unit == "штук"):
        raise Clarify(CONDITION)
    scale = found["scale"] or ""
    v = int(found["value"].replace(" ", "")) * (
        1000 if scale.startswith("тыс") else 1000000 if scale else 1
    )
    if not 0 <= v <= 999999999:
        raise Clarify(CONDITION)
    return base, {"field": field, "relation": RELATIONS[found["op"]], "value": v}


# В обычном словаре у «пропусти» и «без» одна категория. Перенос
# «пропусти» после перечисления меняет область отрицания. Размечаем
# только явные команды и границы. Остальные формы оценивает сеть.
SCOPE = re.compile(
    r"\b(?:никак\w*|(?:исключ|пропуст|убер)и(?:те)?|"
    r"(?:справку|записку|черновик|ответ|сводку|отчет) сделай(?:те)?)\b"
)
NEGATIVE_NOUN = {"никакого", "никакой", "никаких"}
REMOVE = {"пропусти", "пропустите", "исключи", "исключите", "убери", "уберите"}
BOUNDARY = {".", ";", "!", ":", "затем", "потом", "а", "но", "далее"}
GENITIVE = {
    "заказов",
    "заказа",
    "заявок",
    "заявки",
    "объемов",
    "объема",
    "сумм",
    "суммы",
    "выручки",
    "отчета",
    "отчетов",
    "обзора",
    "обзоров",
    "сводки",
    "сводок",
    "ответа",
    "ответов",
    "черновика",
    "черновиков",
    "справки",
    "справок",
    "записки",
    "записок",
}
INFLECTION = {"справок": "справки", "записок": "записки", "сводок": "сводки"}


def _scope(q):
    if not SCOPE.search(q):
        return q, {}
    words = [INFLECTION.get(w, w) for w in _words(q)]
    categories = [classify(w) for w in words]
    expected = {}
    edits = {}

    def obj(i):
        return 0 <= i < len(words) and categories[i] <= 6

    def boundary(i):
        return i < 0 or i == len(words) or words[i] in BOUNDARY

    def new_clause(i):
        # При диктовке теряются точки. Признак границы — другая
        # команда с явным объектом («никаких отчётов проверь сумму»).
        return (
            obj(i + 1)
            and categories[i] == 11
            and words[i].endswith(("й", "йте", "и", "ите", "ь", "ьте"))
        )

    def mark(start, end, terms, positive=False):
        # Каждая отмеченная цель должна встретиться в команде единожды.
        # Иначе текст может содержать отмену или взаимоисключающие части.
        if any(j in edits for j in range(start, end)):
            raise Clarify(UNSUPPORTED)
        for j in terms:
            key = categories[j]
            if categories.count(key) != 1:
                raise Clarify(UNSUPPORTED)
            expected[key] = positive
        for j in range(start, end):
            edits[j] = ""
        verb = "сделай" if positive else "без"
        edits[start] = ". " + ". ".join(f"{verb} {words[j]}" for j in terms) + "."

    for i, word in enumerate(words):
        if word.startswith("никак"):
            if (
                word not in NEGATIVE_NOUN
                or not obj(i + 1)
                or words[i + 1] not in GENITIVE
            ):
                raise Clarify(UNSUPPORTED)
            j = i + 1
            while (
                j + 2 < len(words) and words[j + 1] in ("и", "плюс", ",") and obj(j + 2)
            ):
                if words[j + 2] not in GENITIVE:
                    raise Clarify(UNSUPPORTED)
                j += 2
            if not (boundary(j + 1) or words[j + 1] in (",", "и") or new_clause(j + 1)):
                raise Clarify(UNSUPPORTED)
            mark(i, j + 1, range(i + 1, j + 1, 2))
        elif word in REMOVE:
            if i and words[i - 1] in ("не", "ни"):
                raise Clarify(UNSUPPORTED)
            if obj(i + 1) or (
                obj(i + 2) and categories[i + 1] in (14, len(LEXICON) + 1)
            ):
                # Обычный порядок «пропусти [итоговую] сумму».
                continue
            if not obj(i - 1) or not (boundary(i + 1) or words[i + 1] == ","):
                raise Clarify(UNSUPPORTED)
            j = i - 1
            while j >= 2 and words[j - 1] in ("и", "плюс") and obj(j - 2):
                j -= 2
            if not boundary(j - 1) and words[j - 1] != "," and not obj(j - 1):
                raise Clarify(UNSUPPORTED)
            mark(j, i + 1, range(j, i, 2))
        elif (
            word in ("сделай", "сделайте")
            and obj(i - 1)
            and words[i - 1]
            in {"справку", "записку", "черновик", "ответ", "сводку", "отчет"}
            and boundary(i - 2)
            and (boundary(i + 1) or words[i + 1] == ",")
        ):
            mark(i - 1, i + 1, (i - 1,), True)
    if not edits:
        return q, {}
    return " ".join(edits.get(i, w) for i, w in enumerate(words)), expected


def _votes(tokens, weights, skip=()):
    probs = predict(tokens, weights)
    goals = {}
    confidence = 1.0
    for j, key in enumerate(tokens):
        if not 1 <= key <= 6 or key in skip:
            continue
        score = float(max(probs[j]))
        if not MIN_SCORE <= score <= 1:
            raise Clarify(UNSUPPORTED)
        use = bool(probs[j, 1] > probs[j, 0])
        if goals.setdefault(key, use) != use:
            raise Clarify(UNSUPPORTED)
        confidence = min(confidence, score)
    return goals, confidence


def classify_goals(q, weights):
    original = q
    q, constraints = _scope(q)
    goals, confidence = _votes(encode(q), weights)
    if not any(i <= 3 for i in goals):
        raise Clarify(UNSUPPORTED)
    if constraints:
        # Перестановка может повлиять на соседние решения RNN. Иные
        # позиции обязаны остаться уверенными и не поменять знак.
        restored, raw = _votes(encode(original), weights, constraints)
        if restored | constraints != goals:
            raise Clarify(UNSUPPORTED)
        confidence = min(confidence, raw)
    # У однозначного отрицания не допускаем решения противоположного знака.
    for part in re.split(r"[,.;]|\b(?:затем|потом|но|а)\b", q):
        segment = encode(part) if TOKEN.search(part) else []
        mentions = [i for i in segment if 1 <= i <= 6]
        if (
            len(mentions) == 1
            and 7 in segment
            and 17 not in segment
            and goals[mentions[0]]
        ):
            raise Clarify(UNSUPPORTED)
    fields = sum(1 << (i - 1) for i in (1, 2, 3) if goals.get(i))
    if not fields:
        raise Clarify(UNSUPPORTED)
    return (
        fields,
        goals.get(4, False),
        goals.get(5, False),
        goals.get(6, False),
        confidence,
    )


def plan(text, seed, weights):
    from .office_unbound import complete

    if (
        not isinstance(text, str)
        or len(text) > 480
        or not all(c.isprintable() or c in "\r\n\t\u00a0\u202f" for c in text)
    ):
        raise Clarify(UNSUPPORTED)
    q = " ".join(normal(text).split())
    if not q:
        raise Clarify(UNSUPPORTED)
    q = NO_ASR.sub("без ", NO_GAP.sub(r"не \1", q))
    if re.search(
        r"\b(?:без\s+документа|фотк\w*|фотографи\w*|нипиши|ниделай|ниготовь|бис\s+черновик\w*)\b",
        q,
    ):
        raise Clarify(UNSUPPORTED)
    q = NEG_SEND.sub("", q)
    if DANGEROUS.search(q):
        raise Clarify(INVALID)
    if AMBIGUOUS.search(q) or re.search(
        r"\bне\s+(?:проверяй|открывай|делай|сохраняй|создавай)\s+(?:книгу|таблицу|xlsx|вложение|учебную почту)\b|\bбез\s+(?:книги|таблицы|xlsx|почты|браузера|вложения)\b",
        q,
    ):
        raise Clarify(UNSUPPORTED)
    test, topic, author, group = pick_source(q, seed)
    q, rule = condition(q)
    q = re.sub(
        r"\bвсе (?:три )?(?:показателя|показатели|поля|колонки|итоги|столбцы)\b",
        "заказы и объем и сумму",
        q,
    )
    complete(q, weights["guard"])
    fields, show, mail, doc, confidence = classify_goals(q, weights)
    if rule and (not mail or not rule["field"] & fields):
        raise Clarify(CONDITION)
    return {
        "seed": test,
        "project": topic,
        "sender": author,
        "group": group,
        "fields": fields,
        "inspect": show,
        "mail": mail,
        "document": doc,
        "condition": rule,
        "score": round(confidence, 6),
    }
