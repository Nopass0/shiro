"""Seeded Russian reading practice with near-duplicate project reports and omitted fields.

All people, job numbers and events are fictitious. Template forms and entities
differ between splits. Deliberately reserve a second writing style for transfer.
"""

from __future__ import annotations

import random

from bench.span_data import Example, digest

FAMILIES = {
    "train": (
        "Озеро,Спутник,Алмаз,Весна,Июль,Яшма,Маяк,Облако,Ласточка,Арка,Мост,Линия,Парус,Град,Окно,Волна,Бук,Карат,Липа,Рубин,Зима,Юг,Стрела,Ладога",
        "Мария Сергеева,Иван Северин,Анна Куликова,Олег Хохлов,Татьяна Островская,Вероника Смолина,Зоя Левашова,Илья Фролов,Артём Соловьёв,Нина Андреева,Виктор Иванов,Антон Киреев,Инга Михайлова,Марат Громов,Елена Бажова,Роман Зотов",
        "зал Альфа,зал Бета,комната 404,кабинет 118,склад Юг,кабинет 701,аудитория 40,офис 18,площадка у вокзала,новый корпус,комната 58,первый этаж",
    ),
    "dev": (
        "Берег,Радуга,Пламя,Якорь,Лето,Свет,Март,Вишня",
        "Марина Серова,Юрий Селиванов,Алексей Баринов,Павел Сивцов,Влада Сурикова,Виталий Огарёв,Арина Волкова",
        "зал Салют,зал Эра,кабинет 473,аудитория 66,новый зал,офис 579,корпус три",
    ),
    "transfer": (
        "Почерк,Сапфир,Листопад,Гроза,Квартал,Клевер,Магнит,Ветер,Вектор,Пчела",
        "Софья Малова,Глеб Филин,Альберт Орлов,Дина Васильева,Пётр Мартынов,Юлия Блинова,Лев Жданов,Василиса Харина",
        "зал Камерный,комната 922,офис 423,конференц-зал,балкон на втором этаже,большая переговорная,кабинет 365",
    ),
}
DATES = ["января", "февраля", "марта", "апреля", "мая", "июня", "июля", "августа", "сентября", "октября", "ноября", "декабря"]

LABELS = {
    "owner": ("руководитель", "за проект отвечает", "ответственное лицо", "куратор"),
    "date": ("дата поставки", "доставим", "срок поставки", "день доставки"),
    "place": ("место встречи", "встреча", "собираемся здесь", "место проведения"),
    "time": ("время начала", "старт", "начинаем в", "начало встречи"),
    "budget": ("бюджет", "заложили", "лимит расходов", "плановая сумма"),
    "spent": (
        "потрачено",
        "фактические расходы",
        "всего израсходовали",
        "расходы по факту",
    ),
    "order": ("номер заказа", "заказ", "номер заявки", "заявка"),
    "units": (
        "количество коробок",
        "отгрузили коробок",
        "число коробок",
        "коробок всего",
    ),
}
QUESTIONS = {
    "owner": (
        "Кто отвечает за проект {p}?",
        "Кто руководит проектом {p}?",
        "Назови куратора для {p}.",
        "По {p} кто у нас ответственный?",
        "На ком ответственность за {p}?",
    ),
    "date": (
        "На какую дату назначена поставка для {p}?",
        "Когда доставка по проекту {p}?",
        "Какого числа доставят товар для {p}?",
        "Напомни день поставки по {p}.",
        "В какой день всё привезут для {p}?",
    ),
    "place": (
        "Где встреча по проекту {p}?",
        "В каком месте собираются по {p}?",
        "Где проходит встреча для {p}?",
        "Подскажи место встречи {p}.",
        "Куда идти на совещание по {p}?",
    ),
    "time": (
        "Во сколько начало для {p}?",
        "Когда начнётся встреча по проекту {p}?",
        "Во сколько начинается встреча {p}?",
        "На какое время запланирован старт {p}?",
        "Который час указан для начала совещания по {p}?",
    ),
    "budget": (
        "Какой бюджет у проекта {p}?",
        "Сколько заложили по {p}?",
        "Какой лимит расходов у {p}?",
        "Какая сумма запланирована для {p}?",
        "Сколько денег предусмотрели на {p} изначально?",
    ),
    "spent": (
        "Сколько потратили на {p}?",
        "Какие расходы по факту у {p}?",
        "Сколько денег уже израсходовано по проекту {p}?",
        "Укажи фактические траты для {p}.",
        "Во что на деле обошёлся проект {p}?",
    ),
    "order": (
        "Какой номер заказа для {p}?",
        "Назови номер заявки по {p}.",
        "Под каким номером заказ по {p}?",
        "Напомни номер заказа проекта {p}.",
        "Как обозначили заявку от {p}?",
    ),
    "units": (
        "Сколько коробок по проекту {p}?",
        "Какое количество коробок отгрузили для {p}?",
        "Сколько всего коробок у {p}?",
        "Назови число коробок для {p}.",
        "По {p} какой объём отгрузили в коробках?",
    ),
}
NEGATIVE = (
    "Какой адрес электронной почты у куратора {p}?",
    "Кто вёл протокол встречи по {p}?",
    "Какой вес одной коробки по {p}?",
    "Сколько вернули по заказу для {p}?",
    "Какой процент скидки у проекта {p}?",
    "Как добраться до места встречи {p}?",
    "Какой остаток на счёте после {p}?",
    "Сколько человек было на встрече по {p}?",
    "Кто заменяет руководителя {p} в отпуске?",
)


def generate(split, count, seed=None):
    index = list(FAMILIES).index(split)
    rng = random.Random([5193, 6022, 42487][index] if seed is None else seed)
    names, people, places = (s.split(",") for s in FAMILIES[split])
    examples = []
    seen = set()
    while len(examples) < count:
        i = len(examples)
        kind = rng.choice(tuple(QUESTIONS))
        n = rng.randint(2, 4)
        projects = rng.sample(names, n + 1)
        owners = rng.sample(people, n)
        meetings = rng.sample(places, n)
        bad = i % 5
        target = rng.randrange(n)
        name = f"«{projects[n if bad == 1 else target]}»"
        q = rng.choice(
            NEGATIVE[index * 3 : index * 3 + 3]
            if bad == 2
            else QUESTIONS[kind][:3]
            if not index
            else QUESTIONS[kind][index + 2 : index + 3]
        )
        question = q.format(p=name)
        base = rng.randrange(10100, 980000)
        doc = ""
        spans = []
        for j in range(n):
            archive = projects[j]
            price = base + 10 * j
            rows = {
                "date": f"{rng.randint(1, 28)} {rng.choice(DATES)}",
                "owner": owners[j],
                "place": meetings[j],
                "time": f"{rng.randint(8, 19):02}:{rng.choice([0, 10, 15, 20, 30, 40, 45, 50]):02}",
                "budget": f"{price:,} рублей".replace(",", " "),
                "spent": f"{price - rng.randrange(30, 2700):,} рублей".replace(
                    ",", " "
                ),
                "order": f"{base + j}",
                "units": str(rng.randint(14, 733)),
            }
            fields = rng.sample(list(rows), rng.randint(3, 6))
            if (j != target or bad != 0) and kind not in fields:
                fields[rng.randrange(len(fields))] = kind
            if j == target and bad == 0 and kind in fields:
                fields.remove(kind)
            for field in ("budget", "spent"):
                if (
                    kind in ("spent", "budget")
                    and field != kind
                    and field not in fields
                ):
                    fields.append(field)
            rng.shuffle(fields)
            sep = (
                rng.choice([". ", ", ", " — "])
                if index == 0
                else [". ", ", ", ". "][index]
            )
            header = (
                rng.choice(["Проект «{}». ", "По проекту «{}». ", "«{}». "])
                if index == 0
                else ["", "Проект «{}» за неделю. ", "Сводка по группе «{}». "][index]
            )
            doc += header.format(archive)
            for k, field in enumerate(fields):
                label = (
                    rng.choice(LABELS[field][:2])
                    if index == 0
                    else LABELS[field][index + 1]
                )
                if not k or sep == ". ":
                    label = label.capitalize()
                doc += label + rng.choice([" — ", ": ", " "])
                a = len(doc)
                doc += rows[field]
                if j == target and bad >= 3 and field == kind:
                    spans.append((a, len(doc)))
                doc += sep if k != len(fields) - 1 else ". "
        doc = doc.strip()
        identity = digest(question + "\n" + doc)
        if identity not in seen:
            seen.add(identity)
            examples.append(
                Example(
                    "work-" + split + "-" + str(i),
                    digest(doc),
                    question,
                    doc,
                    tuple(spans),
                )
            )
    return examples
