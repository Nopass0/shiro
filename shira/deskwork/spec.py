"""Public Russian briefs. No ledger, expected amounts, answer key or planner here."""

from __future__ import annotations

import random
from dataclasses import dataclass
from datetime import date, timedelta


@dataclass(frozen=True)
class Scenario:
    id: str
    title: str
    domain: str
    description: str
    units: str
    products: str


SCENARIOS = (
    Scenario(
        "books",
        "Возвраты книжной ярмарки",
        "Книготорговля",
        "Проверьте расчёты с издателями после закрытия ярмарки.",
        "unit",
        "Альманах|Атлас|Каталог|Сборник|Путеводитель",
    ),
    Scenario(
        "studio",
        "Расходы студии печати",
        "Полиграфия",
        "Сверьте счета за тиражи с согласованными ценами типографий.",
        "unit",
        "Афиша|Листовка|Буклет|Брошюра|Плакат",
    ),
    Scenario(
        "repair",
        "Сверка сервисных заявок",
        "Ремонт",
        "Найдите расхождения в актах мастерских за выездное обслуживание.",
        "unit",
        "Диагностика|Настройка|Монтаж|Осмотр|Калибровка",
    ),
    Scenario(
        "kits",
        "Наборы для лабораторий",
        "Образование",
        "Проверьте расчёт комплектов для школьных мастерских.",
        "unit",
        "Линейка|Мольберт|Шаблон|Фартук|Палитра",
    ),
    Scenario(
        "coffee",
        "Пополнение кофеен",
        "Общественное питание",
        "Рассчитайте, сколько расходных материалов надо докупить с учётом запасов.",
        "stock",
        "Чашка|Сахарница|Фильтр|Салфетка|Поднос",
    ),
    Scenario(
        "library",
        "Недостающие пособия",
        "Библиотеки",
        "Сопоставьте заявки филиалов с остатками пособий в фонде.",
        "stock",
        "Учебник|Хрестоматия|Словарь|Атлас|Задачник",
    ),
    Scenario(
        "tools",
        "Оснащение мастерских",
        "Производство",
        "Вычислите дефицит инструмента по заявкам цехов.",
        "stock",
        "Кисть|Шпатель|Отвёртка|Рулетка|Струбцина",
    ),
    Scenario(
        "sports",
        "Инвентарь секций",
        "Спорт",
        "Сверьте сметы секций с ценой фактически недостающего инвентаря.",
        "stock",
        "Мяч|Скакалка|Коврик|Обруч|Конус",
    ),
    Scenario(
        "nursery",
        "Поставка для питомника",
        "Садоводство",
        "Проверьте закупку рассады полными кассетами за вычетом остатков.",
        "pack",
        "Астра|Фиалка|Барбарис|Клён|Лаванда",
    ),
    Scenario(
        "ceramic",
        "Упаковки облицовки",
        "Строительство",
        "Проверьте закупку отделочных материалов целыми коробами.",
        "pack",
        "Бордюр|Плитка|Мозаика|Вставка|Панель",
    ),
    Scenario(
        "parts",
        "Крепёж для сборки",
        "Комплектующие",
        "Уточните потребность в коробках крепежа после инвентаризации.",
        "pack",
        "Шайба|Зажим|Гайка|Втулка|Штифт",
    ),
    Scenario(
        "atelier",
        "Фурнитура ателье",
        "Текстиль",
        "Пересчитайте недостающую фурнитуру в закрытые пачки.",
        "pack",
        "Пуговица|Кнопка|Пряжка|Крючок|Кольцо",
    ),
    Scenario(
        "festival",
        "Аренда на фестивале",
        "События",
        "Проверьте смету аренды оборудования на все дни фестиваля.",
        "day",
        "Стойка|Экран|Прожектор|Пульт|Микрофон",
    ),
    Scenario(
        "expo",
        "Монтаж выставки",
        "Выставки",
        "Сверьте начисления за размещение стендов по календарю.",
        "day",
        "Стенд|Витрина|Панно|Тумба|Подиум",
    ),
    Scenario(
        "park",
        "Прокат в парке",
        "Отдых",
        "Проверьте стоимость проката в каждом пункте парка.",
        "day",
        "Велосипед|Самокат|Шлем|Рюкзак|Кресло",
    ),
    Scenario(
        "course",
        "Учебные места",
        "Курсы",
        "Сверьте стоимость аренды мест на период проведения курсов.",
        "day",
        "Кабинет|Стол|Модуль|Мольберт|Планшет",
    ),
    Scenario(
        "hotel",
        "Размещение на форуме",
        "Гостиницы",
        "Сопоставьте счета делегатов с числом оплачиваемых ночей.",
        "night",
        "Номер|Апартаменты|Студия|Люкс|Комната",
    ),
    Scenario(
        "camp",
        "Летние смены",
        "Лагеря",
        "Проверьте ночёвки групп по датам заездов и отъездов.",
        "night",
        "Домик|Коттедж|Секция|Корпус|Палатка",
    ),
    Scenario(
        "storage",
        "Складское хранение",
        "Логистика",
        "Рассчитайте ночное хранение грузов до дня выдачи.",
        "night",
        "Ячейка|Палета|Стеллаж|Контейнер|Отсек",
    ),
    Scenario(
        "marina",
        "Стоянка в гавани",
        "Туризм",
        "Проверьте плату за ночную стоянку без дня выхода.",
        "night",
        "Причал|Бокс|Пирс|Секция|Эллинг",
    ),
    Scenario(
        "parcels",
        "Отправления филиалов",
        "Доставка",
        "Сверьте тариф за каждую начатую весовую ступень посылок.",
        "block",
        "Короб|Пакет|Палета|Тубус|Контейнер",
    ),
    Scenario(
        "archive",
        "Оцифровка архива",
        "Архивы",
        "Пересчитайте плату по начатым блокам страниц.",
        "block",
        "Дело|Папка|Альбом|Журнал|План",
    ),
    Scenario(
        "tickets",
        "Квоты площадок",
        "Театры",
        "Проверьте стоимость брони мест по начатым блокам билетов.",
        "block",
        "Партер|Ложа|Балкон|Ярус|Бельэтаж",
    ),
    Scenario(
        "recycle",
        "Сбор вторсырья",
        "Переработка",
        "Уточните стоимость вывоза по начатым партиям материала.",
        "block",
        "Бумага|Стекло|Картон|Текстиль|Пластик",
    ),
)


def scenarios():
    return [
        {k: getattr(s, k) for k in ("id", "title", "description", "domain")}
        for s in SCENARIOS
    ]


def select(scenario):
    if type(scenario) is int and 0 <= scenario < len(SCENARIOS):
        return SCENARIOS[scenario]
    if isinstance(scenario, str):
        for s in SCENARIOS:
            if s.id == scenario:
                return s
    raise ValueError("Неизвестный учебный сценарий.")


LEDGER_CSV = "База/Операции.csv"
LEDGER_BOOK = "База/Реестр.xlsx"
BRIEF = "Задание.txt"
INDEX = "Сайт/index.html"
OUT = {
    "csv": "Результат/Расхождения.csv",
    "book": "Результат/Сверка.xlsx",
    "document": "Результат/Записка.docx",
    "proof": "Результат/Источники.html",
    "draft": "Черновики/Ответ.eml",
}
PACKAGES = {
    "audit": ("book", "csv"),
    "memo": ("book", "document"),
    "detail": ("document", "csv"),
    "full": ("book", "document", "csv"),
}
BRANCHES = ("Озерная", "Лучистая", "Северная", "Лесная", "Маячная", "Горная")
SUPPLIERS = ("Лента-Учебная", "Парус-Учебный", "Вектор-Учебный")
FROM = "operator@shiro.example.invalid"


def names(bundle):
    return " и ".join("«" + OUT[k].split("/")[-1] + "»" for k in PACKAGES[bundle])


def money(kop):
    whole = f"{abs(kop) // 100:,}".replace(",", " ")
    return ("−" if kop < 0 else "") + f"{whole},{abs(kop) % 100:02}"


@dataclass(frozen=True)
class Brief:
    scenario: Scenario
    seed: int
    rows: int
    code: str
    start: date
    end: date
    rates: dict
    policy: dict
    block: int
    tolerance: int
    docs: tuple
    subjects: tuple
    catalogs: tuple
    addresses: tuple
    corrections: tuple
    task: str
    memo: str
    letter: str
    wording: int = 0

    @property
    def work(self):
        return "Работа/Правки." + self.corrections[0].rsplit(".", 1)[-1]

    @property
    def mail_files(self):
        return tuple(f"Почта/Письмо-{i + 1}.eml" for i in range(len(self.subjects)))

    @property
    def period(self):
        return f"{self.start:%d.%m.%Y} — {self.end:%d.%m.%Y}"

    @property
    def topic(self):
        return f"Сверка {self.code} · {self.scenario.title}"

    @property
    def title(self):
        return f"{self.scenario.title} · {self.code}"


def make_brief(scenario=0, seed=1, rows=240, *, wording=0):
    s = select(scenario)
    if type(wording) is not int or wording not in (0, 1, 2, 3):
        raise ValueError("Укажите вариант формулировки от 0 до 3.")
    if type(seed) is not int or not 0 <= seed <= 2147483647:
        raise ValueError("Начальное число должно быть целым в диапазоне 0…2147483647.")
    if type(rows) is not int or not 24 <= rows <= 2000:
        raise ValueError("Выберите от 24 до 2000 операций.")
    r = random.Random(f"desk-1/{s.id}/{seed}")
    pick = r.choice
    start = date(pick((2024, 2025, 2026)), r.randint(1, 12), 1)
    end = (start.replace(day=28) + timedelta(days=5)).replace(day=1) - timedelta(days=1)
    block = pick((4, 5, 6, 8, 10, 12))
    tolerance = pick((50, 100, 250, 500, 1000))
    code = f"{s.id[:3].upper()}-{r.randint(1000, 9999)}"
    handle = r.randint(31, 78)
    docs = tuple(f"Условия/Договор {handle + i}.docx" for i in range(2))
    subjects = tuple(
        f"{code} · {x}" for x in ("Итог филиала", "Вторая сверка", "Поправки отдела")
    )
    catalogs = tuple(
        f"Выпуск {handle + i} · {x}"
        for i, x in enumerate(("Прямой", "Сводный", "Региональный"))
    )
    addresses = tuple(
        f"{a}-{code.lower()}@case.example.invalid"
        for a in ("control", "orders", "office")
    )
    ext = pick(("csv", "xlsx"))
    amendments = (f"Версия-{handle}.{ext}", f"Версия-{handle + 1}.{ext}")
    policy = {
        "doc": str(r.randrange(len(docs))),
        "read": str(r.randrange(len(subjects))),
        "extract": str(r.randrange(len(amendments))),
        "catalog": str(r.randrange(len(catalogs))),
        "receiver": str(r.randrange(len(addresses))),
        "package": pick(tuple(PACKAGES)),
        "revision": pick(("first", "last")),
        "correction": pick(("approved", "final")),
        "status": pick(("closed", "pending", "both")),
        "returns": pick(("net", "sales", "refunds")),
        "basis": s.units,
        "fx": pick(("contract", "billing")),
        "offer": pick(("cheap", "fast", "reserve")),
        "fee": pick(("once", "none")),
        "trigger": pick(("any", "excess", "short")),
        "group": pick(("client", "branch", "vendor", "sku")),
        "order": pick(("date", "total", "error", "number")),
    }
    p = policy
    usd = r.randint(7850, 9650)
    rates = {
        "contract": {"RUB": 100, "USD": usd, "EUR": usd + r.randint(480, 1050)},
        "billing": {
            "RUB": 100,
            "USD": usd + r.randint(65, 180),
            "EUR": usd + r.randint(1220, 1490),
        },
    }
    status = {
        "closed": "Только проведённые операции.",
        "pending": "Только операции на проверке.",
        "both": "И проведённые, и находящиеся на проверке.",
    }[p["status"]]
    returns = {
        "net": "Включите продажи и вычтите возвраты.",
        "sales": "Оставьте только продажи без возвратов.",
        "refunds": "Покажите только возвраты со знаком минус.",
    }[p["returns"]]
    revision = {
        "first": "Для повторяющихся номеров нужна самая ранняя версия.",
        "last": "Для повторяющихся номеров нужна самая поздняя версия.",
    }[p["revision"]]
    correction = {
        "approved": "Из двух типов согласования примите оба, «Подтверждено» и «Утверждено».",
        "final": "Проводите исключительно изменения с пометкой «Утверждено».",
    }[p["correction"]]
    trigger = {
        "any": "помещайте отклонения в обе стороны",
        "excess": "укажите только завышения заявленной суммы",
        "short": "укажите только занижения заявленной суммы",
    }[p["trigger"]]
    grouping = {
        "branch": "по филиалам",
        "client": "по контрагентам",
        "vendor": "по поставщикам",
        "sku": "по артикулам",
    }[p["group"]]
    order = {
        "date": "по дате от ранней к поздней",
        "total": "по расчётной сумме от большей к меньшей",
        "number": "по номеру от меньшего к большему",
        "error": "по модулю отклонения от большего к меньшему",
    }[p["order"]]
    refs = [
        f"Используйте документ «{docs[int(p['doc'])].split('/')[-1]}».",
        f"Возьмите письмо «{subjects[int(p['read'])]}».",
        f"На стартовой странице откройте «{catalogs[int(p['catalog'])]}». Проверьте обе страницы с ценами.",
        "Объедините «Операции.csv» и все строки книги «Реестр.xlsx».",
    ]
    r.shuffle(refs)
    brief = "\n".join(
        [
            f"{s.description} Дело {code}.",
            f"Учитывайте даты начала с {start:%d.%m.%Y} по {end:%d.%m.%Y} включительно. {status} {returns}",
            " ".join(refs),
            f"После исправлений сводите результаты {grouping}. Упорядочьте реестр {order}. При равенстве сортируйте по номеру, без цены ставьте в конец.",
            f"В файл расхождений {trigger} строго больше {money(tolerance)} ₽ по модулю. Операции без допустимого предложения показывайте там всегда.",
            "Сохраните книгу с реестром и сводкой, CSV расхождений, записку DOCX и HTML со ссылками на использованные цены. Сделайте черновик с адресатом и вложениями из письма. Ничего не отправляйте.",
        ]
    )
    basis = {
        "unit": "Расчётные единицы равны количеству из операции.",
        "stock": "Оплате подлежит только нехватка в штуках. Вычтите остаток из количества, минимум ноль.",
        "pack": f"Недостачу после вычета остатка округлите вверх до целого числа упаковок по {block} штук. Минимум ноль. В каталоге цена упаковки.",
        "day": "Умножьте количество на число календарных дней. Оба дня включаются.",
        "night": "Умножьте количество на число ночей. Последняя дата не оплачивается.",
        "block": f"Берите число начатых блоков по {block} единиц. Остаток склада не влияет на цену.",
    }[p["basis"]]
    fx = {
        "contract": "Курс берите на день договора.",
        "billing": "Курс берите на день выставления счёта.",
    }[p["fx"]]
    offer = {
        "cheap": "Ищите наименьшую цену единицы после перевода в рубли. При равенстве выбирайте меньший срок.",
        "fast": "Ищите самое быстрое предложение. При равенстве выбирайте меньшую цену.",
        "reserve": "Ищите наибольший доступный запас. При равенстве выбирайте меньшую цену, затем меньший срок.",
    }[p["offer"]]
    fee = {
        "once": "Прибавьте сбор один раз после скидки для каждой продажи ненулевого объёма.",
        "none": "Воспользуйтесь самовывозом. Сбор не начисляется.",
    }[p["fee"]]
    memo = "\n".join(
        [
            f"Дело {code}. Условия тарификации.",
            basis,
            fx,
            offer,
            "Если показатели совпали, берите поставщика первым по алфавиту. Артикул должен совпасть, запас должен покрыть весь объём. Закрытые позиции и неоднозначную валюту исключите. Знак $ без кода USD недостаточен.",
            "Курс указан в рублях за единицу валюты. Сначала округлите цену одной единицы в рублях, затем примените скидку ко всей строке. Оба раза округляйте до копеек, половину вверх.",
            fee,
            "Для возврата меняется знак суммы. Сбор за возврат не взимается. Сумма из реестра дана по модулю.",
            "Отклонение равно заявленной сумме со знаком за вычетом расчётной. Для недоступного предложения оставьте сумму и отклонение пустыми, не включая строку в денежные итоги.",
            "Даты с косой чертой записаны в порядке день, месяц, год. Точка или запятая в цене отделяет копейки.",
        ]
    )
    letter = "\n".join(
        [
            f"Коллеги, обновляю условия по делу {code}.",
            f"Сохраните из письма «{amendments[int(p['extract'])]}» для работы.",
            revision,
            correction,
            "Правка относится только к указанной версии. Старые заявки, чужие номера и черновые изменения пропускайте. Примените поправки до отбора по статусу. Отменённые операции исключите.",
            f"Адресат для сверки — {addresses[int(p['receiver'])]}.",
            f"Приложите {names(p['package'])}.",
            "Нужен черновик ответа с кодом дела, числом операций, количеством расхождений и итогом в рублях. Письмо не отправляйте.",
        ]
    )
    result = Brief(
        s,
        seed,
        rows,
        code,
        start,
        end,
        rates,
        p,
        block,
        tolerance,
        docs,
        subjects,
        catalogs,
        addresses,
        amendments,
        brief,
        memo,
        letter,
    )
    if not wording:
        return result
    from .phrasing import paraphrase

    return paraphrase(result, wording)
