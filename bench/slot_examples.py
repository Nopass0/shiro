"""Independent fictitious substitutions for a preselected Windows skill."""

import hashlib
import random

# Every string is a public first name, place or common noun. No contacts are read.
PARTS = {
    "train": (
        "Андрей Алексей Алина Анна Артём Борис Валерий Варвара Вера Виктор Василий Влада Галина Дарья Денис Дмитрий Егор Елена Евгения Елизавета Иван Игорь Инна Ирина Кира Кирилл Ксения Константин Лариса Лев Любовь Максим Марат Марина Мария Мила Михаил Надежда Наталья Олег Ольга Павел Полина Пётр Роман Сергей Светлана Семён София Степан Татьяна Тимур Ульяна Юлия Яна",
        "Москва Казань Самара Курск Уфа Саратов Томск Калуга Пермь Псков Новосибирск Иваново Омск Краснодар Ярославль Архангельск Новгород Кострома Воронеж Вологда Мурманск Белгород Новокузнецк Пятигорск Магадан Нижневартовск Тула Хабаровск Сочи Иркутск Тверь Екатеринбург Волгоград Кемерово Владимир Смоленск Челябинск Орск Калининград Владивосток Грозный Брянск Ангарск",
        "Иванов Петров Седов Власов Орлов Тарасов Лебедев Семёнова Архипова Соколова Жукова Никитина Гусева Комарова Васильева Михайлова Попова Кузнецова Воронова Филатова",
        "радость|ветер|туман|чистое небо|летняя ночь|капитан|линия|апрель|аптека|фонтан|северное сияние|яркий закат|снег|маяк|сирень|золотой дождь|первый свет",
        "синий|серый|зелёный|лиловый|алый|светло голубой|красный|тёмно синий|фиолетовый|оранжевый|белый",
        "завтра|во вторник|через день|вечером|утром|в пятницу|в десять утра|после обеда|в четверг|в субботу",
    ),
    "dev": (
        "Антон Арина Алёна Лилия Мирон Юрий Владислав Милана Зоя Григорий Алла Таисия",
        "Тольятти Сургут Ставрополь Астрахань Тамбов Сызрань Барнаул Нальчик Якутск Гатчина Ухта Ржев",
        "Волкова Фролова Смирнов Журавлёв Литвинов Зайцев",
        "берёза|светлый день|туча|кипарис|причал|поляна|метеор",
        "бордовый|изумрудный|ярко жёлтый|рыжий",
        "в среду|послезавтра|после работы|поздно вечером",
    ),
    "test": (
        "Марк Глеб Валентина Лина Анастасия Лада Ренат Ева Александра Николай Евгений Леонид Алиса Фёдор Оксана Богдан Злата Матвей Карина Захар Елисей Клим Давид Нина Иосиф Людмила",
        "Оренбург Липецк Волхов Белорецк Тюмень Саранск Ижевск Дмитров Клин Абакан Таганрог Выборг Чебоксары Ачинск Ульяновск Кисловодск Бийск Подольск Калязин Севастополь Обнинск Коломна Минск",
        "Егоров Крылов Соловьёв Алексеев Васильев Чернов Громова Долина Киселёва Горбунова Павлова Новикова",
        "тихая гавань|пион|зима|тёплый ветер|белая ночь|широкая река|солнце|радуга|спутник|ягода|степь",
        "тёмно зелёный|песочный|чёрный|бледно розовый|пурпурный|жёлтый",
        "к концу недели|в полдень|на следующей неделе|в понедельник|сегодня|с утра",
    ),
}

KEYS = ("имя", "город", "фамилия", "проект", "цвет", "срок")
COMMON = ((0, 1), (0, 1), (1, 0), (0, 2, 1), (0, 2), (3, 4), (3, 5))
SPECIAL = (("пункт назначения", "кодовое слово"), ("тема", "время"))
SEED = {"train": 1245, "dev": 831, "test": 7681}
SOURCES = {
    "train": ("denis", "natasha"),
    "dev": ("natasha", "denis"),
    "test": ("dmitri",),
}
NEVER = (
    "подожди я передумал",
    "не заполняй",
    "почему",
    "это только пример",
    "не надо",
    "не ставь",
    "перестань",
    "предположим",
    "имя и город",
    "без изменений",
)


def groups(split):
    return [x.split("|") if "|" in x else x.split() for x in PARTS[split]]


def clean(s):
    return " ".join(s.lower().replace("ё", "е").replace("-", " ").split())


def rows(split):
    grams = groups(split)
    rnd = random.Random(SEED[split])
    n_yes, n_no = {"train": (640, 320), "dev": (126, 84), "test": (210, 140)}[split]
    records = []
    seen = set()
    for yes, count in ((True, n_yes), (False, n_no)):
        for i in range(count):
            for attempt in range(500):
                kind = i % len(COMMON)
                idx = COMMON[kind]
                keys = [KEYS[k] for k in idx]
                transfer = split == "test" and kind in (5, 6)
                if transfer:
                    new = kind - 5
                    idx = ((1, 3), (3, 5))[new]
                    keys = list(SPECIAL[new])
                values = [rnd.choice(grams[k]) for k in idx]
                phrases = list(zip(keys, values, strict=True))
                reason = "valid"
                if not yes:
                    err = i // len(COMMON) % 10
                    a, b = phrases[0]
                    if err == 0:
                        phrases[0] = ("не надо " + a, b)
                    if err == 1:
                        phrases[1] = phrases[0]
                    if err == 2:
                        phrases[0], phrases[1] = phrases[1], phrases[0]
                    if err == 3:
                        phrases.pop()
                    if err == 4:
                        phrases[1] = ("", phrases[1][1])
                    if err == 5:
                        k, v = phrases[-1]
                        phrases[-1] = (k, v + " нет я передумал")
                    if err == 6:
                        phrases[0] = ("вместо " + a, b)
                    if err == 7:
                        phrases[0] = (a, b + " или " + rnd.choice(grams[idx[0]]))
                    if err == 8:
                        phrases.insert(1, (a, rnd.choice(grams[idx[0]])))
                    if err == 9:
                        phrases[1] = ("комментарий", phrases[1][1])
                    reason = (
                        "no",
                        "twice",
                        "swap",
                        "end",
                        "missing",
                        "withdraw",
                        "instead",
                        "two",
                        "again",
                        "off",
                    )[err]
                text = (
                    " ".join(f"{a} {b}".strip() for a, b in phrases).capitalize() + "."
                )
                if clean(text) not in seen:
                    seen.add(clean(text))
                    break
            else:
                raise RuntimeError((split, yes, i))
            voice = rnd.choice(SOURCES[split])
            rate = round(rnd.uniform(0.906, 1.111), 3)
            records.append(
                {
                    "voice": voice,
                    "rate": rate,
                    "text": text,
                    "keys": keys,
                    "values": values if yes else [],
                    "type": reason,
                    "new_fields": transfer,
                }
            )
    rnd.shuffle(records)
    return records


def audit():
    prior = set()
    for part in ("train", "dev", "test"):
        gram = groups(part)
        names = {clean(s) for sub in gram for s in sub}
        assert len(names) == sum(map(len, gram))
        assert not prior.intersection(names), prior.intersection(names)
        prior.update(names)
        items = rows(part)
        print(part, len(items), hashlib.sha256(repr(items).encode()).hexdigest())


if __name__ == "__main__":
    audit()
