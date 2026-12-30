"""Short Russian QA exchanges. No imported evaluation dialogues."""

from __future__ import annotations

import random
import re
from dataclasses import dataclass
from functools import lru_cache

from bench import recollect_data as d
from shira.language import clean

# Language patterns, names and locations have separate train/dev/test lists.
WORK = (
    "ремонт крыши|выпуск сборника|отправка коробок|проверка стенда|ремонт кухни|проверка билетов|"
    "доставка еды|оплата парковки|заказ цветов|перевозка вещей|закупка материалов|смена вывески|"
    "конкурс рисунков|продажа билетов|рассылка приглашений|работа волонтёров|работа склада|выезд на природу"
    "/заказ автобуса|перевозка деталей|подготовка буклетов|запуск ракеты|печать журнала"
    "/покупка жилья|проверка накладных|проверка документов|закупка посуды|уборка помещения"
)
SUBJECT = (
    "театру|приложению|дизайну|бизнесу|оформлению|спорту|фестивалю|рекламе|музыке|обслуживанию|"
    "программе|выборам|презентации|архитектуре|реконструкции|поездке|стажировке|аренде"
    "/математике|стройке|заказу|планированию|ярмарке"
    "/выпуску|рисованию|искусству|связи|химии"
)
GEAR = (
    "камеры|проектора|велосипеда|гитары|телевизора|машины|телефона|роутера|плеера|микрофона"
    "/синтезатора|колонки|кухни|монитора"
    "/ноутбука|принтера|планшета|часов"
)
PARTS = (
    "кабель|кнопка|ремешок|запасной элемент|инструкция|шнур|зарядка|провод|коробка|чехол|комплект|адаптер"
    "/заглушка|запасная деталь|ручка|упаковка"
    "/батарейка|крепление|запасной блок|подставка"
)
DRINKS = (
    "кофе без молока|морковный сок|зелёный чай|морс|чёрный кофе|молоко|чай с чабрецом|какао|"
    "яблочный компот|малиновый чай|айран|кофе с сахаром|простую воду|чай с лимоном|лимонад"
    "/мятный напиток|горячий шоколад|апельсиновый сок|травяной чай"
    "/минералку|капучино|молочный коктейль|ромашковый чай"
)
ROLES = (
    "мастер|сотрудник|руководитель|куратор|инструктор|учитель|помощник|врач|начальник|тренер"
    "/наставник|организатор|организатор встречи/методист|управляющий|преподаватель"
)


@dataclass(frozen=True)
class Example:
    query: str
    text: str
    value: str
    kind: str
    label: str
    key: str = ""


def pick(r, s):
    return r.choice(d.pool(s))


@lru_cache(maxsize=1000)
def bend(name, case):
    if " " in name:
        return " ".join(bend(x, case) for x in name.split())
    noun = next(
        (
            x
            for x in d.morph().parse(name)
            if x.tag.POS == "NOUN" and x.tag.case == "nomn"
        ),
        None,
    )
    if noun and (inf := noun.inflect({case})):
        return inf.word.capitalize() if name[0].isupper() else inf.word
    return name


def situation(r, part, kind):
    def get(words):
        return r.choice(d.split(words, part))

    given = get(d.PEOPLE)
    gov = bend(given, "gent")
    event = get(d.EVENT)
    if kind == "storage":
        if r.random() < 0.46:
            sub = get(d.TOYS)
        else:
            sub = get(PARTS) + r.choice((" от ", " для ")) + get(GEAR)
        key = sub
        val = get(d.WHERE)
    elif kind in ("place", "time"):
        t = r.randrange(6)
        ext = (
            " с " + get(d.WITH)
            if t < 2
            else " по " + get(SUBJECT)
            if t < 4
            else " по проекту «" + get(d.PROJECT) + "»"
            if t == 4
            else ""
        )
        sub = event + ext
        key = sub
        if kind == "place":
            val = get(d.PLACE)
        elif r.random() < 0.44:
            val = (
                r.choice(["в ", "в ", "в "])
                + str(r.randrange(6, 23))
                + ":"
                + r.choice([["00", "15", "30", "45"], ["10", "50"], ["20", "40"]][part])
            )
        else:
            val = get(d.TIMES)
            if r.random() < 0.38 and re.match(
                r"в (?:пять|шесть|восемь|три|девять|полдень)", val
            ):
                val = r.choice(["завтра ", "послезавтра ", "сегодня "]) + val
    elif kind == "owner":
        sub = get(WORK) if r.random() < 0.63 else "проект «" + get(d.PROJECT) + "»"
        val = given
        key = sub
    elif kind in ("pet", "name"):
        sub = get(d.PETS if kind == "pet" else d.REL)
        if kind == "name" and r.random() < 0.43:
            sub = get(ROLES) + " по " + get(SUBJECT)
        if kind == "pet" and r.random() < 0.44:
            sub += " " + gov
        key = sub
        val = get(d.PETNAME) if kind == "pet" else given
    elif kind == "likes":
        sub = key = given
        val = get(DRINKS)
    else:
        sub = key = given if r.random() < 0.8 else get(d.REL)
        val = "в " + get(d.CITY)
    return sub, val, key


def patterns(kind, part):
    # Mark just the value with '@', use % for the subject, * for accusative and ~ for genitive.
    if kind == "storage":
        return (
            (
                "где %|куда я положил *|* где теперь искать|где у нас %|куда я дел *|* сейчас где|куда я убрала *|где найти *|куда мы спрятали *|* где|где у меня %|куда ты помнишь я дел *",
                "я убрал * @|* я переложил @|% теперь @|* оставили @|% у меня @|@ я положил *|мы спрятали * @|% — @|я положила * @|* храним @|нашли * @|я оставил * @|теперь % @",
                "* больше не найти|* забрали|% уже не там|* я потерял|я отдал *",
            )
            if not part
            else (
                "где запропастился предмет, %|где мы оставили *|где сейчас искать *|* ты где помнишь",
                "в итоге * я убрала @|% пока @|* мы держим @|@ найдёшь *",
                "* отдали|* уже забрали",
            )
        )
    if kind in ("place", "time"):
        query = (
            (
                "во сколько %|когда %|во сколько теперь %|% когда|в какое время %|на какое время назначили *|когда у меня %|на сколько перенесли *|во сколько у нас %|во сколько начинается %"
                if not part
                else "когда теперь у нас %|когда по плану %|% во сколько у меня|на какое время отложили *"
            )
            if kind == "time"
            else (
                "где у нас %|где пройдёт %|где будет %|где %|в каком месте %|% где|где теперь проводим *|где состоится %|где назначили *"
                if not part
                else "где по плану %|где именно намечается %|% где пройдёт|где у меня %"
            )
        )
        return (
            query,
            (
                "% будет @|% пройдёт @|% @|* перенесли @|мы назначили * @|@ у меня %|у нас % @|@ будет %|наконец назначили * @|% теперь @|договорились, что % @|% у нас @|у нас запланировано, что % @|* устроим @"
                if not part
                else "у меня намечается % @|план такой, % @|@ пройдёт %|% переносится, теперь @"
            ),
            "% отменили|% отменяется|* отложили|% не состоится|% больше не будет",
        )
    if kind == "owner":
        return (
            (
                "кто отвечает за *|кто ведёт *|кто ответственный за *|кто сейчас отвечает за *|кто уже взял на себя *|кто у нас за *|у кого на контроле %|кто куратор ~|кто будет вести *|кто руководитель ~",
                "за * отвечает @|теперь за * отвечает @|@ отвечает за *|* ведёт @|куратор ~ — @|@ сейчас ведёт *|за * теперь отвечает @|@ у нас за *|* уже ведёт @|ответственный за * — @|руководитель ~ — @",
                "% пока без руководителя|теперь у ~ другой куратор|за * уже никто не отвечает",
            )
            if not part
            else (
                "с кем связаться по вопросу ~|на ком теперь %|кто сегодня ведёт *|кто возглавляет *",
                "за * назначен ответственный — @|за * у нас в ответе @|теперь @ курирует *",
                "руководителя ~ уже сменили",
            )
        )
    if kind in ("name", "pet"):
        return (
            (
                "как зовут *|какое имя у ~|как назвали *|% как зовут|как мы назвали *|назови имя ~|как там зовут *|помнишь имя ~|а * зовут как"
                + (
                    "|какая кличка у ~|как кличут *|как зовётся %"
                    if kind == "pet"
                    else ""
                ),
                "* зовут @|% это @|у ~ имя @|* назвали @|имя ~ — @|* я называю @|% у нас @|* на самом деле зовут @|у меня % по имени @"
                + ("|% по кличке @|* кличут @|кличка ~ — @" if kind == "pet" else ""),
                "я перепутал имя ~|* переименовали|имя ~ уже поменяли",
            )
            if not part
            else (
                "у ~ какое имя|кто помнит как зовут *|как звали *|имя ~ помнишь",
                "у нас % с именем @|% у меня теперь @|* все зовут @|знакомьтесь, это % — @",
                "имя ~ я назвал неверно",
            )
        )
    if kind == "likes":
        return (
            (
                "что любит пить %|что % пьёт|что из напитков любит %|какой напиток любит %|% что любит|что любит %|что предпочитает %|что пьёт %|что у нас пьёт %|какой любимый напиток у ~",
                "% любит @|% предпочитает @|% любит пить @|% обычно пьёт @|у ~ любимый напиток @|больше всего % любит @|% выбирает @|а % любит @|% пьёт @|насчёт ~, любимый напиток @",
                "у ~ поменялся вкус|% больше этого не пьёт|вкусы ~ изменились",
            )
            if not part
            else (
                "какой напиток выберет %|% что предпочитает пить|что у ~ за любимый напиток",
                "% у нас пьёт @|у ~ на первом месте @|% обожает @",
                "предпочтения ~ уже другие",
            )
        )
    return (
        (
            "где живёт %|где % живёт|в каком городе живёт %|% сейчас где живёт|% где живёт|в каком городе теперь %|% в каком городе живёт|где сейчас % живёт",
            "% живёт @|% теперь живёт @|% сейчас @|% по-прежнему живёт @|теперь % живёт @|% у нас живёт @|% давно живёт @|@ у нас живёт %|% теперь проживает @|у нас % живёт @",
            "% больше там не живёт|у ~ новый адрес|у ~ переезд|% там не живёт",
        )
        if not part
        else (
            "где теперь живёт %|в каком городе у нас живёт %|где сегодня живёт %",
            "% сейчас проживает @|% у нас теперь живёт @|% живёт пока @",
            "у ~ теперь другой город",
        )
    )


def phrases(r, part):
    kind = r.choice(
        ("storage", "time", "place", "name", "pet", "home", "likes", "owner")
    )
    sub, val, key = situation(r, part, kind)
    q, t, stop = patterns(kind, part)
    gen, acc, _ = d.forms(sub)

    def render(template, sub=sub, gen=gen, acc=acc):
        return pick(r, template).replace("%", sub).replace("*", acc).replace("~", gen)

    ask = render(q)
    if kind == "storage" and r.random() < 0.6:
        ask = (
            ask.replace(" от ", " для ")
            if " от " in ask
            else ask.replace(" для ", " от ")
        )
    p = r.random()
    if p < 0.55:
        form = render(t)
        label = "yes"
    elif p < 0.66:
        form = render(stop)
        label = "cancel"
    elif p < 0.92:
        for _ in range(12):
            alt, _, other = situation(r, part, kind)
            if clean(other) != clean(key) and clean(
                other.replace(" от ", " для ")
            ) != clean(key.replace(" от ", " для ")):
                break
        else:
            return None
        if (
            kind == "storage"
            and (" от " in sub or " для " in sub)
            and r.random() < 0.75
        ):
            first, _, last = sub.rpartition(" ")
            alt = first + " " + r.choice([x for x in d.split(GEAR, part) if x != last])
        if kind in ("place", "time") and " с " in sub and r.random() < 0.7:
            given = sub.rsplit(" с ", 1)[1]
            alt = (
                sub.rsplit(" с ", 1)[0]
                + " с "
                + r.choice([x for x in d.split(d.WITH, part) if x != given])
            )
        if kind == "name" and " по " in sub and r.random() < 0.7:
            first, _, last = sub.rpartition(" ")
            alt = (
                first + " " + r.choice([x for x in d.split(SUBJECT, part) if x != last])
            )
        if kind == "pet" and len(sub.split()) == 2 and r.random() < 0.55:
            base, who = sub.split()
            alt = (
                base
                + " "
                + r.choice(
                    [
                        bend(x, "gent")
                        for x in d.split(d.PEOPLE, part)
                        if bend(x, "gent") != who
                    ]
                )
            )
        algen, alacc, _ = d.forms(alt)
        form = render(t, alt, algen, alacc)
        label = "near"
    else:
        if kind in ("place", "time"):
            val = (
                r.choice(d.split(d.TIMES, part))
                if kind == "place"
                else r.choice(d.split(d.PLACE, part))
            )
            form = render(t)
        elif kind in ("home", "likes"):
            val = (
                r.choice(d.split(DRINKS, part))
                if kind == "home"
                else "в " + r.choice(d.split(d.CITY, part))
            )
            form = render(patterns("likes" if kind == "home" else "home", part)[1])
        else:
            form = render(
                "% уже у меня|% скоро приедет|я помню про *|у нас есть %|% мне знаком"
            )
        label = "other"
    if (
        label == "yes"
        and kind == "time"
        and ("перенесли @" in form or "назначили @" in form)
    ):
        if re.match(r"в (?:\d|шесть|пять|три|восемь|девять|полдень)", val):
            val = "на " + val[2:]
        elif val.startswith(("завтра", "послезавтра", "сегодня")):
            val = "на " + val
        else:
            form = form.replace("перенесли @", "перенесли, теперь @")
    if r.random() < 0.62:
        ask = (
            pick(
                r,
                "а|подскажи|ты помнишь|ты знаешь|напомни мне|в итоге|тогда|кстати|слушай|теперь|вообще|так|ну и|скажи|скажи ещё|только|Широ",
            )
            + ", "
            + ask
        )
    if r.random() < 0.52:
        form = (
            pick(
                r,
                "кстати|вообще|к слову|на самом деле|мы узнали|точнее|сейчас|итак|нет|поправка|ну вот|наконец|в общем|Широ|уточню|теперь|по плану|слушай|смотри|на этой неделе|значит",
            )
            + ", "
            + form
        )
    if r.random() < 0.23:
        form += pick(
            r,
            ", запомни пожалуйста|, если что|, так и знай|, как обычно|, наоборот|, а остальное неважно|, на всякий случай|, имей в виду|, это точно|, а я уже дома",
        )

    if r.random() < 0.09:
        form = (
            pick(
                r,
                "с тех пор всё изменилось|я же говорила|знаешь что|получилось вот как",
            )
            + ", "
            + form
        )

    def speak(t, p):
        if r.random() < 0.35:
            return " ".join(
                re.sub("[.,?!«»—]", " ", t.lower().replace("ё", "е")).split()
            )
        return t[0].upper() + t[1:] + p

    ask = speak(ask, "?")
    form = speak(form, ".")
    if form == form.lower() and form.endswith("@"):
        val = val.lower().replace("ё", "е")
    if form.startswith("@"):
        val = val[0].upper() + val[1:]
    text = form.replace("@", val)
    if label == "yes" and text.count(val) != 1:
        return None
    return Example(ask, text, val if label == "yes" else "", kind, label, key)


def generate(n, part, seed):
    r = random.Random(seed)
    seen = set()
    while len(seen) < n:
        e = phrases(r, part)
        if not e:
            continue
        key = clean(e.query), clean(e.text)
        if key not in seen:
            seen.add(key)
            yield e
