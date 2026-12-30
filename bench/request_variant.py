"""A paired development corpus for long and interrupted Russian requests.

Each generated contrast is grounded in a training template. Validation
templates and the frozen external probes do not enter training.
"""

import argparse
import hashlib
import json
import random
import re
from pathlib import Path

import numpy as np

from bench.command_sets import cases, token_key
from bench.request_data import disjoint, phrases
from shira.examples import KEYS
from shira.plan_tokens import Goal
from shira.router import normalized
from shira.semantic import Meaning

ITEMS = [
    "окно настроек",
    "экспорт",
    "добавить контакт",
    "ключи от кладовки",
    "копия диплома",
    "остановка автобуса",
    "ранняя электричка",
    "группа водителей",
    "надежда",
    "курьер",
    "ручка",
    "обработанные",
    "барс",
    "картотека",
    "общий доступ",
    "оценка",
    "архив клиентов",
    "время встречи",
    "конвертер валют",
    "презентация",
    "наша библиотека",
    "машина",
    "работа",
    "доход за июнь",
    "ежегодный отчёт",
    "цветы",
    "наш врач",
    "вчерашний заказ",
    "Орск",
    "журнал",
    "документы",
    "Прогноз",
    "справочная служба",
    "фотографии",
    "телефон редакции",
    "ключевая фраза",
    "коллеги",
    "итоги дня",
    "поездка на озеро",
]
CONTENT = [
    "сотрудника зовут Сева",
    "сегодня я в отпуске",
    "у меня жёлтая кружка",
    "договора проверены",
    "возвращаемся утром",
    "с 14 до 16",
    "Ира мне двоюродная сестра",
    "принесите две копии",
    "всё как в прошлый раз",
    "хорошо спасибо",
    "он будет дома после работы",
    "поступление денег",
    "статистика за квартал",
    "багаж забирают в мае",
    "завтра приём начинается пораньше",
    "хочу купить щенка",
    "моего друга зовут Миша",
    "в воскресенье едем на прогулку",
    "он обещал завтра привезти заказ",
    "отчёт принимается до полудня",
    "я предпочитаю кофе с молоком",
]
TAILS = [
    "я посмотрю что получится",
    "у меня руки заняты",
    "я буду диктовать",
    "пока есть свободная минута",
    "я проверю потом сам",
    "как ты уже делала раньше",
    "а то я не успеваю",
    "это для моей работы",
    "и скажи когда закончишь",
    "и прочитай что получилось",
    "как в прошлый раз",
    "без лишних комментариев",
    "в активном окне",
    "если всё уже загрузилось",
    "если кнопка на месте",
    "чтобы было удобнее",
    "после обеда это будет уже поздно",
    "сделай это прямо сейчас",
    "там вроде всё видно",
    "это очень важно",
    "на моём экране",
    "в этой программе",
    "на рабочем компьютере",
    "пока я свободен",
    "мне это сейчас нужно",
    "я дальше разберусь",
    "это моя просьба",
    "по возможности побыстрее",
    "раз уж мы здесь",
    "а то я не вижу",
    "ничего больше делать не нужно",
    "только аккуратно",
    "больше ничего",
]
PRE = [
    "прошу тебя",
    "мне бы хотелось попросить тебя",
    "когда сможешь",
    "так ещё раз",
    "если не сложно",
    "поможешь мне с делом",
    "добрый день широ",
    "только сейчас",
    "вот что сделай для меня",
    "в общем надо",
    "широ послушай пожалуйста",
    "будь так добра",
    "у меня к тебе просьба",
    "ещё вот что",
    "я всё проверил теперь",
    "теперь давай сделаем вот что",
    "ты мне очень поможешь",
    "ну что поехали",
    "если ты меня слышишь",
    "привет ты тут",
    "сделать надо следующее",
    "слушай мне нужно вот что",
    "первым делом",
    "мне нужна твоя помощь",
    "хорошо теперь",
    "потом",
    "сперва",
]
OTHER = [
    "вопрос про",
    "я помню как",
    "мне говорили про",
    "посмотрим позже как",
    "можно узнать зачем",
    "что ты знаешь о",
    "как ты считаешь стоит ли",
    "в тексте упоминается",
    "учитель просил объяснить",
    "я вчера пробовал",
    "правда ли что",
    "я искал как",
    "перескажи инструкцию",
    "можно обсудить",
    "я не знаю как",
    "папа мне говорит",
    "слова моей знакомой",
    "в отчёте просят",
    "сегодня видел слово",
]
PAST = [
    "я загрузил",
    "папа мне показал",
    "кто-то нашёл",
    "мы здесь уже открывали",
    "тогда не работал",
    "у меня перестал открываться",
    "она запустила",
    "вчера мы проверяли",
    "ребята сделали",
    "в прошлый раз я видел",
    "я сам настроил",
    "нам прислали",
    "это был",
    "я читаю про",
    "я уже включил",
    "мне сегодня показали",
    "просто интересуюсь",
    "я сам ввёл",
    "обновился",
]
NEG = [
    "не делай этого",
    "пока не стоит",
    "это не команда",
    "но я передумала",
    "отложим до завтра",
    "ой нет давай не будем",
    "я не это имел в виду",
    "пока не надо",
    "сегодня не нужно",
    "не делай ничего",
    "ой нет не нужно",
    "это просто слова",
    "только не сейчас",
    "не делай пока",
]
FOCUS = {
    Goal.REMEMBER: (
        "запомни что {y}|сохрани в памяти что {y}|на будущее учти что {y}|"
        "в свои заметки добавь {y}|зафиксируй информацию что {y}|запиши себе {y}|"
        "сделай заметку {y}|впредь имей в виду что {y}|сохрани у себя {y}|отложи в памяти {y}"
    ),
    Goal.RECALL: (
        "помнишь что я говорил насчёт {x}|что я просил запомнить про {x}|ты не помнишь где {x}|"
        "найди в записях {x}|напомни что было про {x}|ты запомнила где у меня {x}|"
        "что в наших заметках о {x}|напомни когда у нас {x}|припомни пожалуйста {x}|"
        "я тебе рассказывал про {x} что ты помнишь|как зовут моего знакомого помнишь|"
        "покажи записи по теме {x}|что я про себя говорил раньше"
    ),
    Goal.FORGET: (
        "удали мои заметки о {x}|сотри все записи про {x}|забудь про {x}|удали из своей памяти {x}|"
        "прошу стереть заметку {x}|можно удалить запись про {x}|запись о {x} больше не нужна забудь|"
        "не храни больше сведения о {x}|убери мои заметки о {x} из памяти|забудь что {y}"
    ),
    Goal.ASK: "покажи где значок {x}|что у меня на экране видно|на экране видишь {x}|видна ли тут кнопка {x}|скажи где в программе находится {x}|расскажи какие кнопки есть в этом окне",
    Goal.FILES: "запусти проводник файлов|открой папку в проводнике|покажи содержимое моих документов|включи приложение для просмотра файлов|покажи список папок через проводник|открой системное окно проводника",
    Goal.LEARN: "я хочу показать новый способ выполнять задачу|выучи по моим примерам|давай научимся выполнять такую команду|запомни действия как новый навык|я научу тебя ещё одной операции|покажу пример навыка",
    Goal.NEXT: "уже сделал идём дальше|вернись к начатой работе|на чём остановились продолжим|возобновляй действия|пора возвращаться к работе|всё нормально продолжай задачу",
    Goal.CHESS: "я играю чёрными ты белыми|ты за белых твой ход|сходи за меня в шахматной партии|продолжи партию в шахматы|предложи вариант хода в шахматах",
    Goal.DRAFT: "приготовь письмо с таким текстом {y}|сначала подготовь ответ {y} но ничего не отправляй|новое письмо в черновики {y}|составь черновик сообщения {y}|сделай письмо {y} без отправки",
}


def augment(n=18500):
    templates = phrases()
    rng = random.Random(584321)
    focus = list(FOCUS)
    for _ in range(n):
        choice = rng.random()
        if choice < 0.25:
            goal = rng.choice(focus)
            pattern = rng.choice(FOCUS[goal].split("|"))
        else:
            goal = rng.choice(list(Goal))
            pattern = rng.choice(templates[goal][0])
        item, value = rng.choice(ITEMS), rng.choice(CONTENT)
        if goal in {Goal.DRAFT, Goal.WRITE_NOTE, Goal.REMEMBER}:
            item = value
        if rng.random() < 0.63:
            pattern = pattern.replace("«", "").replace("»", "")
        elif choice < 0.25:
            pattern = pattern.replace("{x}", "«{x}»").replace("{y}", "«{y}»")
        body = pattern.format(x=item, y=value, k=rng.choice(KEYS))
        intro = rng.choice(PRE)
        tail = rng.choice(TAILS)
        flavour = rng.random()
        cmd = (
            intro + " " + body
            if flavour < 0.25
            else body + " " + tail
            if flavour < 0.63
            else body
            if flavour < 0.93
            else intro + " " + body + " " + tail
        )
        yield cmd, goal, "long"
        if goal in (Goal.STOP, Goal.WAIT, Goal.CHAT):
            continue
        if rng.random() < 0.33:
            example = rng.choice(
                [
                    rng.choice(OTHER) + " " + body,
                    body + " " + rng.choice(NEG),
                    "не " + body,
                ]
            )
            yield example, Goal.CHAT, "paired"
        if rng.random() < 0.12:
            label = re.sub(
                r"^(?:открой|добавь|установи|включи|запусти|перейди|покажи|напиши|нажми|выдели|выбери|проиграй|создай|нажать|запиши|найди|сделай|введи|запомни|отметь|вставь|нажать|поищи|посмотри|запустить|сохрани|удали|удалить|забудь|поставь|прокрути|пролистай|верни|подскажи|расскажи|открыть|записать|вызови|поставь|заполнить|закрой|начни)\s+",
                "",
                body,
            )
            if label != body:
                yield rng.choice(PAST) + " " + label, Goal.CHAT, "past"


def main(a):
    rows, counts = disjoint()
    with np.load(a.base_set, allow_pickle=False) as f:
        data = dict(f)
    previous = json.loads(a.base_set.with_suffix(".json").read_text())
    packed = (
        np.frombuffer(b"".join(x[0] for x in rows), dtype="<i8")
        .reshape(len(rows), -1)
        .astype(np.int16)
    )
    assert np.array_equal(packed, data["ids"])
    assert np.array_equal([x[2] for x in rows], data["labels"])
    assert np.array_equal([x[3] for x in rows], data["dev"])
    assert (
        hashlib.sha256(data["features"].tobytes()).hexdigest()
        == previous["embedding_sha256"]
    )
    held = [q for r in cases().values() for _, q in r]
    used_ids = {k for k, *_ in rows} | {token_key(q) for q in held}
    used_text = {x[1] for x in rows} | {normalized(q) for q in held}
    extra = []
    for text, goal, origin in augment():
        norm = normalized(text)
        key = token_key(text)
        if norm in used_text or key in used_ids:
            continue
        used_text.add(norm)
        used_ids.add(key)
        counts[origin] += 1
        extra.append((key, norm, int(goal)))
    extra.sort(key=lambda x: len(x[1]))
    print("additional", len(extra), counts, flush=True)
    frozen = Meaning(a.base)
    vectors = []
    for i in range(0, len(extra), 128):
        vectors.append(
            frozen.encode([x[1] for x in extra[i : i + 128]]).astype(np.float16)
        )
        if i % 5120 == 0:
            print("encoded", i, flush=True)
    ids = (
        np.frombuffer(b"".join(x[0] for x in extra), dtype="<i8")
        .reshape(len(extra), -1)
        .astype(np.int16)
    )
    additions = {
        "ids": ids,
        "features": np.concatenate(vectors),
        "labels": np.array([x[2] for x in extra]),
        "dev": np.zeros(len(extra), dtype=bool),
        "source": np.full(len(extra), 3, dtype=np.uint8),
    }
    bundle = {k: np.concatenate((data[k], additions[k])) for k in data}
    np.savez(a.out, **bundle)
    previous.update(
        counts=dict(counts),
        queries=len(bundle["ids"]),
        ids_sha256=hashlib.sha256(bundle["ids"].tobytes()).hexdigest(),
        embedding_sha256=hashlib.sha256(bundle["features"].tobytes()).hexdigest(),
    )
    a.out.with_suffix(".json").write_text(json.dumps(previous, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base-set", type=Path, default=Path("runs/relay/requests.npz"))
    p.add_argument("--out", type=Path, default=Path("runs/relay/extended.npz"))
    p.add_argument("--base", type=Path, default=Path(".local/models"))
    main(p.parse_args())
