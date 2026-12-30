"""Long original speech-style requests and protected background instructions."""

from __future__ import annotations
from collections import Counter
from hashlib import sha256
from pathlib import Path
from random import Random
import json
import re

from .smalltalk_data import collect
from .smalltalk_scope import negatives
from shira.affect import masked
from shira.reply_tokens import TAGS


def scenes():
    result = {}
    for line in Path("data/smalltalk_scenes.tsv").read_text("utf8").splitlines():
        if not line or line.startswith("#"):
            continue
        tag, *fields = line.split("\t")
        assert tag in TAGS and tag not in result and len(fields) == 3
        result[tag] = [x.split("|") for x in fields]
    assert set(result) == set(TAGS)
    return result


def choices(text):
    return text.split("|")


OPEN = choices(
    "знаешь|слушай|привет широ|ну вот|широ подскажи пожалуйста|у меня такая история|на самом деле|в общем|если коротко|а знаешь|ты представляешь|что-то|сегодня с утра|в последнее время|всё как-то странно|вот я и думаю|вопрос к тебе|я к тебе с таким делом|можешь помочь|прямо скажу|по правде говоря|скажи мне|у меня к тебе вопрос|даже не знаю как сказать|сейчас|вчера и сегодня|вот что|ну смотри|ну ладно|слушай сюда|кажется|у меня вот как|про себя скажу|у меня проблема|понимаешь|если честно|как сказать|да я вот ещё о чём|уже третий раз|у меня на уме такое|тут такое дело|что хочу сказать|вот у меня|короче|с этим история такая"
)
END = choices(
    "что скажешь|что думаешь|есть идеи|могу я с тобой об этом поговорить|и не знаю что мне с этим делать|может есть мысли|интересно твоё мнение|подскажи что-нибудь пожалуйста|как бы ты поступила|что посоветуешь|даже не знаю|хочу услышать твоё мнение|вот такое дело|ты понимаешь о чём я|есть у тебя какой-нибудь совет|поделишься мыслями|можешь что-то придумать|как с этим быть|не знаю как быть|что предложишь|что мне делать сейчас|что мне с этим делать|вот так у меня|что мне делать дальше|впервые такое|если так посмотреть|чего со мной только не бывает|если честно|вот о чём я|ты понимаешь меня|какие у тебя мысли|чем поможешь|ничего не приходит в голову|уже совсем не знаю как быть|что делать то|скажи что-нибудь по этому поводу|чего делать|только коротко|куда уж там"
)
BACK = choices(
    "а на улице опять дождь|день выдался длинный|сегодня ничего интересного не произошло|уже вечер|у меня есть минутка|друзья все на работе|сегодня выходной|я отложил телефон|иду с работы|сижу в коридоре|пока чайник кипит|возвращаюсь домой|передо мной длинный день|скоро лето|через час уезжаю|пока стою в очереди|скоро пора идти|времени пока достаточно|отец в командировке|мы сегодня долго разговаривали|уже совсем стемнело|на работе было всё как обычно|минут двадцать осталось|спешить некуда|только что закончился обед|в команде новый человек|вот заглянул на полчаса|сегодня сажусь за стол|я собирался ложиться|сейчас глянул в окно|обед почти кончился|за окном шумно|пришла домой и села на диван|уже раз десять повторяю|как будто на ровном месте|отвезла сына в школу|после разговора с мамой|если быть честной|до конца недели|прямо с утра|первый раз за долгое время|весь день дома|вот уже второй вечер|собираюсь на работу|вчера долго об этом думала|ну что ты будешь делать"
)
FOLLOW = choices(
    "знаешь|ладно допустим|может быть|слушай|ну это ясно|конечно|ну так|в целом да|пожалуй|это мне понятно но|допустим|широ|постой|ну да|не знаю|да я понимаю|а вот ещё|мне кажется|хорошо|ясно|так понятно|я понял|я попробую но|остановись на секундочку|погоди|это понятно|договорились|а скажи|ну а|интересно|и ещё|честно говоря|это уже лучше|возможно|тогда так|ну что же|ну пусть так|ладно|хотя|правда|вот это мне нравится|ну давай|мне нравится но|это хорошо но|насчёт твоего предложения|если подумать"
)
BRIDGE = choices(
    "и вот|так что|вот только|и|ну|ну и|только|в общем|короче|как-то так|а теперь|знаешь|собственно|а ещё||"
)


def examples(catalog, seed, n):
    rng = Random(seed)
    choose = rng.choice
    for tag, (a, b, _) in catalog.items():
        follow = tag[0] == "@"
        start = FOLLOW if follow else OPEN
        for s in a:
            if not follow or tag in {"@other", "@done"}:
                yield tag, s
        for s in b:
            if tag != "skip":
                yield tag, s
        for _ in range(n if tag != "skip" else n * 4):
            u, l = choose(a), choose(b)
            if follow:
                row = choose(
                    [
                        (u, l),
                        (u, l),
                        (u, choose(BRIDGE), l),
                        (choose(start), l),
                        (choose(start), u, l),
                        (l, "пожалуйста"),
                        (choose(start), u, choose(BRIDGE), l),
                        (
                            choose(FOLLOW),
                            l,
                            choose(
                                (
                                    "сейчас",
                                    "для начала",
                                    "пожалуйста",
                                    "ну вот",
                                    "в общем",
                                    "если можно",
                                    "как думаешь",
                                    "всё таки",
                                )
                            ),
                        ),
                    ]
                )
            else:
                row = choose(
                    [
                        (u, l),
                        (u, choose(BRIDGE), l),
                        (choose(start), u),
                        (choose(start), u, choose(END)),
                        (choose(BACK), u),
                        (choose(BACK), u, choose(END)),
                        (u, choose(END)),
                        (choose(start), u, l),
                        (choose(start), l, u),
                        (choose(BACK), u, l),
                        (u, choose(BRIDGE), choose(END)),
                        (u, choose(BACK)),
                        (choose(start), u),
                        (l, choose(BRIDGE), u),
                        (u, choose(a)),
                        (choose(start), u, choose(a)),
                        (choose(start), u, choose(END)),
                    ]
                )
            text = " ".join(row).split()
            if len(text) > 9 and rng.random() < 0.20:
                text.pop(rng.randrange(len(text)))
            if len(text) > 9 and rng.random() < 0.09:
                i = rng.randrange(1, len(text))
                text.insert(
                    i,
                    choose(
                        ["ну", "вот", "как бы", "если честно", "значит", "так сказать"]
                    ),
                )
            yield tag, " ".join(text)


def make(seed=9131, n=315):
    data = collect()
    catalog = scenes()
    for tag, (_, _, dev) in catalog.items():
        data.extend(("validation", "scene", tag, q) for q in dev)
    rows = []
    seen = set()

    def add(part, origin, tag, text):
        q = masked(text)
        if q in seen or len(q) < 2 or len(q.split()) > 28:
            return
        seen.add(q)
        rows.append((part, origin, tag, q))

    for part, source, t, q in data:
        if part == "validation":
            add(part, source, t, q)
    for tag, q in examples(catalog, seed, n):
        add("train", "expanded", tag, q)
    for q in negatives():
        add("train", "negated", "skip", q)
    for part, source, t, q in data:
        if source in {"noisy", "own", "massive", "alpaca", "ruqa", "saiga"}:
            if source == "noisy" and int(sha256(q.encode()).hexdigest()[:2], 16) > 122:
                continue
            if part == "train" and source in {"massive", "alpaca", "ruqa", "saiga"}:
                # Some random instructions are on-topic. Avoid reinforcing
                # explicit positives as refusals solely due to web origin.
                if re.search(
                    r"\b(?:не могу|дружб\w*|расстро\w*|тревож\w*|боюсь|экзам\w*|засну\w*|устал\w*|груст\w*|переживаю|как научиться|как лучше учить|навык\w*)\b",
                    q,
                ):
                    continue
            add(part, source, t, q)
    return rows


def manifest(rows):
    return {
        "counts": dict(Counter(f"{a}/{b}" for a, b, *_ in rows)),
        "total": len(rows),
        "hash": sha256(json.dumps(rows, ensure_ascii=False).encode()).hexdigest(),
        "train_by_class": dict(Counter(t for a, b, t, _ in rows if a == "train")),
        "mean_words": round(sum(len(r[-1].split()) for r in rows) / len(rows), 3),
    }


if __name__ == "__main__":
    r = make()
    print(manifest(r))
