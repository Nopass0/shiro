"""Supervise the previous topic token, never its user text or a target move."""

from __future__ import annotations
from hashlib import sha256
from pathlib import Path
from random import Random

from shira.reply_tokens import TOPICS
from shira.affect import masked


def pivots():
    records = {}
    for line in Path("data/smalltalk_pivots.tsv").read_text("utf8").splitlines():
        if not line or line[0] == "#":
            continue
        key, *slots = line.split("|")
        assert key in TOPICS and len(slots) == 6
        records[key] = slots
    assert tuple(records) == TOPICS
    return records


def extra(seed):
    rng = Random(seed)
    pick = rng.choice
    for i, (topic, words) in enumerate(pivots().items()):
        state, outcome, referent, concern, goal, step = words
        for label, txt in [
            ("@done", f"получилось я {outcome} и теперь уже полегче"),
            ("@other", f"мне не подходит такой способ {goal} чем заменим"),
            ("@listen", f"{state} но решений от тебя не жду хочется выговориться"),
            ("@next", f"а после того как {step} посоветуешь какой шаг"),
            ("@why", f"какая тут связь между твоим предложением и тем как {goal}"),
            ("@easier", f"мне бы {goal} с минимумом усилий это сложно"),
            ("@doubt", f"что тогда если я в итоге {concern}"),
            ("@thanks", f"очень тебе признателен за помощь {referent}"),
        ]:
            yield ("validation", "link", label, txt, i)
        patterns = {
            "@done": [
                outcome,
                f"я {outcome}",
                f"смотри {outcome}",
                f"о {outcome} замечательно",
                f"{outcome} теперь всё в порядке",
                f"справился {outcome}",
                f"да {outcome} кажется сработало",
                f"действительно {outcome} а я сомневался",
                f"ух ты я {outcome}",
                f"взял и сделал это {outcome}",
                f"вышло со второй попытки {outcome}",
                f"получилось {outcome} можно выдохнуть",
                f"ну вот {outcome} так гораздо лучше",
                f"отлично {outcome}",
                f"слушай я {outcome} наконец-то",
                f"ура {outcome} получилось же",
                f"{outcome} и это помогло",
                f"угу {outcome} я рад",
            ],
            "@why": [
                f"и как твой совет поможет {referent}",
                f"почему после этого я смогу {goal}",
                f"почему {referent} лучше поступить именно так",
                f"а зачем мне делать это чтобы {goal}",
                f"{state} но почему именно так",
                f"при чём тут это если я хочу {goal}",
                f"каким образом это поможет {goal}",
                f"зачем это {state}",
                f"что это даст {referent}",
                f"это чтобы {goal} обоснуй",
                f"но я хочу {goal} в чём тут смысл",
                f"чем это помогает {referent}",
                f"как это связано {referent}",
                f"а как это вообще работает я хочу {goal}",
                f"{state} за счёт чего поможет твоя идея",
                f"почему ты так считаешь ведь {state}",
            ],
            "@doubt": [
                f"а если {concern}",
                f"а вдруг я {concern}",
                f"если {concern} то что тогда",
                f"боюсь что {concern}",
                f"и если я всё же {concern} что делать",
                f"как быть если я {concern}",
                f"{state} я переживаю что {concern}",
                f"но вдруг {concern}",
                f"а не получится так что {concern}",
                f"вообще-то я волнуюсь что {concern}",
                f"что мне делать если {concern}",
                f"а если всё равно {concern}",
                f"только боюсь что {concern}",
                f"ты уверена может я {concern}",
                f"не знаю у меня такое чувство что {concern}",
                f"но я же {concern}",
                f"а что если {concern}",
            ],
            "@other": [
                f"как ещё можно {goal}",
                f"а есть другой способ {goal}",
                f"есть ещё идеи {referent}",
                f"хочу {goal} как-нибудь по-другому",
                f"я уже так делал чтобы {goal} давай ещё вариант",
                f"как ещё {goal} давай без этого",
                f"а иначе {goal} можно",
                f"{state} есть ещё варианты",
                f"надо что-нибудь другое {referent}",
                f"так не выйдет {goal} предложи альтернативу",
                f"{state} а что ещё придумаешь",
                f"мимо как по-другому {goal}",
                f"другой пример {referent}",
                f"что ещё посоветуешь {referent}",
                f"предложи ещё что-нибудь чтобы {goal}",
                f"это не моё а есть что-то ещё {referent}",
            ],
            "@next": [
                f"{outcome} и что дальше",
                f"я {outcome} а теперь что",
                f"какой будет следующий этап {referent}",
                f"а потом как {goal}",
                f"что делать когда {step}",
                f"хорошо {step} а после",
                f"{outcome} продолжим",
                f"с чего тогда начать чтобы {goal}",
                f"а дальше как быть {referent}",
                f"ладно как теперь {goal}",
                f"и чем продолжить когда {step}",
                f"ну вот {outcome} и куда теперь",
                f"{outcome} дальше как поступить",
                f"расскажи продолжение {referent}",
                f"давай следующий шаг {referent}",
                f"и вот {step} что дальше",
                f"что потом когда {step}",
            ],
            "@easier": [
                f"можно попроще {referent}",
                f"есть вариант проще чтобы {goal}",
                f"как легче {goal}",
                f"а есть совсем простой способ {goal}",
                f"слишком сложно для меня {goal} так не получится",
                f"а можно {goal} как-то попроще",
                f"{state} но сил на такое нет давай что-то полегче",
                f"упрости задачу {referent}",
                f"а если совсем мало времени как {goal}",
                f"что здесь самое лёгкое {referent}",
                f"{state} но начнём с самого простого",
                f"у меня только пара минут как успеть {goal}",
                f"не осилю столько как {goal} за минуту",
                f"можно чуть покороче про то как {goal}",
                f"совсем нет сил как {goal} самым простым способом",
            ],
            "@listen": [
                f"просто послушай меня {state}",
                f"{state} но давай без рекомендаций",
                f"не надо сейчас подсказывать как {goal} просто побудь рядом",
                f"пока не надо говорить что делать {referent} я только поделиться",
                f"не надо советовать мне как {goal}",
                f"хочу выговориться ведь {state}",
                f"не жду советов {referent}",
                f"побудь со мной пока не надо про то как {goal}",
            ],
            "@thanks": [
                f"спасибо большое за помощь {referent}",
                f"благодарю тебя за подсказку {referent}",
                f"спасибо что помогла {goal}",
                f"мне важно было это услышать спасибо {state}",
                f"пасиб {referent} теперь ясно",
                f"благодарен тебе теперь я смогу {goal}",
                f"спасибо что поддержала {state}",
                f"понял спасибо за совет {referent}",
            ],
        }
        for label, lines in patterns.items():
            for n in range(len(lines) * 3):
                text = lines[n % len(lines)]
                if n >= len(lines):
                    text = (
                        pick(
                            [
                                "ну",
                                "знаешь",
                                "в общем",
                                "ещё вопрос",
                                "а",
                                "слушай",
                                "широ",
                                "так",
                                "ну вот",
                                "слушай сюда",
                                "да",
                                "окей",
                                "и вот",
                                "то есть",
                                "смотри",
                                "а вот",
                            ]
                        )
                        + " "
                        + text
                    )
                if n >= len(lines) * 2:
                    text = (
                        text
                        + " "
                        + pick(
                            [
                                "вот как-то так",
                                "ну ты поняла",
                                "наверное",
                                "ну вот",
                                "если честно",
                                "вот так",
                                "как-то так",
                                "в общем",
                                "что думаешь",
                            ]
                        )
                    )
                if n % 8 == 1:
                    text = text.replace("что ", "").replace(" то ", " ")
                yield "train", "link", label, text, i
        # A topic flag on its own does not license a continuation, e.g.
        # a switch to a different subject, a factual question or a tool.
        for left in [
            "скажи",
            "переведи",
            "хочу узнать",
            "выпиши из документа",
            "найди",
            "подскажи",
            "процитируй",
            "зачитай",
            "это не просьба",
            "сколько стоит",
            "какое правило",
            "что значит слово",
            "откуда ты знаешь",
            "кто сказал что",
            "кто может",
            "как пишется",
            "в какой стране",
            "в учебнике написано",
        ]:
            yield "train", "foil", "skip", left + " " + pick(words), i


def augment(rows, seed=3019):
    result = []
    seen = set()

    def add(item):
        part, src, label, text, i = item
        s = masked(text)
        if s in seen or not s or len(s.split()) > 28:
            return
        seen.add(s)
        # The integer to the right of '/' is an input feature, excluded
        # from the history in every runtime test. It is never an answer.
        result.append((part, src + "/" + str(i), label, s))

    for part, src, label, text in rows:
        key = int(sha256((str(seed) + text).encode()).hexdigest()[:12], 16)
        random_prior = key % len(TOPICS)
        prior = -1
        if label.startswith("@") and key % 10 != 0:
            prior = random_prior
        elif label == "skip" and key % 5 < 3:
            prior = random_prior
        elif label in TOPICS and key % 5 < 2 and TOPICS[random_prior] != label:
            prior = random_prior
        add((part, src, label, text, prior))
    for row in extra(seed):
        add(row)
    return result
