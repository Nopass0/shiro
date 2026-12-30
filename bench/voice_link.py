"""Paired measurements on new dialogue and paragraph-length speech.

Synthesize the complete client stream. Record frame locations by observing
the prior's ordinary letter indices in the benchmark, without modifying them.
Each benchmark text is checked against all original cl15 training examples.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import soundfile as sf

from bench.voice_articulation import synthesize
from bench.voice_challenge import Judge, paired, score, summarize, verified_count
from bench.voice_clock import BASE, ROOT, digest
from bench.voice_continuity import levels, mono, pitch_track
from shira.articulation import lead
from shira.mel_dialogue import Dialogue
from shira.mel_profile import VoiceProfile
from shira.mel_sampler import DesktopVoice

# One expression per turn. The long cases also force at least one 112-character
# context rollover. No recording or reference text is used during synthesis.
DIALOGUE = (
    ("joy", "Ура, мы победили! Пойдём отмечать?"),
    ("playful", "Ого, а ты быстро учишься! Научишь меня так же?"),
    ("playful", "Ага, попался! Опять решил спрятаться в углу?"),
    ("calm", "Можешь закрыть глаза. Я тихонько дочитаю эту историю."),
    ("surprised", "Ой, какой пушистый! Как зовут твоего котёнка?"),
    ("annoyed", "Ну вот, опять опоздала! Теперь придётся ждать до вечера."),
    ("joy", "Смотри, мы успели вовремя! А я уже волновалась."),
    ("serious", "Остановись на минуту. Мне кажется, в письме перепутали адреса."),
    ("curious", "Правда? Мне тоже интересно, откуда он об этом узнал."),
    ("neutral", "Привет, меня зовут Широ. Чем займёмся сегодня вечером?"),
    ("focused", "Я открыла папку с фотографиями. Здесь три одинаковых снимка."),
    ("playful", "А картинка неплохая! Смотри, здесь даже радуга видна."),
    ("calm", "Можем вернуться к этому позже. Я пока подожду."),
    ("serious", "Сумма внизу не совпадает с итогом. Проверю остальные строки."),
    ("annoyed", "Как же я это пропустила! Ладно, ещё один раз."),
    ("neutral", "Фонари за окном уже погасли. В комнате стало совсем темно."),
    ("joy", "Ура! Нашлось последнее письмо, теперь список полный."),
    ("playful", "Да ладно, я пошутила. Конечно, давай ещё одну партию!"),
    ("calm", "Хорошо, я побуду рядом. Скажи, когда захочешь продолжить."),
    ("focused", "Записала встречу на четверг. Осталось уточнить номер комнаты."),
    ("curious", "Ты слышал эту мелодию раньше? Я пытаюсь вспомнить, где её играли."),
    ("neutral", "Пока мы искали дорогу, пошёл снег. Следы стали почти незаметными."),
    ("annoyed", "Опять всё исчезло. Попробую открыть старую копию."),
    ("sad", "Жаль, что ты уходишь. Я хотела показать тебе ещё кое-что."),
    ("joy", "Неужели всё готово? Здорово, тогда можно отдохнуть!"),
    ("surprised", "Ого, здесь целый город! Сколько времени ты его строил?"),
    ("playful", "Ага, вот ты где! Я тебя повсюду искала."),
    ("focused", "Я отметила важные письма. Сначала посмотри на самое верхнее."),
    ("serious", "Предупреждаю, это займёт несколько минут. У тебя есть время?"),
    ("neutral", "Ветер стих. На воде остались только мелкие круги от дождя."),
    ("calm", "Я здесь. Говори потише, если тебе так спокойнее."),
    ("joy", "Ура, она поехала! Теперь надо научиться поворачивать."),
)
PARAGRAPHS = (
    (
        "playful",
        "Вот и моя очередь. Давай начнём с самого интересного! Видишь маленькую деталь у края картинки? Если повернуть её вправо, получится крыша дома.",
    ),
    (
        "focused",
        "Я собрала документы за прошлую неделю. В двух таблицах отличаются даты, а в третьей не сходится сумма. Начну с первой и отмечу строки, которые нужно проверить.",
    ),
    (
        "neutral",
        "К вечеру на берегу стало тихо. Прямо перед нами стоял старый маяк, и наверху уже горел свет. Вдалеке послышался гул мотора, затем из тумана выплыла лодка.",
    ),
    (
        "serious",
        "Проверим ещё раз, кому адресовано это сообщение. В списке два человека с одинаковой фамилией. Если выбрать неправильный адрес, письмо попадёт к другому человеку.",
    ),
    (
        "calm",
        "Послушай, как за окном шумят деревья. Мы можем просто посидеть здесь, никуда не торопясь. А если захочешь поговорить, расскажи мне, как прошёл твой день.",
    ),
    (
        "joy",
        "У нас получилось! Я даже не ожидала, что мы справимся так быстро. Помнишь, сколько времени ушло в прошлый раз? А теперь осталось убрать лишние детали и сохранить картинку.",
    ),
    (
        "annoyed",
        "Погоди, я случайно открыла вторую копию. Обидно, ведь я уже всё проверила! Сейчас закрою лишнее окно, найду нужную версию и начну с того места, где остановилась.",
    ),
    (
        "curious",
        "Интересно, почему здесь столько разных ключей? Один подходит к двери, второй открывает маленький ящик в углу. А третий, кажется, от того самого сундука под лестницей.",
    ),
)


# Written after freezing the voicing-weighted glide function.
CHECK = (
    ("joy", "Ура, получилось ровно! Ты видел, как я это сделала?"),
    ("playful", "Ого, как ты догадался? А я хотела устроить сюрприз."),
    ("playful", "Ага, уже вижу! За цветами стоит маленькая коробка."),
    ("calm", "Закрой глаза на минутку. Представь, как волны касаются берега."),
    ("focused", "Обрати внимание на даты. В соседней колонке указан другой месяц."),
    ("neutral", "По дороге домой мы зашли в булочную. Там пахло корицей и яблоками."),
    ("serious", "В этой версии есть ошибка. Вернись на предыдущую страницу."),
    ("surprised", "Ой, откуда столько писем? Ещё вчера здесь было пусто!"),
    ("joy", "Как хорошо, что ты пришёл! Я хотела поделиться новостью."),
    ("annoyed", "Да что же такое! В третий раз открывается пустое окно."),
    ("curious", "Ты тоже слышишь этот скрип? Кажется, кто-то идёт по лестнице."),
    ("calm", "Я тут. Мне очень интересно, что ты скажешь дальше."),
    ("neutral", "Луна уже поднялась. Вдали за рекой виднелись огни города."),
    ("playful", "Давай я попробую угадать! Ты опять спрятал подарок под подушкой?"),
    ("annoyed", "Нет, подожди. Так мы просто вернёмся в начало."),
    ("serious", "Нашла разницу между отчётами. В одном из них не хватает двух строк."),
    ("focused", "Курсор стоит рядом с заголовком. Выделяю первую строчку."),
    ("playful", "Тише, я почти у цели! Ещё чуть-чуть, и пазл готов."),
    ("joy", "Ура! У нас теперь есть целый день, чтобы всё посмотреть."),
    ("calm", "Давай посидим в тишине. Если захочешь, я расскажу тебе сказку."),
    ("neutral", "Старый мост качался на ветру. С берега за нами наблюдала ворона."),
    ("playful", "Ого, даже так! Может, попробуем сыграть ещё раз?"),
    ("sad", "Печально, что так получилось. Давай попробуем всё исправить."),
    ("surprised", "Подумать только! Ты ведь собрал её без единой подсказки."),
    ("joy", "Какая красота! Мне нравится, как блестит снег на солнце."),
    ("annoyed", "Ну и куда она пропала? Только что была под рукой."),
    (
        "serious",
        "Сначала сохраним исходный файл. Если что-то пойдёт не так, вернёмся к нему.",
    ),
    ("focused", "Осталось три непрочитанных сообщения. Начну с самого раннего."),
    ("curious", "Что же здесь написано? Мне кажется, это старинная карта."),
    ("calm", "Я рада, что ты вернулся. Всё в порядке?"),
    (
        "playful",
        "Ага, теперь понятно. Ты специально оставил мне самый сложный кусочек!",
    ),
    (
        "neutral",
        "За стеной кто-то разговаривал вполголоса. Затем в коридоре хлопнула дверь.",
    ),
)
LONG_CHECK = (
    (
        "playful",
        "Сейчас кое-что покажу. Вот здесь у картинки немного не хватает цвета, а если добавить капельку синего, получится настоящее море! Как тебе такая идея?",
    ),
    (
        "focused",
        "Сначала я разберу файлы по датам. Затем открою последний документ и сверю его с таблицей. Если найду расхождения, выделю их и покажу тебе перед отправкой.",
    ),
    (
        "calm",
        "Ты можешь рассказать мне об этом, когда будешь готов. А пока давай лучше откроем окно, послушаем дождь и просто немного отдохнём. Я буду рядом.",
    ),
    (
        "neutral",
        "Друзья вышли на поляну и остановились перед маленьким домом. Под крышей сидела сова. Увидев гостей, она расправила крылья и поднялась высоко над лесом.",
    ),
    (
        "annoyed",
        "Нет, я не согласна. Мы уже проверили эту папку, и нужного файла там нет. Давай попробуем поискать его по названию в списке последних документов.",
    ),
    (
        "serious",
        "Не спеши с ответом. Я заметила, что автор письма просит передать ему личные данные. Давай сначала выясним, кто его отправил и для чего ему эта информация.",
    ),
    (
        "joy",
        "Представляешь, сегодня мы закончили раньше всех! Осталось только посмотреть результат на большом экране. Я так рада, что мы успели до начала встречи.",
    ),
    (
        "curious",
        "А что будет, если повернуть эту часть вправо? Посмотри, линии по краям почти совпали. По-моему, надо поменять местами две детали в самом центре. Попробуем?",
    ),
)


# Additional test sentences written after selecting the peak transfer, initial
# accents and spread using LINK and CHECK. Keep them separate from both.
READING = (
    ("neutral", "Здравствуй, я Широ. С чего начнём в этот раз?"),
    ("calm", "Говори, я слушаю. Отложим работу на пару минут."),
    ("playful", "Слушай, а можно мне загадать желание? Только не смейся!"),
    ("focused", "Готово. Я отметила только те файлы, что ты назвал."),
    ("serious", "Стоп, вижу ошибку в расчётах. Нужно вычесть расходы за март."),
    ("joy", "Какая удача! Мы с тобой нашли недостающую деталь."),
    ("curious", "Тебе больше нравится так? Или вернуть прежний цвет?"),
    ("annoyed", "Опять пропал звук! Сейчас попробую в другом окне."),
    ("sad", "Печально всё это. Хочешь, я побуду рядом?"),
    ("neutral", "В саду стало тихо. Вечерний ветер принёс запах сирени."),
    ("surprised", "Ого, уже рассвело! А я и не заметила."),
    ("calm", "Можешь меня перебить. Я остановлюсь и выслушаю тебя."),
    ("joy", "Ура, получилось с третьей попытки! Смотри, как красиво."),
    ("playful", "Ага, теперь моя очередь. Дай хоть один раз угадать!"),
    ("focused", "Письмо за пятницу в архиве. Перенести его в новую папку?"),
    ("serious", "Вижу два похожих адреса. Давай уточним, какой из них верный."),
    ("curious", "Слышишь этот шум? Кажется, где-то рядом проехал поезд."),
    ("neutral", "Над рекой повис густой туман. На мосту зажглись фонари."),
    ("annoyed", "Ну и дела! Мы же только что исправили эту опечатку."),
    ("joy", "Давай ещё одну партию! Теперь я знаю, как защитить короля."),
    ("calm", "Отдохни немного. Я пока почитаю тебе вслух."),
    ("neutral", "Первой проснулась кошка. Она потянулась и спрыгнула на пол."),
    ("playful", "Как тебе моя идея? В этот раз я даже нарисовала схему!"),
    ("serious", "Отменила последнее действие. Проверь, всё ли на месте."),
)
LONG_READING = (
    (
        "focused",
        "В этой папке три таблицы за прошлый год. Я сверила последнюю из них с приложением к письму. В столбце справа не хватает двух строк.",
    ),
    (
        "neutral",
        "Когда я подошла к окну, снег уже перестал идти. На белой дорожке виднелись крошечные следы. Они вели от старой яблони прямо к крыльцу.",
    ),
    (
        "calm",
        "Я понимаю, почему ты сомневаешься. Давай сделаем небольшой перерыв, а потом спокойно вернёмся к этой задаче. Всё, что мы успели, уже сохранено.",
    ),
    (
        "playful",
        "Только посмотри, кто у нас тут! Этот маленький рыжий кот уже в третий раз пытается забраться в коробку. Как думаешь, в этот раз у него получится?",
    ),
    (
        "serious",
        "В письме сказано, что встречу перенесли на четверг. В календаре у тебя на это время назначен звонок. Хочешь, я подберу несколько свободных часов на той же неделе?",
    ),
    (
        "joy",
        "Представляешь, мы собрали всю картину без подсказок! Осталось найти подходящую рамку и поставить её на полку. А потом выберем следующую задачу.",
    ),
)
SUITES = {
    "link": (DIALOGUE, PARAGRAPHS),
    "check": (CHECK, LONG_CHECK),
    "reading": (READING, LONG_READING),
}


class Clock:
    def __init__(self, net):
        self.original = net.prior
        self.condition = net._condition
        self.records = []
        net._condition = self.capture
        net.prior = self

    def run(self, outputs, inputs):
        self.idx = inputs["indices"][0]
        return self.original.run(outputs, inputs)

    def capture(self, text, style, stop):
        result = self.condition(text, style, stop)
        if result is not None:
            plain = lead(text).replace("+", "")
            n = result[0]
            rows = self.idx[result[5]] if len(result) > 5 else self.idx[:n]
            spans = np.bincount(rows, minlength=len(plain))
            assert int(spans.sum()) == len(rows)
            self.records.append(
                (plain, spans, len(result) > 3 and result[3] is not None)
            )
        return result


def positions(records):
    """Locate sentence breaks, distinguishing decoder windows from punctuation."""
    offset = 0
    for index, (plain, spans, _) in enumerate(records):
        end = offset + np.cumsum(spans)
        for i, c in enumerate(plain[:-1]):
            if c not in ".!?" or plain[i + 1] != " ":
                continue
            frame = (end[i] - spans[i] + end[i + 1]) * 0.5
            yield float(frame), c, False
        offset = int(end[-1]) - 1
        if index + 1 < len(records):
            yield float(offset), plain[-1], True


def transitions(pcm, records):
    sig = mono(pcm, 24000)
    level, threshold = levels(sig)
    f = pitch_track(sig, threshold)
    voiced = np.flatnonzero(np.isfinite(f) & (f >= 120) & (f < 450))
    out = []
    for location, c, seam in positions(records):
        hop = round(location * 256 / 240 - 2)
        left = voiced[(hop - 65 <= voiced) & (voiced < hop)][-16:]
        right = voiced[(hop <= voiced) & (voiced < hop + 65)][:16]
        if min(len(left), len(right)) < 5:
            continue
        hz1, hz2 = float(np.median(f[left])), float(np.median(f[right]))
        out.append(
            {
                "kind": c,
                "rollover": seam,
                "ms": round(location * 256 / 24, 2),
                "left_hz": round(hz1, 2),
                "right_hz": round(hz2, 2),
                "step_st": round(12 * np.log2(hz2 / hz1), 3),
                "step_db": round(
                    float(np.median(level[right]) - np.median(level[left])), 3
                ),
                "unvoiced_ms": int(right[0] - left[-1] - 1) * 10,
            }
        )
    return out


def group(junctions):
    out = {}
    for label, items in {
        "all": junctions,
        "declarative": [r for r in junctions if r["kind"] in ".!"],
        "question": [r for r in junctions if r["kind"] == "?"],
        "rollover": [r for r in junctions if r["rollover"]],
    }.items():
        if not items:
            continue
        out[label] = {
            "n": len(items),
            **{
                k: np.percentile(np.abs([r[k] for r in items]), [50, 90])
                .round(3)
                .tolist()
                for k in ("step_st", "step_db", "unvoiced_ms")
            },
        }
    return out


def summary(rows):
    return {
        **summarize(rows),
        "junctions": group([q for r in rows for q in r["junctions"]]),
        "breaths": sum(r["breaths"] for r in rows),
    }


def contrast(a, b):
    # Keep whole utterances together when resampling paragraph junctions.
    result = paired(a, b)
    rand = np.random.default_rng(182)
    for field in ("step_st", "step_db", "unvoiced_ms"):
        diff = []
        for x, y in zip(a, b, strict=True):
            u, v = x["junctions"], y["junctions"]
            if not u or len(u) != len(v):
                continue
            diff.append(
                np.mean(
                    [abs(j[field]) - abs(i[field]) for i, j in zip(u, v, strict=True)]
                )
            )
        if diff:
            values = rand.choice(diff, (5000, len(diff))).mean(axis=1)
            result[field] = {
                "n": len(diff),
                "mean": round(float(np.mean(diff)), 4),
                "interval": np.percentile(values, [2.5, 97.5]).round(4).tolist(),
            }
    return result


def run(args):
    dialogue, paragraphs = SUITES[args.suite]
    all_cases = dialogue + paragraphs
    count = verified_count(all_cases, args.source, args.reference)
    agent = DesktopVoice(args.base, threads=1, calibrated=False, connected=False)
    agent.profile = VoiceProfile.load(args.profile, agent.identity)
    adapter = Dialogue.load(args.dialogue, agent.identity)
    if not adapter or not agent.profile:
        raise ValueError("matching graphs and profiles required")
    judge = Judge()
    clock = Clock(agent.synth)
    records = {"profile2": [], "profile3": []}
    if args.listen:
        args.listen.mkdir(parents=True, exist_ok=True)
    for i, (style, text) in enumerate(all_cases):
        for name in list(records)[:: 1 if i % 2 else -1]:
            agent.dialogue = adapter if name == "profile3" else None
            clock.records.clear()
            x, t = synthesize(agent, text, style)
            marks = transitions(x, clock.records)
            if args.listen:
                sf.write(
                    args.listen / f"{i + 1:02}-{name}.wav", np.pad(x, (0, 4800)), 24000
                )
            r = score(judge, text, x)
            records[name].append(
                {
                    "index": i + 1,
                    "style": style,
                    "text": text,
                    "junctions": marks,
                    "breaths": sum(b for _, _, b in clock.records),
                    **t,
                    **r,
                }
            )
        print(i + 1, style, len(marks), flush=True)
    report = {
        "suite": args.suite,
        "training_rows": count,
        "source": agent.identity,
        "profile2": digest(args.profile),
        "profile3": digest(args.dialogue),
        "sample_rate": 24000,
        "threads": 1,
        "rows": records,
    }
    for key, sl in (
        ("dialogue", slice(0, len(dialogue))),
        ("long", slice(len(dialogue), None)),
        ("all", slice(None)),
    ):
        a, b = [x[sl] for x in records.values()]
        report[key] = {
            "profile2": summary(a),
            "profile3": summary(b),
            "paired": contrast(a, b),
        }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(
        json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
    )
    print(json.dumps(report["all"], indent=2))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--suite", choices=tuple(SUITES), default="reading")
    p.add_argument("--base", type=Path, default=BASE)
    p.add_argument("--source", type=Path, default=ROOT)
    p.add_argument("--reference", type=Path, default=ROOT / "cl15/report.json")
    p.add_argument("--profile", type=Path, default=Path("models/voice_profile.npz"))
    p.add_argument("--dialogue", type=Path, default=Path("models/voice_dialogue.npz"))
    p.add_argument("--report", type=Path)
    p.add_argument("--listen", type=Path)
    args = p.parse_args()
    name = "recheck" if args.suite == "link" else args.suite
    if args.report is None:
        args.report = Path(f"reports/voice_link_{name}.json")
    run(args)


if __name__ == "__main__":
    main()
