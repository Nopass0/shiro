"""Transfer of the trained word clock from aligned internal to final syllables.

Synthesize new Russian answers in full, including pauses and the fixed
utterance seed. Only the final-word option changes. The paired comparison
uses all prompts. A separate row reports the subset selected acoustically
without looking at recognition, pitch or speaker measurements.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import soundfile as sf

from bench.voice_challenge import verified_count
from bench.voice_clock import ROOT, digest
from bench.voice_links import save
from bench.voice_noise import Judge
from bench.voice_pacing import RATE, TAGS, assess, comparison, play
from shira.language import clean
from shira.mel_sampler import DesktopVoice

TEXT = (
    "У края поля я вижу маленькую калитку.",
    "Посмотри на верхний левый угол графика.",
    "Если захочешь, я помогу составить описание.",
    "По соседству с нашей базой выросли подсолнухи!",
    "Сначала мне показалось, что за дверью слышны шаги.",
    "Ни в одном из приложений нет такой настройки.",
    "Здесь не хватает имени пользователя.",
    "Кажется, мы нашли вход в старую крепость!",
    "Я посмотрела на подпись в самом низу документа.",
    "У нас ещё есть время до начала спектакля.",
    "Можно привести такой пример из обычной жизни.",
    "Эту партию я выиграла всего за несколько ходов!",
    "Мне хотелось бы сначала проверить все адреса.",
    "Письма без темы я оставила в общей папке.",
    "Обведи карандашом две соседние цифры.",
    "У каждой из этих картинок есть своя история!",
    "Утром я нарисовала на полях забавного кролика.",
    "В этой строке перепутаны название и фамилия.",
    "Чтобы вернуться обратно, нажми на значок корзины.",
    "Отсюда прекрасно видно все вершины!",
    "Доступен только фрагмент исходного сообщения.",
    "Снимок получился темнее обычного.",
    "Убери курсор с той части экрана, где находится стрелка.",
    "Сейчас на доске совершенно другая позиция!",
    "Голос на записи звучит немного тише музыки.",
    "В конце главы автор сделал неожиданное замечание.",
    "Из трёх документов только в одном остались примечания.",
    "А я думала, что это настоящий велосипед!",
    "В моём списке пока не хватает двух участников.",
    "Похоже, что файл уже загружен в хранилище.",
    "К сожалению, эту картинку нельзя повернуть без потери качества.",
    "На этот раз я сразу узнала голос диктора!",
    "По субботам мы обычно слушаем пластинки.",
    "Всего на полке оказалось четыре одинаковые коробки.",
    "Я бы оставила здесь место для следующего рисунка.",
    "Забавно, что под этой маской оказалась белая кошка!",
    "Новый адрес я записала рядом с названием гостиницы.",
    "Кнопку можно найти по значку с изображением колокольчика.",
    "У меня есть две версии ответа на этот вопрос.",
    "Мы только что нашли ещё одну причину для радости!",
    "В нижнем углу окна появился маленький треугольник.",
    "Справа от фотографии осталась часть старого заголовка.",
    "Это письмо я получила в начале прошлого месяца.",
    "Похоже, в центре рисунка спрятана целая карта!",
    "Здесь можно оставить короткое сообщение для всей команды.",
    "У меня перед глазами список предстоящих мероприятий.",
    "После переноса в документе появились пустые страницы.",
    "Смотри, за рекой встала настоящая радуга!",
    "Попробуем начать с самой маленькой фигурки.",
    "В соседнем зале до сих пор продолжается репетиция.",
    "В верхней части таблицы отсутствует единица измерения.",
    "Получилось догнать лидера всего за пару секунд!",
    "Правая граница рисунка выходит за пределы листа.",
    "Пока ты говорил, я успела проверить окончание письма.",
    "Сохрани эту страницу в отдельной вкладке.",
    "Прекрасно, мы успели к самому началу выступления!",
    "Подозреваю, что в этом задании важен порядок действий.",
    "Первые две строчки я перенесла из другой таблицы.",
    "Прежде чем ответить, я ещё раз посмотрю на условия.",
    "Наконец все детали сложились в одну картину!",
    "На фоне слышно, как кто-то закрывает окно.",
    "Левая часть слова покрыта тёмной полосой.",
    "Мы можем продолжить с предыдущей позиции.",
    "Отлично, теперь на странице видно все объявления!",
    "У тебя получается открыть последнюю версию отчёта?",
    "Может быть, лучше вернуть исходное название?",
    "Что изображено в центре этого треугольника?",
    "С какой из двух глав мы начнём?",
    "Для следующего хода пригодится пешка.",
    "Записку на картинке кто-то оставил от руки.",
    "Мне осталось прочитать только одно слово.",
    "Я вижу, куда исчез последний ключ.",
    "Ты успел заметить номер на двери подъезда?",
    "Как тебе удалось добраться до самой вершины?",
    "Какой из этих вариантов тебе больше нравится?",
    "Сейчас на часах ровно восемь.",
    "Рядом с первой кнопкой находится пустое поле.",
    "Я умею менять размер этого окна.",
    "Не закрывай файл.",
    "Здесь в конце стоит знак вопроса.",
)
STYLES = (
    "calm",
    "focused",
    "neutral",
    "playful",
    "curious",
    "serious",
    "annoyed",
    "joy",
)
RATES = (0.87, 1.0, 1.08, 0.95, 1.14, 1.0, 1.0)


def examples():
    for i, text in enumerate(TEXT):
        yield STYLES[i % len(STYLES)], text, RATES[(3 * i + 1) % len(RATES)]


def run(args):
    prompts = list(examples())
    checked = verified_count(
        [(s, t) for s, t, _ in prompts], ROOT, ROOT / "cl15/report.json"
    )
    voice = DesktopVoice(args.base, threads=1, pacing=True, final_clock=False)
    if not voice.clusters or not voice.boundaries:
        raise ValueError("requires cl15 profiles")
    voice.fast_cpu = False
    list(voice.stream("Проверяю звук."))
    judge = Judge(args.asr)
    records = {tag: [] for tag in TAGS}
    work = args.work
    work.mkdir(exist_ok=True, parents=True)
    for i, (style, text, rate) in enumerate(prompts):
        cache = {}
        for tag in TAGS[:: 1 if i % 2 else -1]:
            voice.final_clock = tag == TAGS[1]
            y, info = play(voice, style, text, rate)
            sf.write(work / f"{i:02}-{tag}.wav", y, RATE, subtype="PCM_16")
            if info["hash"] not in cache:
                stats = assess(judge, text, y)
                last = clean(text).split()[-1:]
                stats["last"] = sum(
                    stats[key].split()[-1:] != last for key in ("hyp", "hyp_220")
                )
                cache[info["hash"]] = stats
            info.update(cache[info["hash"]])
            records[tag].append(info)
        if i % 5 == 0:
            print("Scored", i, flush=True)
    save(work / "scores.json", records)
    changed = [
        i
        for i, (a, b) in enumerate(zip(*records.values(), strict=True))
        if a["hash"] != b["hash"]
    ]
    if not changed:
        raise ValueError("no selected final words")

    def summarize(ids):
        report = comparison(records, ids)
        report["last_word_errors"] = [
            sum(records[t][i]["last"] for i in ids) for t in TAGS
        ]
        return report

    save(
        args.out,
        {
            "asr": digest(args.asr / "tone.onnx"),
            "source": voice.identity,
            "training_examples_checked": checked,
            "columns": [
                "pacing_only",
                "pacing_and_final_clock",
                "difference",
                "paired_lower_95",
                "paired_upper_95",
            ],
            "threads": 1,
            "block": 64,
            "utterance_bootstrap": 10000,
            "views_ms": [0, 220],
            "all": summarize(list(range(len(prompts)))),
            "changed": summarize(changed),
            "changed_indices": changed,
        },
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--asr", type=Path, default=Path(".local/models"))
    p.add_argument("--base", type=Path, required=True)
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--out", type=Path, default=Path("reports/voice_final.json"))
    run(p.parse_args())


if __name__ == "__main__":
    main()
