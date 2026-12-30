"""Independent three-way test of sentence endings and rare preposition gaps.

All prompts below were frozen before any recording for this benchmark.
Each arm receives the identical text, style, rate, block size and seed.
Play through the desktop interface and score the complete 24 kHz output.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import soundfile as sf

from bench.voice_challenge import canonical, verified_count
from bench.voice_clock import ROOT, digest
from bench.voice_final import TEXT as FINAL
from bench.voice_links import save
from bench.voice_noise import Judge
from bench.voice_pacing import RATE, TAGS, assess, comparison, play
from bench.voice_pacing import TEXT as PACING
from shira.language import clean
from shira.mel_sampler import DesktopVoice

# 24 short answers with endings of different lengths, stress and inflection.
SHORT = (
    "Совпали все четыре подписи.",
    "Тут достаточно обычной скрепки.",
    "Справа от часов видна батарейка.",
    "Это старый снимок площади.",
    "Теперь поищу другие варианты.",
    "Красивые у тебя украшения!",
    "Куда же пропала обложка?",
    "Я заметила ошибку в названии.",
    "Получилось пять одинаковых квадратиков.",
    "Там ещё три фотографии.",
    "Я правильно узнала птицу?",
    "Можем продолжить после перерыва.",
    "Это письмо осталось без ответа.",
    "Строчка начинается с вопросительного знака.",
    "Мы закончили на третьей странице.",
    "В центре виднеется мельница.",
    "Встречу перенесли на понедельник.",
    "Не все согласны с решением.",
    "На стене висит карта острова.",
    "Спасибо за такое тёплое приветствие!",
    "Давай ещё раз послушаем выступление.",
    "Мне нравятся последние строчки.",
    "Так вот откуда эти голоса!",
    "Оставлю здесь пустую ячейку.",
)

# 24 practical prompts with no punctuation inside a sentence.
TASK = (
    "Я нашла подтверждение поездки среди непрочитанных сообщений.",
    "Завтра в это время у тебя начинается занятие по рисованию.",
    "Открою пока только первую страницу черновика объявления.",
    "По размеру мне больше всего подходит крайняя синяя деталь.",
    "Похоже твой старый адрес до сих пор хранится в контактах.",
    "Попробуй подержать камеру неподвижно ещё пару секунд.",
    "Так и задумано или мне вернуть первые две строчки обратно?",
    "До финиша осталось пройти через ворота и повернуть направо.",
    "Давай поменяем местами две самые длинные цепочки внизу.",
    "Сейчас просто выделю мышкой всё предложение целиком.",
    "Во второй части ты попросил меня запомнить три важных числа.",
    "По цвету легко отличить солнечную сторону от теневой.",
    "Я запишу название альбома вместе с именем исполнителя.",
    "Оба новых рисунка на первый взгляд совершенно одинаковые.",
    "Нам пригодится свободное место между первой и второй колонкой.",
    "Лишние запятые встретились только в первом абзаце письма.",
    "В следующий раз я начну с проверки последней страницы.",
    "Мне удалось собрать картинку без единственной подсказки!",
    "Хочешь сейчас услышать первые несколько секунд записи?",
    "Дальше нам придётся пожертвовать фигурой ради победы.",
    "Я попробую быстро найти все письма с похожим вложением.",
    "Похоже для входа понадобится подтверждение на телефоне.",
    "Ты можешь перебить меня в любой момент разговора.",
    "Попробуем пройти этот участок ещё быстрее!",
)

# 24 right prepositions in different forms, no explicit pauses.
JOINS = (
    "Мне удалось узнать у неё точную дату следующей встречи.",
    "Я могу проверить у кого сейчас хранится оригинал.",
    "Придётся переспросить у ребят адрес нашей новой студии.",
    "Нужно забрать у соседа запасные ключи от машины.",
    "Можно остаться у окна и продолжить читать книгу.",
    "Мне удалось получить у организаторов подробную схему зала.",
    "Первую строку лучше перенести в самую верхнюю ячейку.",
    "Запишу эту заметку в отдельный файл на рабочем столе.",
    "Переместить отчёт в другую папку после проверки?",
    "Сможешь поставить курсор на первое слово второй строки?",
    "Я уже заменила длинный заголовок на короткий.",
    "На следующем шаге нужно нажать на значок у часов.",
    "Давай напомним о встрече за полчаса до начала.",
    "Я проверю расходы за последние три месяца.",
    "В конце я добавлю подпись под каждым рисунком.",
    "Уголки легко отличить по двум прямым сторонам.",
    "Сравним эти две строки по количеству символов.",
    "Ты хотел начать с короткого рассказа о путешествии.",
    "Давай отделим билеты от обычных писем.",
    "Понадобится ещё одна копия для второй команды.",
    "Я попробую догадаться по первым трём буквам.",
    "Сложить эти кубики в длинную дорожку?",
    "К концу дня я вернусь к нашему вчерашнему разговору.",
    "На этот раз я собрала картину из тридцати частей!",
)

# 24 controls with punctuation, accents, reactions and multi-clause delivery.
CONTROL = (
    "Да, конечно, я помню твой вопрос.",
    "Вот это да! Мы успели к самому началу.",
    "Подожди, пожалуйста, я ещё не дочитала последнее слово.",
    "Ой, здесь же есть кнопка возврата!",
    "Давай проверим, все ли готовы к началу занятия.",
    "Листай чуть медленнее, я хочу рассмотреть детали.",
    "Секунду. Откуда взялась ещё одна строка?",
    "Отлично, теперь посмотрим на вторую картинку!",
    "Честно говоря, я сомневаюсь в результате.",
    "Я закончу здесь, а ты пока выбери следующую задачу.",
    "Нашла! Вот та самая заметка про поездку.",
    "Угу, вижу, как меняется цвет.",
    "Слева сад, справа озеро, а дальше лес.",
    "Ты сказал, что вернёшься к обеду?",
    "Сначала казалось, что дорога ведёт прямо к мосту.",
    "Я заметила, что у нижней строки изменился размер.",
    "Нажми́ на стрелку у пра́вого кра́я.",
    "Оста́лось собра́ть после́дние дета́ли.",
    "Прове́рю у входа нали́чие биле́тов.",
    "Дава́й перейдём к второ́му приме́ру.",
    "На э́той странице я ви́жу не́сколько описа́ний.",
    "Сейча́с вы́делю на схе́ме ме́сто встре́чи.",
    "Нам удало́сь закончи́ть ра́ньше сро́ка!",
    "Я могу́ откры́ть отчёты за про́шлый ме́сяц.",
)

STYLES = (
    "neutral",
    "focused",
    "calm",
    "playful",
    "curious",
    "serious",
    "joy",
    "annoyed",
)
RATES = (1.0, 1.06, 0.96, 0.89, 1.0, 1.13, 1.0)
GROUPS = (SHORT, TASK, JOINS, CONTROL)


def examples():
    previous = {canonical(t) for t in FINAL + PACING}
    for j, group in enumerate(GROUPS):
        for i, text in enumerate(group):
            if canonical(text) in previous:
                raise ValueError("reused recording prompt")
            yield STYLES[(i + j) % len(STYLES)], text, RATES[(2 * i + j) % len(RATES)]


def signature(prompts):
    rows = json.dumps(prompts, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(rows.encode("utf-8")).hexdigest()


# Fixed with the prompts and delivery conditions, independently of waveforms.
SIGNATURE = "32f8c8fe42e14c0534275c17e10cf94ea7c3734414a2d1fcd5a7b3e3eaa05a82"
ARMS = ("baseline", "ending", "both")


def comparison_pair(records, left, right):
    data = dict(zip(TAGS, (records[left], records[right]), strict=True))
    ids = list(range(len(records[left])))
    changed = [i for i in ids if records[left][i]["hash"] != records[right][i]["hash"]]

    def compare(selected):
        row = comparison(data, selected)
        row["within_pairs"] = sum(
            all(
                data[key][i].get("within") is not None
                and math.isfinite(data[key][i]["within"])
                for key in TAGS
            )
            for i in selected
        )
        row["last_word_errors"] = [
            sum(data[key][i]["last"] for i in selected) for key in TAGS
        ]
        return row

    return {
        "arms": [left, right],
        "all": compare(ids),
        "changed": compare(changed) if changed else None,
        "changed_indices": changed,
    }


def report(header, records):
    result = {
        **header,
        "columns": [
            "left",
            "right",
            "difference",
            "paired_lower_95",
            "paired_upper_95",
        ],
        "utterance_bootstrap": 10000,
        "views_ms": [0, 220],
        "threads": 1,
        "block": 64,
        "effect_of_endings": comparison_pair(records, "baseline", "ending"),
        "effect_of_joins": comparison_pair(records, "ending", "both"),
        "combined": comparison_pair(records, "baseline", "both"),
    }
    edited = result["effect_of_joins"]["changed_indices"]
    removed = [i for i, r in enumerate(records["both"]) if r["removed"]]
    if edited != removed:
        raise ValueError("preposition condition changed a non-selected voice stream")
    if any(i >= 88 for i in result["combined"]["changed_indices"]):
        raise ValueError("changed a user-accented prompt")
    return result


def score(judge, text, y):
    # The voice interprets U+0301 as user input. The ASR has no stress
    # symbol and word segmentation treats the mark as a boundary.
    text = text.replace("\u0301", "")
    stats = assess(judge, text, y)
    last = clean(text).split()[-1:]
    stats["last"] = sum(stats[key].split()[-1:] != last for key in ("hyp", "hyp_220"))
    return stats


def run(a):
    prompts = list(examples())
    if signature(prompts) != SIGNATURE:
        raise ValueError("changed prompt or delivery")
    checked = verified_count(
        [(s, t) for s, t, _ in prompts], ROOT, ROOT / "cl15/report.json"
    )
    voice = DesktopVoice(a.base, threads=1, pacing=False, final_clock=False)
    if not voice.clusters or not voice.boundaries:
        raise ValueError("requires calibrated cl15 with boundaries")
    voice.fast_cpu = False
    list(voice.stream("Хорошо, давай начнём."))
    judge = Judge(a.asr)
    records = {key: [] for key in ARMS}
    a.work.mkdir(parents=True, exist_ok=True)
    header = {
        "prompts": SIGNATURE,
        "source": voice.identity,
        "training_examples_checked": checked,
        "boundaries": digest(a.base / "voice_boundaries.npz"),
        "asr": digest(a.asr / "tone.onnx"),
        "camp": digest(Path("data/raw/camp.onnx")),
    }
    # Rotate order to reduce timing bias. Cache only within a trial and
    # only after rendering each arm through the actual synthesis path.
    for i, (style, text, rate) in enumerate(prompts):
        k = i % 3
        order = ARMS[k:] + ARMS[:k]
        cache = {}
        for key in order:
            voice.pacing = "joins" if key == "both" else False
            voice.final_clock = "compressed" if key != "baseline" else False
            y, info = play(voice, style, text, rate)
            fingerprint = info["hash"]
            if fingerprint not in cache:
                cache[fingerprint] = score(judge, text, y)
                # Optional clips are de-duplicated by PCM hash. No examples
                # are written to the public report or to client assets.
                path = a.work / (fingerprint + ".wav")
                if a.audio and not path.exists():
                    sf.write(path, y, RATE, subtype="PCM_16")
            info.update(cache[fingerprint])
            records[key].append(info)
        if i % 8 == 7:
            print("Scored", i + 1, flush=True)
            save(a.work / "scores.json", {"header": header, "records": records})
    save(a.out, report(header, records))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--asr", type=Path, default=Path(".local/models"))
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--audio", action="store_true")
    parser.add_argument("--out", type=Path, default=Path("reports/voice_endings.json"))
    run(parser.parse_args())


if __name__ == "__main__":
    main()
