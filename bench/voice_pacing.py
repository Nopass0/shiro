"""A paired test of quiet-frame selection in ordinary client streams.

A fixed set of new phrases covers consonant clusters, questions, spontaneous
emphasis, lists and longer sentences. The first 64 avoid punctuation inside
the utterance. The last 16 include authored pauses as a control. Short gaps
are not intrinsically better. Compare recognition, identity and articulation
alongside the duration of pauses, not a combined quality score.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
from pathlib import Path
from time import process_time

import numpy as np
import soundfile as sf

from bench.voice_challenge import score, verified_count
from bench.voice_clock import ROOT, digest
from bench.voice_links import boundary_stats, save
from bench.voice_noise import Judge
from bench.voice_quality import _level, _pauses
from shira.language import clean
from shira.mel_pacing import frame_count
from shira.mel_sampler import DesktopVoice

# Frozen before either version was run. Do not drop hard examples.
TEXT = (
    "Впереди у нас осталось ещё несколько довольно сложных задач.",
    "Неужели тебе удалось угадать название по одной лишь букве?",
    "По дороге к остановке я заметила на скамейке старую книгу.",
    "На этот раз мне удалось удержать мяч в пределах площадки!",
    "Кого именно из нашей команды ты хотел увидеть на этой фотографии?",
    "В ближайшую среду у тебя назначена встреча с новым преподавателем.",
    "Предлагаю продолжить с первой главы после небольшого перерыва.",
    "Удивительно приятно получить такое письмо в конце рабочего дня!",
    "Рядом с именем автора я поставлю номер последней редакции.",
    "Что мешает нам сразу отправить это письмо в папку с отчётами?",
    "Мне кажется верхнюю панель лучше оставить на прежнем месте.",
    "Получилось выбрать все нужные строчки с первой попытки!",
    "Мне нужно узнать у тебя правильное написание названия улицы.",
    "Похоже в соседнем окне осталась несохранённая версия проекта.",
    "Во втором документе пропущена последняя страница приложения.",
    "На свободном месте справа отлично поместится ещё одна таблица!",
    "Я положила твой рисунок рядом с остальными эскизами.",
    "А тебе было бы удобнее читать эту статью с самого начала?",
    "В тёмном углу справа видно несколько силуэтов на фоне стены.",
    "За этой дверью оказался совершенно невероятный пейзаж!",
    "Вчера у нас с тобой был очень похожий разговор.",
    "После проверки я нашла опечатку во второй половине адреса.",
    "Не стоит угадывать порядок этих чисел по первым двум строкам.",
    "У меня наконец получилось собрать середину из шести кусочков!",
    "Я не смогла определить причину такого резкого изменения.",
    "Как тебе удалось обойти охрану у самой входной двери?",
    "При желании можно сохранить эту часть записи в отдельный файл.",
    "Впервые наша команда выходит в финал городского турнира!",
    "Для проверки нужно повторить последнюю фразу в обычном темпе.",
    "Сначала попробуй перейти к элементу в правом углу окна.",
    "В крайнем столбце должны остаться номера всех заявок за вчера.",
    "Вот это да у нас настоящий праздник в середине недели!",
    "По всей видимости от нас ждут ответа ещё до конца дня.",
    "Есть ли у этого изображения более подробное описание?",
    "Перемести фигуру в соседнюю клетку по диагонали вниз.",
    "Даже на таком расстоянии удалось рассмотреть номер поезда!",
    "Это первый раз за неделю когда я вижу открытое окно.",
    "Оригинал документа уже находится в папке со старыми заявками.",
    "Скопируй заголовок из первого письма в начало новой страницы.",
    "Здесь целая коллекция фотографий из нашего летнего путешествия!",
    "Я оставлю этот вопрос до следующего занятия.",
    "Какая из этих двух картинок была первой в исходном наборе?",
    "Давай выберем вариант с тёмным текстом на светлом фоне.",
    "Похоже за поворотом открывается вид на огромную долину!",
    "По звуку в самом начале записи трудно узнать этот инструмент.",
    "Прежде всего нам стоит убедиться в точности измерений.",
    "Сейчас в верхней части списка отображаются вчерашние новости.",
    "Представляешь мне досталось сразу два места в первом ряду!",
    "Раньше мы сохраняли такие заметки в соседней вкладке браузера.",
    "А почему у этой строки номер другой страницы?",
    "К этому тексту можно добавить короткую подпись от руки.",
    "Победа в последнем раунде принесла нам ещё одно очко!",
    "Подписать эти фотографии можно в любой момент.",
    "Кажется в этом сообщении остались имена прежних участников.",
    "Сейчас попробую провести линию от угла до середины рисунка.",
    "Наконец в окно заглянуло солнце после целой недели дождей!",
    "Запасной вариант решения оказался гораздо проще первого.",
    "Которое из этих двух писем ты просил отложить на завтра?",
    "Нижняя часть страницы закрыта предупреждением об ошибке.",
    "Посмотри какой прекрасный вид открывается из нашей комнаты!",
    "Можешь отправить мне точный адрес для следующей встречи?",
    "Слева от входа пока не хватает двух одинаковых блоков.",
    "Осталось сравнить общее количество участников с прошлым годом.",
    "По ту сторону стены я нашла ещё один тайный проход!",
    "Пожалуйста, не закрывай это окно до завершения проверки.",
    "А ты помнишь, что именно мне нужно было найти в конце этой страницы?",
    "Можно начать отсюда, но для полной проверки понадобится ещё один пример.",
    "Как здорово, что ты заметил эту маленькую подсказку у самого края картинки!",
    "Если я правильно поняла, ты хочешь вернуть прежнее расположение значков?",
    "Это не тот документ, который мы с тобой рассматривали в начале разговора.",
    "Проверь, не изменилось ли название после последнего сохранения.",
    "Ох, какой большой у нас сегодня список дел!",
    "У меня есть идея. Попробуем повернуть этот фрагмент на четверть круга.",
    "Странно. Почему здесь снова появилось прежнее значение?",
    "Понимаю, за что ты переживаешь. Давай вместе проверим последние изменения.",
    "Красота! На этот раз удалось удержать равновесие на узком мостике!",
    "Когда закончится загрузка, я смогу сравнить подписи в начале и в конце таблицы.",
    "Прежде чем закрыть письмо, проверь, что нужный файл действительно прикреплён.",
    "Я прочту первые два предложения, а потом ты решишь, стоит ли продолжать.",
    "Ура! Впервые за весь день все недостающие детали нашлись у меня под рукой!",
)
STYLES = (
    "calm",
    "curious",
    "neutral",
    "playful",
    "neutral",
    "serious",
    "focused",
    "joy",
)
RATES = (1.00, 0.88, 1.00, 1.09, 1.16, 0.95, 0.85)
TAGS = ("plain", "pacing")
RATE = 24000


def examples():
    for i, text in enumerate(TEXT):
        yield STYLES[i % len(STYLES)], text, RATES[(i * 5 + 3) % len(RATES)]


def repeat_count(text):
    """Adjacent duplicate whole words are one narrow proxy for repetition."""
    words = clean(text).split()
    return sum(a == b for a, b in itertools.pairwise(words))


def play(voice, style, text, rate):
    old = voice.synth._condition
    parts = []

    def trace(*args):
        answer = old(*args)
        count = frame_count(answer)
        removed = int(answer[0] - count) if len(answer) > 5 else 0
        parts.append((count, removed))
        return answer

    voice.synth._condition = trace
    try:
        start = process_time()
        stream = voice.stream(text, style=style, rate=rate)
        first = next(stream)
        first_time = 1000 * (process_time() - start)
        y = np.concatenate([first, *stream])
        elapsed = process_time() - start
    finally:
        voice.synth._condition = old
    if len(y) != 256 * sum(n - 1 for n, _ in parts):
        raise ValueError("emitted PCM length differs from predicted clock")
    return y, {
        "cpu_first": first_time,
        "cpu_rtf": elapsed * RATE / len(y),
        "duration": 1000 * len(y) / RATE,
        "removed": sum(k for _, k in parts),
        "hash": hashlib.sha256(y.tobytes()).hexdigest(),
    }


def render(a, prompts):
    checked = verified_count(
        [(s, t) for s, t, _ in prompts], ROOT, ROOT / "cl15/report.json"
    )
    voice = DesktopVoice(a.base, threads=1, pacing=False, final_clock=False)
    if voice.boundaries is None or not voice.clusters:
        raise ValueError("requires calibrated cl15 with boundaries")
    voice.fast_cpu = False
    list(voice.stream("Сейчас всё проверю."))
    work = a.work
    work.mkdir(exist_ok=True, parents=True)
    results = {tag: [] for tag in TAGS}
    for i, (style, text, rate) in enumerate(prompts):
        for tag in TAGS[:: 1 if i % 2 else -1]:
            voice.pacing = tag == "pacing"
            y, info = play(voice, style, text, rate)
            results[tag].append(info)
            sf.write(work / f"{i:02}-{tag}.wav", y, RATE, subtype="PCM_16")
        if (
            not results["pacing"][-1]["removed"]
            and results["pacing"][-1]["hash"] != results["plain"][-1]["hash"]
        ):
            raise ValueError("PCM changed outside selected silences")
        if i % 10 == 0:
            print("Rendered", i, flush=True)
    save(
        work / "raw.json",
        {
            "checked": checked,
            "source": voice.identity,
            "boundaries": digest(a.base / "voice_boundaries.npz"),
            "results": results,
        },
    )


def duplicate_frames(samples):
    """Count exact duplicate adjacent, non-silent 10 ms PCM blocks.

    This catches re-emitted buffers, not phonetic stutter. The second check
    below covers adjacent duplicate *words* as heard by one fixed decoder.
    """
    frames = samples[: len(samples) // 240 * 240].reshape(-1, 240)
    equal = np.all(frames[1:] == frames[:-1], axis=1)
    return int((equal & (np.abs(frames[1:].astype(np.int32)).max(1) > 100)).sum())


def assess(judge, prompt, y):
    x = y.astype("f") / 32768
    row = score(judge, prompt, x)
    row.update(boundary_stats(x, []))
    bins = _pauses(x, float(np.percentile(_level(x), 90)))["internal_pauses_ms"]
    for cutoff in (80, 120, 160, 200):
        durations = [b - a for a, b in bins if b - a >= cutoff]
        row[f"count_{cutoff}"] = len(durations)
        row[f"ms_{cutoff}"] = sum(durations)
    row["block_repeats"] = duplicate_frames(y)
    row["word_repeats"] = sum(
        max(0, repeat_count(row[k]) - repeat_count(prompt)) for k in ("hyp", "hyp_220")
    )
    row["error_sum"] = row["errors"] + row["errors_220"]
    return row


def audit(a, prompts):
    work = a.work
    raw = json.loads((work / "raw.json").read_text(encoding="utf-8"))
    results = raw["results"]
    judge = Judge(a.asr)
    for i, (_, text, _) in enumerate(prompts):
        cached = {}
        for tag in TAGS:
            record = results[tag][i]
            y, sr = sf.read(work / f"{i:02}-{tag}.wav", dtype="int16")
            key = hashlib.sha256(y.tobytes()).hexdigest()
            if key != record["hash"] or sr != RATE:
                raise ValueError("unexpected waveform")
            if key not in cached:
                cached[key] = assess(judge, text, y)
            record.update(cached[key])
        if i % 10 == 0:
            print("Scored", i, flush=True)
    raw["asr"] = digest(a.asr / "tone.onnx")
    save(work / "scored.json", raw)


SUMS = (
    "count_80",
    "count_120",
    "count_160",
    "count_200",
    "ms_80",
    "ms_120",
    "ms_160",
    "ms_200",
    "errors",
    "errors_220",
    "error_sum",
    "word_repeats",
    "block_repeats",
    "break_count",
    "clicks",
    "removed",
)
MEANS = (
    "longest_pause_ms",
    "duration",
    "local_st_p95",
    "f0_hz",
    "span_st",
    "timbre",
    "within",
    "hnr_db",
    "hnr_p10_db",
    "clipped_pct",
    "cpu_first",
    "cpu_rtf",
)


def comparison(results, ids):
    """Paired resampling of entire utterances. Include both views in one draw."""
    rows = {tag: [results[tag][i] for i in ids] for tag in TAGS}
    words = sum(row["words"] for row in rows["plain"])
    info = {"items": len(ids), "reference_words_per_view": words}
    rng = np.random.default_rng(37553)
    draws = rng.integers(0, len(ids), (10000, len(ids)))

    def compare(key):
        data = np.asarray(
            [[r.get(key) for r in rows[tag]] for tag in TAGS], dtype=float
        )
        usable = np.isfinite(data).all(0)
        if not usable.any():
            return None
        data[:, ~usable] = np.nan
        reducer = np.nansum if key in SUMS else np.nanmean
        first, second = reducer(data, axis=1)
        changes = (data[1] - data[0])[draws]
        if key not in SUMS:
            # Within-utterance speaker cosine needs two long windows. For
            # small subsets a draw can contain only the shorter utterances.
            changes = changes[np.isfinite(changes).any(axis=1)]
        if not len(changes):
            return None
        diff = reducer(changes, axis=1)
        interval = np.nanpercentile(diff, [2.5, 97.5])
        return [round(float(v), 6) for v in (first, second, second - first, *interval)]

    for key in SUMS + MEANS:
        info[key] = compare(key)
    info["cpu_first_p95"] = [
        round(float(np.percentile([row["cpu_first"] for row in rows[tag]], 95)), 3)
        for tag in TAGS
    ]
    return info


def report(a, prompts):
    raw = json.loads((a.work / "scored.json").read_text(encoding="utf-8"))
    results = raw.pop("results")
    changed = [i for i, r in enumerate(results["pacing"]) if r["removed"]]
    if not changed:
        raise ValueError("no selected gaps")
    # A different transcript of the last word can arise from the decoder's
    # shifted block alignment even when the waveform suffix is bit-identical.
    # Report all changed items with a different edit count, not only extrema.
    suffix = {}
    for i in changed:
        if results["pacing"][i]["error_sum"] == results["plain"][i]["error_sum"]:
            continue
        left, right = (
            sf.read(a.work / f"{i:02}-{tag}.wav", dtype="int16")[0] for tag in TAGS
        )
        n = min(len(left), len(right))
        indices = np.flatnonzero(left[-n:] != right[-n:])
        samples = n - 1 - int(indices[-1]) if len(indices) else n
        suffix[str(i)] = round(1000 * samples / RATE, 3)
    summary = {
        **raw,
        "threads": 1,
        "block": 64,
        "columns": [
            "plain",
            "pacing",
            "difference",
            "paired_lower_95",
            "paired_upper_95",
        ],
        "paired_resamples": 10000,
        "asr_views_ms": [0, 220],
        "identical_suffix_ms_on_different_error_count": suffix,
        "all": comparison(results, list(range(len(prompts)))),
        "simple": comparison(results, list(range(64))),
        "punctuation": comparison(results, list(range(64, len(prompts)))),
        "changed": comparison(results, changed),
        "examples": [
            {
                "index": i,
                "style": prompts[i][0],
                "speed": prompts[i][2],
                "removed_frames": results["pacing"][i]["removed"],
                "errors_both": [results[tag][i]["error_sum"] for tag in TAGS],
                "max_pause_ms": [results[tag][i]["longest_pause_ms"] for tag in TAGS],
            }
            for i in changed
        ],
    }
    save(a.out, summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--asr", type=Path, default=Path(".local/models"))
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("reports/voice_pacing.json"))
    args = parser.parse_args()
    prompts = list(examples())
    render(args, prompts)
    audit(args, prompts)
    report(args, prompts)


if __name__ == "__main__":
    main()
