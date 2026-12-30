"""Paired cl15 playback on long, previously unseen Russian prompts.

These user-facing sentences omit internal punctuation intentionally. Compare
the exact same text and style with and without the optional pause ranker.
The renderer saves raw, unpadded PCM. T-One gets a second view displaced by
220 ms to test sensitivity to its packet boundaries. The two views of one
utterance are correlated, so bootstrap at the utterance level.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter, process_time

import numpy as np
import soundfile as sf

from bench.voice_articulation import asr, edit
from bench.voice_challenge import verified_count
from bench.voice_clock import ROOT, digest
from shira.hearing import Listener
from shira.language import clean
from shira.mel_boundaries import Boundaries
from shira.mel_pacing import frame_count
from shira.mel_sampler import DesktopVoice

RATE = 24000
VIEWS = {"base": 0, "pad": 5280}
TAGS = ("check-old", "check-new")

PROMPTS = {
    "held-mail": (
        "neutral",
        "Среди непрочитанных сообщений я нашла письмо от организатора встречи с просьбой заранее сообщить количество гостей и указать время прибытия каждого участника.",
    ),
    "held-mail2": (
        "focused",
        "Сначала посмотрю на список писем полученных утром от коллег и разложу их по отдельным папкам с названиями команд а потом покажу тебе результат на экране.",
    ),
    "held-grid": (
        "playful",
        "По краям картинки видны маленькие белые облака и несколько зелёных веточек которые я хочу положить рядом с изображением большого дерева в центре.",
    ),
    "held-grid2": (
        "curious",
        "Как ты думаешь получится ли у нас собрать все части этого большого пазла без исходной фотографии если сначала выбрать только детали с ровными краями?",
    ),
    "held-document": (
        "serious",
        "Пожалуйста сохрани текущую версию документа перед установкой новой программы для проверки написания иностранных слов и перевода заголовков.",
    ),
    "held-network": (
        "focused",
        "Проверка подключения к серверу займёт несколько секунд после чего можно будет вернуться в браузер и посмотреть содержимое личной папки.",
    ),
    "held-break": (
        "calm",
        "Я просто хотела напомнить тебе о коротком перерыве между занятиями чтобы ты успел отдохнуть и выпить стакан воды до начала следующего урока.",
    ),
    "held-game": (
        "joy",
        "За всю игру мне впервые удалось повернуть направо у большой башни и дойти до последней площадки с красным флагом раньше остальных участников!",
    ),
    "held-hear": (
        "curious",
        "Похоже кто-то за окном снова заводит машину а рядом на кухне тикают настенные часы и тихо разговаривают сразу несколько человек.",
    ),
    "held-camera": (
        "neutral",
        "Я всё ещё вижу на экране тот же самый заголовок но часть букв закрывает отражение лампы на внутренней поверхности защитного стекла.",
    ),
    "held-mark": (
        "playful",
        "Если хочешь я могу прямо сейчас обвести синим карандашом каждую строчку в которой нашлась хотя бы одна одинаковая цифра и показать тебе первую ошибку.",
    ),
    "held-memory": (
        "neutral",
        "В прошлый раз ты говорил о маленьком уютном кафе возле старой железнодорожной станции где по выходным можно попробовать особый пирог с яблоками.",
    ),
    "held-late": (
        "sad",
        "Мне жаль что тебе снова пришлось объяснять эту задачу с самого начала после вчерашнего разговора о переезде и смене расписания наших встреч.",
    ),
    "held-tease": (
        "surprised",
        "Неужели ты успел закончить весь маршрут через лес и переправиться на другой берег быстрее меня даже после остановки в маленьком посёлке?",
    ),
    "held-error": (
        "annoyed",
        "Я снова вижу на экране предупреждение о нехватке места на диске хотя после удаления временных файлов у нас оставалось больше половины свободного пространства.",
    ),
    "held-voice": (
        "neutral",
        "Попробуй произнести моё имя в начале длинного предложения и остановиться на пару секунд прежде чем продолжить рассказ о сегодняшних событиях в городе.",
    ),
    "held-pair": (
        "focused",
        "Проверю каждую строчку рабочего листа на совпадение номера договора с указанным в письме номером и отмечу все расхождения кроме тех которые уже были согласованы ранее.",
    ),
    "held-music": (
        "calm",
        "Сначала послушаем шум дождя за окном и пение птиц в саду а потом я расскажу тебе о том как меняется погода в горах после сильной грозы.",
    ),
    "held-lane": (
        "joy",
        "Кажется я наконец поняла как можно пройти этот участок дороги с узкими поворотами без единой остановки и при этом не задеть ограждение!",
    ),
    "held-friends": (
        "neutral",
        "Под первой фотографией написано что справа стоит Олег а слева от него возле открытой двери видна его одноклассница из соседнего дома.",
    ),
    "held-privacy": (
        "serious",
        "Перед тем как поделиться изображением рабочего стола с другими людьми стоит закрыть все окна с личными письмами и проверить настройки уведомлений.",
    ),
    "held-token": (
        "neutral",
        "Между первой и второй страницей большого документа мне удалось найти ровно одно упоминание названия нужного нам города и фамилии автора фотографии.",
    ),
    "held-help": (
        "curious",
        "Ты хочешь открыть последнюю сохранённую копию этой таблицы или лучше вернуться к тому варианту который мы вместе проверяли после обеда в понедельник?",
    ),
    "held-story": (
        "calm",
        "От маленькой станции на окраине города до сторожки у северного склона горы весь путь занимал больше двух часов даже в ясный летний день без сильного ветра.",
    ),
}


def gather(voice, style, text):
    """Record the real mel lengths, including any cue offset and taper."""
    pieces, chunks, elapsed, cpu = [], [], [], []
    old = voice.synth._condition

    def condition(value, kind, stop):
        args = old(value, kind, stop)
        n = frame_count(args)
        pieces.append(
            {
                "text": value,
                "n": (n - 1) * 256,
                "first": voice.synth.first,
                "batch": voice.synth.batch,
            }
        )
        return args

    voice.synth._condition = condition
    try:
        begin, used = perf_counter(), process_time()
        for chunk in voice.stream(text, style=style):
            elapsed.append((perf_counter() - begin) * 1000)
            cpu.append((process_time() - used) * 1000)
            chunks.append(chunk)
    finally:
        voice.synth._condition = old
    at = np.cumsum([0] + [len(c) for c in chunks[:-1]]) / 24
    y = np.concatenate(chunks)
    if len(y) != sum(p["n"] for p in pieces):
        raise ValueError("truncated output")
    return y, {
        "parts": pieces,
        "text": text,
        "style": style,
        "first": elapsed[0],
        "cpu_first": cpu[0],
        "required": max(elapsed - at),
        "cpu_required": max(cpu - at),
        "duration": len(y) / 24,
        "rtf": elapsed[-1] * 24 / len(y),
        "cpu_rtf": cpu[-1] * 24 / len(y),
        "cpu": cpu[-1],
        "wall": elapsed[-1],
    }


def rms(y):
    return float(np.sqrt(np.mean(y.astype("f") ** 2))) + 1e-9


def decibels(y, reference):
    return round(20 * np.log10(rms(y) / reference + 1e-12))


def quiet_ms(samples, reference):
    """5 ms blocks until the waveform exceeds 5.5% of utterance RMS."""
    window = 120
    part = samples[: len(samples) // window * window].astype("f").reshape(-1, window)
    loud = np.flatnonzero(np.mean(part**2, axis=1) > (reference * 0.055) ** 2)
    return int(loud[0]) * 5 if len(loud) else len(samples) // 24


def cuts(y, parts):
    reference, edge = rms(y), 0
    for part in parts[:-1]:
        edge += part["n"]
        before, after = y[max(0, edge - RATE) : edge], y[edge : edge + RATE]
        tail = quiet_ms(before[::-1], reference)
        lead = quiet_ms(after, reference)
        part.update(
            tail=tail,
            lead=lead,
            gap=tail + lead,
            last_rms_db=decibels(before[-480:], reference),
            next_rms_db=decibels(after[:480], reference),
            at=edge,
        )


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf8",
    )


def render(voice, folder):
    folder.mkdir(exist_ok=True, parents=True)
    rows = {}
    for key, (style, text) in PROMPTS.items():
        y, info = gather(voice, style, text)
        cuts(y, info["parts"])
        sf.write(folder / f"{key}.wav", y, RATE)
        rows[key] = info
    save(folder / "index.json", rows)
    return rows


def transcribe(ear, folder, rows):
    output = []
    for key, info in rows.items():
        x, sr = sf.read(folder / f"{key}.wav", dtype="float32")
        if sr != RATE or x.ndim != 1 or len(x) != sum(p["n"] for p in info["parts"]):
            raise ValueError("bad audio")
        ref = clean(info["text"]).split()
        row = {
            "text": info["text"],
            "key": key,
            "n": len(ref),
            "seconds": len(x) / RATE,
        }
        for view, shift in VIEWS.items():
            hypothesis = asr(ear, np.pad(x, (shift, 0)))
            row[view] = edit(ref, hypothesis.split())
            row[view + "hyp"] = hypothesis
        output.append(row)
        print(folder.name, key, row["n"], row["base"], row["pad"], flush=True)
    save(folder.with_name(folder.name + "-asr.json"), output)
    return output


def distribution(values):
    return {str(q): round(float(np.percentile(values, q)), 4) for q in (5, 50, 95)}


def summarize(rows, results):
    if set(rows) != set(PROMPTS) or [r["key"] for r in results] != list(PROMPTS):
        raise ValueError("incomplete speech run")
    parts = []
    examples = {}
    for row in results:
        key = row["key"]
        info = rows[key]
        style, text = PROMPTS[key]
        if (info["style"], info["text"], row["text"]) != (style, text, text):
            raise ValueError("wrong style or text")
        if not np.isclose(info["duration"], row["seconds"] * 1000, rtol=0, atol=1e-7):
            raise ValueError("duration mismatch")
        ends = info["parts"][:-1]
        parts.extend(ends)
        examples[key] = {
            "joins": [
                {k: e[k] for k in ("at", "last_rms_db", "tail", "lead", "gap")}
                for e in ends
            ],
            "words": row["n"],
            "errors": [row[k] for k in VIEWS],
        }
    n = sum(d["n"] for d in results)
    errors = [sum(d[k] for d in results) for k in VIEWS]
    return {
        "seconds": round(sum(d["seconds"] for d in results), 3),
        "joins": len(parts),
        "zero_tail": sum(p["tail"] == 0 for p in parts),
        "last_20ms_above_minus23db": sum(p["last_rms_db"] > -23 for p in parts),
        "joins_ms": distribution([p["gap"] for p in parts]),
        "last_20ms_rms_db": distribution([p["last_rms_db"] for p in parts]),
        "words": n,
        "errors": errors,
        "word_error_rate": [round(e / n, 5) for e in errors],
        "timing": {
            k: distribution([d[k] for d in rows.values()])
            for k in (
                "first",
                "cpu_first",
                "required",
                "cpu_required",
                "rtf",
                "cpu_rtf",
            )
        },
        "prompts": examples,
    }


def paired(left, right):
    errors = np.array(
        [[r[k] - l[k] for k in VIEWS] for l, r in zip(left, right, strict=True)]
    )
    words = np.array([l["n"] for l in left])
    draws = np.random.default_rng(608).integers(0, len(left), (10000, len(left)))
    per_utterance = errors.mean(1)
    changes = per_utterance[draws].sum(1) / words[draws].sum(1)
    return {
        "mean_error_rate_change": round(float(per_utterance.sum() / words.sum()), 5),
        "bootstrap_95": [
            round(float(v), 5) for v in np.percentile(changes, [2.5, 97.5])
        ],
        "better": int(np.sum(per_utterance < 0)),
        "worse": int(np.sum(per_utterance > 0)),
    }


def report(index, asr_rows, path, train):
    return {
        "scope": "24 authored long single sentences. Internal punctuation omitted. Single Linux CPU thread, competing load, warm process. No listening score. T-One text error at 0 and 220 ms, paired bootstrap over utterances.",
        "units": "Milliseconds for first packet and startup buffer (required), RTF=synthesis time / duration. cpu uses process time. Others use wall clock. Distribution keys are percentiles. Join locations are raw sample offsets at 24 kHz. Levels relative to utterance RMS.",
        "profile": digest(path),
        "cl15_prompts_checked": train,
        "baseline": summarize(index[0], asr_rows[0]),
        "candidate": summarize(index[1], asr_rows[1]),
        "candidate_minus_baseline": paired(*asr_rows),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--base",
        type=Path,
        required=True,
        help="cl15 desktop models including all current profiles",
    )
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--profile", type=Path, default=Path("models/voice_boundaries.npz"))
    ap.add_argument("--source", type=Path, default=ROOT)
    ap.add_argument("--out", type=Path, default=Path("reports/voice_boundaries.json"))
    args = ap.parse_args()
    checked = verified_count(
        PROMPTS.values(), args.source, args.source / "cl15/report.json"
    )
    voice = DesktopVoice(args.base, threads=1, boundaries=False)
    model = Boundaries.load(args.profile, voice.identity)
    if not voice.clusters or not model:
        raise ValueError("missing compatible profiles")
    list(voice.stream("Пора продолжить."))
    index = []
    for tag, profile in zip(TAGS, (None, model), strict=True):
        voice.boundaries = profile
        index.append(render(voice, args.work / tag))
    del voice
    ear = Listener(args.base, 1, with_events=False)
    scores = [
        transcribe(ear, args.work / tag, rows)
        for tag, rows in zip(TAGS, index, strict=True)
    ]
    save(args.out, report(index, scores, args.profile, checked))


if __name__ == "__main__":
    main()
