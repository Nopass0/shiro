"""Free-running speech comparisons. No base checkpoints or generated samples in reports."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import soundfile as sf

from bench.hearing import edit
from bench.voice_continuity import Timbre, analyze, reference_data, unit
from shira.fast_nano import FastNano
from shira.hearing import Listener
from shira.language import clean

# Shared with the VITS check. The second group is reserved for verification.
EVAL = [
    "Как прошёл твой день?",
    "Я нашла ещё два окна. Какое из них открыть?",
    "Мне нужно немного времени, чтобы прочитать все письма.",
    "Предлагаю начать с самого простого.",
    "Ты можешь остановить меня в любой момент.",
    "В верхнем левом углу находится поле для поиска.",
    "Я Широ. Сегодня мы будем работать вместе.",
    "Давай перейдём к следующему вопросу.",
    "Посмотри, какая хорошая погода за окном!",
    "Сейчас я не слышу твой голос. Проверь микрофон.",
    "Сначала я выделю текст, а затем скопирую его.",
    "Отлично! У нас получилось с первой попытки.",
]
UNSEEN = [
    "Привет, меня зовут Широ. Что нового?",
    "Я слышала звонок, но не уверена, откуда он.",
    "В письме три вложения. Сохранить их в одну папку?",
    "Подожди, кажется, я поняла, в чём дело.",
    "Мне тоже нравится тихое утро, особенно после дождя.",
    "Я остановилась, потому что кнопка успела сместиться.",
    "После перерыва мы вернулись к задаче и нашли гораздо более простое решение.",
    "Чёрный конь защищает ладью, зато король остался один.",
    "Не спеши, я внимательно слушаю.",
    "Хм, ты ведь уже говорил об этом вчера?",
    "Как здорово, что ты всё-таки решил попробовать ещё раз!",
    "Окно приложения открыто. Теперь можно выбрать нужную вкладку.",
    "Слева внизу появились две маленькие стрелки.",
    "С первого раза мне не удалось разобрать твой вопрос.",
    "Ура, мы успели за минуту до начала встречи!",
    "Боюсь, это займёт чуть больше времени, чем я думала.",
]


def median(rows, key):
    vals = [r[key] for r in rows if r.get(key) is not None]
    return round(float(np.median(vals)), 5) if vals else None


def score(rows):
    errors = sum(r["errors"] for r in rows)
    words = sum(r["words"] for r in rows)
    return {
        "n": len(rows),
        "errors": errors,
        "words": words,
        "wer": round(errors / words, 5),
        "failures": sum(r["seconds"] == 0.0 for r in rows),
        "rtf": median(rows, "rtf"),
        "first_ms": median(rows, "first_ms"),
        "first95_ms": round(float(np.percentile([r["first_ms"] for r in rows], 95)), 2),
        "timbre": median(rows, "timbre"),
        "within": median(rows, "within"),
        "hz": median(rows, "pitch"),
        "span": median(rows, "span"),
        "p95step": median(rows, "p95step"),
        "longest_gap_ms": max(r["gap"] for r in rows),
        "hard_cuts": sum(r["hard_cuts"] for r in rows),
    }


def evaluate(
    voice,
    out,
    *,
    seed=920,
    texts=EVAL,
    style="neutral",
    warm=True,
    archive=Path("data/raw/voice2/voice.zip"),
    reference=None,
    settings=None,
    stream=False,
):
    pack = Path(".local/models")
    out.mkdir(exist_ok=True, parents=True)
    listener = Listener(pack, 1, with_events=False)
    judge = Timbre(Path("data/raw/camp.onnx"))
    ref, _ = reference_data(archive, ())
    embeddings = np.stack([judge.representations(x) for x in ref])
    centroid = np.stack([unit(x) for x in embeddings.mean(0)])
    if reference is not None:
        voice.ref = reference
        voice.reset()
    if settings:
        voice.settings = settings
    if warm:
        voice.prepare(style)
    rows = []
    for i, phrase in enumerate(texts):
        t = time.perf_counter()
        frames = []
        first = None
        fun = voice.stream if stream else voice.frames
        for block in fun(phrase, style=style, seed=seed + i):
            if first is None:
                first = time.perf_counter() - t
            frames.append(block)
        elapsed = time.perf_counter() - t
        pcm = np.concatenate(frames) if frames else np.zeros(0, dtype=np.float32)
        if pcm.dtype == np.int16:
            pcm = pcm.astype(np.float32) / 32768.0
        if not np.isfinite(pcm).all():
            raise ValueError("invalid audio samples")
        sr = getattr(voice, "sample_rate", 16000)
        elapsed_s = len(pcm) / sr
        fname = out / f"sample{i}.wav"
        sf.write(fname, pcm, sr)
        if sr != 16000 and len(pcm):
            from scipy.signal import resample_poly

            pcm = resample_poly(pcm, 16000, sr)
        hyp = (
            listener.transcribe(np.rint(np.clip(pcm, -1, 1) * 32767).astype("<i2"))
            if len(pcm) > 3200
            else ""
        )
        ref_text = clean(phrase).split()
        e = edit(ref_text, clean(hyp).split())
        row = {
            "i": i,
            "text": phrase,
            "heard": hyp,
            "errors": e,
            "words": len(ref_text),
            "seconds": round(elapsed_s, 3),
            "first_ms": round((first if first is not None else elapsed) * 1000, 2),
            "rtf": round(elapsed / elapsed_s, 5) if elapsed_s else None,
            "gap": 0,
            "hard_cuts": 0,
        }
        if len(pcm) > 3200:
            report = analyze(pcm, judge, centroid)
            p = report["pause"]
            row.update(
                timbre=report["timbre"]["reference_cos"],
                within=report["timbre"]["half_cos"],
                pitch=report["pitch"]["median_hz"],
                span=report["pitch"]["range_st"],
                p95step=report["pitch"]["p95_step_st"],
                gap=p["longest_ms"] or 0,
                hard_cuts=p["abrupt_dropouts"] + p["zero_runs_200ms"],
            )
        rows.append(row)
        print(i, hyp, e, row.get("timbre"), row.get("within"), flush=True)
    result = {
        "metrics": score(rows),
        "style": style,
        "seed": seed,
        "warm": warm,
        "settings": voice.settings,
        "rows": rows,
    }
    (out / "summary.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", "utf8"
    )
    print(result["metrics"], flush=True)
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument("model", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--style", choices=["neutral", "bright", "calm"], default="neutral")
    p.add_argument("--seed", type=int, default=920)
    p.add_argument("--settings", nargs=3, type=float)
    p.add_argument("--unseen", action="store_true")
    p.add_argument("--stream", action="store_true")
    a = p.parse_args()
    t = time.perf_counter()
    voice = FastNano(a.model, a.threads)
    print("startup", round(time.perf_counter() - t, 3), flush=True)
    texts = UNSEEN if a.unseen else EVAL
    evaluate(
        voice,
        a.output,
        seed=a.seed,
        texts=texts[: a.limit or None],
        style=a.style,
        settings=a.settings,
        stream=a.stream,
    )


if __name__ == "__main__":
    main()
