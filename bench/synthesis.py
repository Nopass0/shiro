"""Evaluate the deployed streaming ONNX synthesizer using a held-out recognizer
and a different speaker embedding model from the training criterion.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from bench.hearing import edit
from scripts.get_vision import download
from shira.hearing import Listener
from shira.language import clean
from shira.speech import Voice, session
from shira.train_voice import read_samples
from shira.voice_measure import fbank

TRIALS = [
    "Как прошёл твой день?",
    "Я нашла ещё два окна. Какое из них открыть?",
    "Мне нужно немного времени, чтобы прочитать все письма.",
    "Предлагаю начать с самого простого.",
    "Ты можешь остановить меня в любой момент.",
    "В верхнем левом углу находится поле для поиска.",
    "Я Шира. Сегодня мы будем работать вместе.",
    "Давай перейдём к следующему вопросу.",
    "Посмотри, какая хорошая погода за окном!",
    "Сейчас я не слышу твой голос. Проверь микрофон.",
    "Сначала я выделю текст, а затем скопирую его.",
    "Отлично! У нас получилось с первой попытки.",
]


def unit(x):
    return x / max(1.0e-8, np.linalg.norm(x))


def evaluate(
    folder, out, threads=2, reference=Path("data/raw/voice/voice.zip"), limit=12
):
    torch.set_num_threads(1)
    pack = Path(".local/models")
    out.mkdir(exist_ok=True, parents=True)
    path = Path("data/raw/camp.onnx")
    download(
        "https://huggingface.co/welcomyou/campplus-3dspeaker-200k-onnx/resolve/6265ff7af2a104d745b4389026ed9815c6c1c6ff/campplus_cn_en_common_200k.onnx",
        path,
        "dd1740aa1e1ffa3895f96aef2166b8af2bb2ad09c00769dd275ee36aef6a2a7f",
    )
    judge = session(path, 2)

    def embed(pcm):
        x = torch.tensor(pcm, dtype=torch.float32)
        frames = fbank(x[None]).numpy()
        return unit(judge.run(None, {judge.get_inputs()[0].name: frames})[0][0])

    ref = (
        np.stack(
            [
                embed(pcm)
                for rec, pcm in read_samples(reference)
                if rec["split"] == "valid"
            ]
        )
        if reference.exists()
        else None
    )
    centroid = unit(ref.mean(0)) if ref is not None else None
    target = (
        np.mean([v @ unit(ref.sum(0) - v) for v in ref]) if ref is not None else None
    )
    asr = Listener(pack, threads)
    t = time.perf_counter()
    net = Voice(folder, threads, pack / "accent.bin")
    startup = time.perf_counter() - t
    rows = []
    words = errors = 0
    for i, text in enumerate(TRIALS[:limit]):
        t = time.perf_counter()
        waves = []
        for part in net.stream(text, seed=920 + i):
            if not waves:
                first = time.perf_counter() - t
            waves.append(part)
        pcm = np.concatenate(waves)
        elapsed = time.perf_counter() - t
        secs = len(pcm) / 16000
        heard = asr.transcribe(pcm)
        a, b = clean(text).split(), clean(heard).split()
        errs = edit(a, b)
        errors += errs
        words += len(a)
        sf.write(out / f"sample{i}.wav", pcm, 16000)
        sim = (
            float(embed(pcm.astype(np.float32) / 32768.0) @ centroid)
            if centroid is not None
            else None
        )
        row = dict(
            text=text,
            heard=heard,
            words=len(a),
            errors=errs,
            seconds=secs,
            rtf=elapsed / secs,
            first_ms=round(first * 1000, 1),
            similarity=sim,
        )
        rows.append(row)
        print(heard, errs, sim, flush=True)
    first = [r["first_ms"] for r in rows]
    metrics = dict(
        threads=threads,
        phrases=len(rows),
        init_ms=startup * 1000,
        first_ms_p50=float(np.median(first)),
        first_ms_p95=float(np.percentile(first, 95)),
        rtf=float(np.median([r["rtf"] for r in rows])),
        errors=errors,
        words=words,
        wer=errors / words,
        similarity=float(np.mean([r["similarity"] for r in rows]))
        if centroid is not None
        else None,
        target_leave_one_out=float(target) if target is not None else None,
        reference="6 held-out phrases, CAM++ cosine. T-One greedy ASR. Synthetic speech only.",
    )
    print(json.dumps(metrics, ensure_ascii=False), flush=True)
    (out / "summary.json").write_text(
        json.dumps(dict(metrics=metrics, examples=rows), indent=2, ensure_ascii=False)
        + "\n",
        encoding="utf8",
    )
    return metrics


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", type=Path, default=Path(".local/models"))
    p.add_argument("--out", type=Path, default=Path("runs/synthesis"))
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--limit", type=int, default=12)
    a = p.parse_args()
    evaluate(a.model, a.out, a.threads, limit=a.limit)
