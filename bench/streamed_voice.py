"""Measure the actual Windows application synthesis path without an audio device."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from bench.nano import UNSEEN
from bench.voice_noise import Judge, aggregate
from shira.mel_sampler import DesktopVoice

PROMPTS = [
    ("playful", "А я уже нашла! Смотри, вот это письмо, прямо под курсором."),
    ("serious", "Стой, в таблице ошибка. Сейчас я проверю исходный файл."),
    ("curious", "Слушай, а ты помнишь, куда мы вчера сохранили отчёт?"),
    ("calm", "Я здесь. Всё в порядке, давай ещё раз, без спешки."),
    ("annoyed", "Ну вот, опять! Кто же так называет файлы?"),
    ("joy", "Ура, получилось! Теперь все суммы сходятся."),
    ("neutral", "Меня зовут Широ. Я умею смотреть на экран и работать с документами."),
    ("playful", "Ой, подожди. А если чуть левее? Ага, вот так!"),
    ("neutral", "Черновик готов. Отправлять его я не буду."),
    ("curious", "Можно я кое-что покажу? Тут две очень похожие кнопки."),
    ("focused", "Проверила ещё раз. Сумма в отчёте совпадает с итогом в таблице."),
    ("joy", "Ага! Нашла, где пряталась последняя строчка."),
    ("playful", "Привет! Я Широ. А тебя как зовут?"),
    ("sad", "Жаль, я так хотела успеть. Попробуем ещё раз?"),
    ("annoyed", "Да сколько можно? Подожди, я сама разберусь."),
    ("calm", "Я послушаю. Можешь говорить, когда будешь готов."),
]


class PreviousVoice(DesktopVoice):
    """Legacy client settings on a specified graph, for a paired comparison."""

    def __init__(self, base, threads=2):
        super().__init__(base, threads, articulation=False)

    def stream(self, *args, **kwargs):
        self.synth.settings["steps"] = 3
        condition = self.synth._condition

        def legacy(*params):
            self.synth.settings.update(phrasing=0.0, acting_gain=1.0)
            return condition(*params)

        self.synth._condition = legacy
        try:
            yield from super().stream(*args, **kwargs)
        finally:
            self.synth._condition = condition


def synthesize(net, style, text):
    started = perf_counter()
    blocks, instants = [], []
    for x in net.stream(text, mode=style):
        instants.append(perf_counter() - started)
        blocks.append(x)
    elapsed = perf_counter() - started
    x = np.concatenate(blocks).astype(np.float32) / 32768
    seconds = len(x) / net.sample_rate
    played = np.r_[0, np.cumsum(list(map(len, blocks)))[:-1]] / net.sample_rate
    # Smallest one-time playback buffer needed to avoid underruns on this trial.
    minimum = max(np.array(instants) - played)
    return x, {
        "first_ms": round(1000 * instants[0], 2),
        "required_ms": round(1000 * minimum, 2),
        "rtf": round(elapsed / seconds, 4),
        "audio_s": round(seconds, 3),
    }


def summary(rows):
    stats = aggregate(rows)
    for key in ("first_ms", "required_ms", "rtf"):
        v = [r[key] for r in rows]
        stats[key] = [round(float(np.percentile(v, f)), 4) for f in (50, 95, 100)]
    stats["audio_s"] = round(sum(row["audio_s"] for row in rows), 3)
    return stats


def run(args):
    import soundfile as sf

    cls = PreviousVoice if args.legacy else DesktopVoice
    started = perf_counter()
    net = cls(args.base, args.threads)
    report = {
        "source": net.identity,
        "load_ms": round(1e3 * (perf_counter() - started), 2),
        "legacy": args.legacy,
        "threads": args.threads,
        "timing": ["median", "p95", "maximum"],
        "method": "streaming PCM before audio device, warm engine. Offline T-One, CAM++ and signal proxies.",
        "results": {},
    }
    if args.sounds:
        args.sounds.mkdir(parents=True, exist_ok=True)
    synthesize(net, "neutral", "Так.")
    judge = Judge()
    for subset in args.subsets:
        prompts = PROMPTS if subset == "office" else [(subset, text) for text in UNSEEN]
        rows = []
        for i, (style, text) in enumerate(prompts):
            x, stats = synthesize(net, style, text)
            if args.sounds:
                sf.write(
                    args.sounds / f"{subset}-{i + 1:02d}-{style}.wav",
                    x,
                    net.sample_rate,
                )
            rows.append({"style": style, **judge.score(i, text, x), **stats})
        metrics = summary(rows)
        print(subset, json.dumps(metrics), flush=True)
        report["results"][subset] = {"summary": metrics, "rows": rows}
        args.report.parent.mkdir(exist_ok=True, parents=True)
        args.report.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--base", type=Path, required=True)
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--report", type=Path, required=True)
    p.add_argument("--legacy", action="store_true")
    p.add_argument("--sounds", type=Path)
    p.add_argument(
        "--subsets",
        choices=["office", "playful", "neutral"],
        nargs="+",
        default=["office", "playful", "neutral"],
    )
    run(p.parse_args())
