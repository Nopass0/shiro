"""Live graph challenge including the front end, not just isolated logits.

No transfer of a veto from one turn to the next. A response to a second
turn can therefore count as a failure when VAD splits a single sentence.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from bench.fleurs import recordings
from bench.race_calibrate import sha
from bench.race_logits import Replay
from bench.race_speech import SPEAKERS, speaker, synth
from shira.language import clean
from shira.race_ear import PHRASES, RaceEar, intent

VETO = (
    "Не смени ворота.",
    "Не поменяй цвет.",
    "Не меняй цвета.",
    "Не чередуй ворота.",
    "Нет, другой цвет не нужен.",
    "Не другой цвет.",
    "Не по очереди.",
    "Не оставь этот цвет.",
    "Нет, оставь всё.",
    "Не один цвет.",
    "Не надо по очереди.",
    "Сейчас не время менять ворота.",
    "Только не бирюзовые.",
    "Только не янтарные.",
    "Нет, не нужно чередовать.",
    "Не теперь, потом.",
    "Прошу не менять цвета.",
    "Не другой, этот.",
    "Не чередуй цвет.",
    "Не смени цвет.",
    "Не меняй ворота.",
    "Не оставь цвет.",
    "Не поменяй ворота.",
    "Не выбирай бирюзовые.",
)
DISTRACT = (
    "Череда цветов.",
    "Чередуй цветы в вазе.",
    "Одень Свету.",
    "Один свет.",
    "Поменяй свет.",
    "Другой свет.",
    "Выбери ворота на фото.",
    "Чередую цвета.",
    "По очереди отвечайте.",
    "Другие заботы.",
    "Поменяй нам счёт.",
    "По очереди в кассу.",
    "Сменив цвет.",
    "Поставь этот свет.",
    "Продай билеты.",
    "Сними ворота на камеру.",
    "Оставь отсвет.",
    "У тёти Светы.",
    "Смените ответ.",
    "А где ворота?",
)


class Stream(Replay):
    def consume(self, job):
        if job[0] == "start":
            job = job[:2] + (7,)
        super().consume(job)


def stream_speech(folder):
    rng = np.random.default_rng(79001)
    for key in SPEAKERS:
        engine = speaker(folder, key, False)
        for kind, lines in [
            ("veto", VETO),
            ("other", DISTRACT),
            ("valid", sum(PHRASES[4:], ())),
        ]:
            for line in lines:
                original = synth(engine, line, 1.065)
                for env in ("clean", "room"):
                    x = original
                    if env == "room":
                        # Small room simulation. Same talker and speed, reflection
                        # delayed 27 ms, broadband noise at 15 dB RMS SNR.
                        y = x.astype(np.float32)
                        y[432:] += y[:-432] * 0.31
                        y += rng.standard_normal(len(y)) * (np.std(y) * 10 ** (-0.75))
                        x = y.round().clip(-32767, 32767).astype("<i2")
                    yield kind + "-" + env, key, line, x
    for i, (name, text, pcm) in enumerate(recordings()):
        if i >= 300 and not any(p in clean(text) for g in PHRASES for p in g):
            yield "fleurs-full", name, "", pcm


def run(folder, weights, dest):
    dec = Stream()
    dec.decoder.ear = RaceEar(weights)
    results = {}
    failures = []
    for i, (part, who, phrase, x) in enumerate(stream_speech(folder)):
        target = intent(clean(phrase)) if part.startswith("valid-") else -1
        assert (target >= 4) == part.startswith("valid-")
        f = results.setdefault(
            part,
            {
                "n": 0,
                "split": 0,
                "stopped": 0,
                "repeat": 0,
                "true_raw": 0,
                "true": 0,
                "false_raw": 0,
                "false": 0,
            },
        )
        f["n"] += 1
        _, stopped, n, _ = dec.once(x, pre=10 + i % 9)
        f["stopped"] += int(stopped)
        f["split"] += int(n > 1)
        heard = [event for event in dec.events if event["event"] == "heard"]
        raw = [intent(clean(r["text"])) for r in heard]
        voted = [r.get("race_vote", a) for r, a in zip(heard, raw, strict=True)]
        f["repeat"] += int(9 in voted)
        for label, array in (("_raw", raw), ("", voted)):
            moves = [a for a in array if 4 <= a < 9]
            f["true" + label] += int(moves == [target])
            wrong = bool(moves and moves != [target])
            f["false" + label] += int(wrong)
            if wrong and not label:
                failures.append([part, who, phrase, [r["text"] for r in heard], voted])
        if i % 40 == 0:
            print(i, part, len(failures), flush=True)
    dest.write_text(
        json.dumps(
            {"net": sha(weights), "sets": results, "mistakes": failures},
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("piper", type=Path)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--weights", type=Path, default=Path("models/race_ear.npz"))
    args = parser.parse_args()
    run(args.piper, args.weights, args.dest)
