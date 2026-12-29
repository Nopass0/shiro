"""Adversarial spoken questions with plausible alternatives and playback.

Piper and Shiro are only signal generators. The caller fixes speaker, lists
and seed before recording. A transcript split into multiple turns is retained
for analysis but is never fused into a command to improve a score.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import wave
from pathlib import Path

import numpy as np

from bench.race_logits import Replay
from bench.race_speech import ASK, speaker, synth
from shira.duplex import BLOCK
from shira.language import clean

NEIGHBORS = (
    "Сколько пешек?",
    "Сколько шагов?",
    "Сколько рывков?",
    "Сколько мешков?",
    "Сколько прыжков осталось?",
    "Сколько пирожков?",
    "Сколько крючков?",
    "Сколько песков?",
    "Сколько флажков?",
    "Сколько кружков?",
    "Сколько пушков?",
    "Сколько рычагов?",
    "Сколько снежков?",
    "Сколько этажей?",
    "Сколько очков?",
    "Сколько осталось денег?",
    "Сколько ещё минут?",
    "Какая цепь?",
    "Какой свет?",
    "Какой совет?",
    "Какие работы?",
    "Какого цвета вода?",
    "Как успехи у Антона?",
    "Сколько раз упала?",
    "Куда спешишь?",
    "Выбирай поворот.",
    "Куда сейчас смотрю?",
    "Далеко ещё до дома?",
    "Сколько шагов до ворот?",
    "Какие повороты?",
)
SECOND = (
    "Сколько лотков?",
    "Сколько бросков?",
    "Сколько вошло?",
    "Сколько очков осталось?",
    "Сколько значков?",
    "Сколько зрачков?",
    "Сколько новых прыжков?",
    "Сколько платков?",
    "Сколько прыжков у меня?",
    "Сколько гудков?",
    "Сколько пинков?",
    "Сколько сейчас?",
    "Какие ворота выбрать?",
    "Кто сейчас бежит?",
    "Какой рассвет?",
    "Какие города?",
    "Что за цвет?",
    "Это какого цвета?",
    "Куда лежит?",
    "Сколько ещё спать?",
    "Как у всех?",
    "Сколько осталось мест?",
    "Далеко ещё идти?",
    "Куда сейчас летим?",
    "Сколько тачек?",
    "Какой ещё ответ?",
    "Сколько пешек осталось?",
    "Сколько белых пешек?",
    "Сколько сейчас шагов?",
    "Сколько жучков?",
)


NOVEL = (
    "Куда уедешь?",
    "Какие болота?",
    "Какая погода?",
    "Какой след?",
    "Какие сорта?",
    "Какие вороны?",
    "Какого цвета борода?",
    "Куда полезешь?",
    "Сколько уголков?",
    "Сколько пирогов?",
    "Сколько языков?",
    "Сколько прожил?",
    "Сколько кругов?",
    "Сколько платежей?",
    "Сколько проводов?",
    "Сколько стежков?",
    "Сколько стишков?",
    "Сколько корешков?",
    "Сколько пропусков?",
    "Сколько перешло?",
    "Сколько лет осталось?",
    "Сколько осталось дорог?",
    "Сколько часов осталось?",
    "Как соседи?",
    "Как дела у всех?",
    "Как успехи на работе?",
    "Сколько спортсменов прыгнуло?",
    "Куда сейчас бежать?",
    "Куда сейчас плывём?",
    "Сколько ещё шагать?",
    "Куда сейчас летишь?",
    "Далеко ещё до воды?",
)


def vits(sid):
    import torch

    from shira.pronounce import Pronouncer
    from shira.train_voice import base

    torch.set_num_threads(1)
    torch.manual_seed(90021 + sid)
    voice = base()
    p = Pronouncer(Path(".local/models/accent.bin"))

    @torch.inference_mode()
    def draw(text, scale):
        ids = torch.as_tensor(p.encode(text))[None, :]
        voice.speaking_rate = 1.0 / scale
        y = voice(input_ids=ids, speaker_id=sid).waveform[0].numpy()
        return np.rint(y * (21400 / max(np.abs(y).max(), 0.016))).astype("<i2")

    return draw


def channels(folder):
    with wave.open(str(folder), "rb") as f:
        if f.getnchannels() != 2 or f.getframerate() != 48000 or f.getsampwidth() != 2:
            raise ValueError("stereo fixture expected")
        data = np.frombuffer(f.readframes(f.getnframes()), "<i2").reshape(-1, 2)
    # The left bus contains the on-device assistant and never the other speaker.
    return data[:, 0].reshape(-1, 3).mean(1).astype(np.float32)


def run(args):
    root, held = args.root, args.held
    root.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(522001 + int(held))
    if args.speaker in ("vits0", "vits1"):
        draw = vits(int(args.speaker[-1]))
    else:
        source = speaker(args.models, args.speaker, False)

        def draw(text, speed):
            return synth(source, text, speed)

    alternatives = NOVEL if args.novel else SECOND if held else NEIGHBORS
    decoder = Replay()
    rows, tape = [], []
    ref = channels(args.ref)
    for rep, speed in enumerate(args.rates):
        for group, texts in (("ask", ASK), ("near", alternatives)):
            for i, text in enumerate(texts):
                original = draw(text, speed)
                level = rng.uniform(0.38, 0.93)
                start = int(rng.integers(4120, 12801))
                n = ((len(original) + start + BLOCK - 1) // BLOCK + 28) * BLOCK
                prompt = np.zeros(n, np.float32)
                prompt[start : start + len(original)] = original * level
                delay = int(rng.integers(750, 1720))
                offset = int(rng.integers(0, len(ref) - n))
                played = ref[offset : offset + n]
                captured = prompt + rng.normal(0, float(rng.uniform(6, 91)), n)
                gain = rng.uniform(0.12, 0.36)
                for lag, coef in [
                    (delay, 1),
                    (delay + 128, 0.27),
                    (delay + 390, -0.08),
                ]:
                    captured[lag:] += gain * coef * played[:-lag]
                audio = captured.round().clip(-32767, 32767).astype("<i2")
                decoder.front.cancel()
                decoder.events.clear()
                decoder.splits.clear()
                decoder.tape.rows.clear()
                for a, b in zip(
                    audio.reshape(-1, BLOCK),
                    played.astype("<i2").reshape(-1, BLOCK),
                    strict=True,
                ):
                    decoder.front.packet(
                        a, b, playing=bool(np.max(np.abs(b.astype(np.int32))) > 250)
                    )
                heard = " ".join(
                    e["text"] for e in decoder.events if e["event"] == "heard"
                )
                stop = any(e["event"] == "stop" for e in decoder.events)
                scores = np.asarray(decoder.tape.rows, np.float32).reshape(-1, 35)
                rows.append(
                    [
                        f"{rep}-{group}-{i}.pcm",
                        group,
                        clean(text),
                        clean(heard),
                        int(stop),
                        len(decoder.splits),
                        len(scores),
                    ]
                )
                tape.append(scores)
                if len(rows) % 40 == 0:
                    print(args.speaker, len(rows), text, heard, flush=True)
    np.savez_compressed(
        root / "tape.npz", rows=np.asarray(rows), logits=np.concatenate(tape)
    )
    with args.ref.open("rb") as f:
        refhash = hashlib.file_digest(f, "sha256").hexdigest()
    provenance = {
        "voice": args.speaker,
        "speeds": args.rates,
        "held": held or args.novel,
        "novel": args.novel,
        "rows": len(rows),
        "echo_reference": refhash,
    }
    (root / "manifest.json").write_text(
        json.dumps(provenance, indent=2) + "\n", encoding="utf8"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--speaker", required=True)
    p.add_argument("--models", type=Path, default=Path("data/raw/piper"))
    p.add_argument("--rates", type=float, nargs="+", default=[0.94, 1, 1.08, 1.17])
    p.add_argument("--ref", type=Path, required=True)
    p.add_argument("--held", action="store_true")
    p.add_argument("--novel", action="store_true")
    run(p.parse_args())
