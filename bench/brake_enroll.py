"""Synthetic enrollment distinct from the test set. No actual personal data."""

from __future__ import annotations

import argparse
import json
from hashlib import sha256
from pathlib import Path

import numpy as np
import onnxruntime as ort

from bench.brake_prompts import WORDS
from bench.race_speech import speaker, synth

SPEAKERS = ("natasha", "dmitri", "denis")
NEAR = (
    "Сто",
    "Стул",
    "Стол",
    "Стойка",
    "Стопка",
    "С тобой",
    "Стон",
    "Столько",
    "Стойкий",
    "Что",
    "Стоит",
    "Сток",
)
CALLS = ("Широ", "Широ, пожалуйста", "Так", "Эй", "Всё", "Только", "Сейчас", "Широ, ну")
LONG = (
    "Стол слева",
    "Стойка справа",
    "Стопка бумаг",
    "Сто рублей",
    "С той стороны",
    "Столбик",
    "Стойкий цвет",
    "Столько же",
    "Столик",
    "Стоит подумать",
    "Не стой",
    "Не надо стоять",
    "Пятый стоп сигнал",
    "С тобой всё хорошо",
)
EXTRA = (
    "Я нашёл лист",
    "Пролистай",
    "Пожалуйста прочитай",
    "Дай подумать",
    "Сколько осталось",
    "Сколько стоит",
    "Здесь ещё",
    "Поменяй строку",
    "Продолжай",
    "Теперь вперёд",
)


def sentences():
    for n, w in enumerate(WORDS, 1):
        for rate, style in ((1.014, "."), (0.903, "!"), (1.19, "?")):
            yield "reference", w + style, rate, n
    for i, word in enumerate(NEAR):
        yield "distractors", word + ".", 0.962 + (i % 3) * 0.068, 0
    for i, call in enumerate(CALLS):
        for n, word in enumerate(WORDS, 1):
            yield "call", f"{call}, {word.lower()}!", 0.83 + i * 0.049, n
        for j in (0, 1):
            yield (
                "call",
                f"{call}, {LONG[2 * i % len(LONG) + j].lower()}.",
                0.862 + i * 0.052,
                0,
            )
    for i, w in enumerate(LONG + EXTRA):
        yield "call", w + ("!" if i % 3 else "."), 0.85 + (i % 5) * 0.073, 0


def enroll(folder, piper, previous):
    known = {}
    for name in ("train", "dev", "test"):
        for r in json.loads(
            (previous / name / "index.json").read_text(encoding="utf8")
        ):
            known[r["sha256"]] = r["voice"]
    for j, who in enumerate(SPEAKERS):
        ort.set_seed(17717+j)
        model = speaker(piper, who, False)
        rows = {}
        for i, (part, word, scale, k) in enumerate(sentences()):
            seq = synth(model, word, scale, noise=0.28)
            sig = sha256(seq.tobytes()).hexdigest()
            if part == "reference" and (
                sig in known or sig in [r["sha256"] for r in rows.get(part, [])]
            ):
                raise ValueError(f"Reference overlaps a probe {who} {i}")
            dest = folder / who / part
            dest.mkdir(parents=True, exist_ok=True)
            path = f"{who}-{i}.npy"
            np.save(dest / path, seq, allow_pickle=False)
            rows.setdefault(part, []).append(
                {
                    "label": k,
                    "voice": who,
                    "text": word,
                    "rate": scale,
                    "name": path,
                    "sha256": sig,
                    "overlap": sig in known,
                }
            )
        for part, items in rows.items():
            (folder / who / part / "index.json").write_text(
                json.dumps(items, ensure_ascii=False, indent=2) + "\n", encoding="utf8"
            )
            print(who, part, len(items), sum(r["overlap"] for r in items), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("previous", type=Path)
    p.add_argument("--piper", type=Path, default=Path("data/raw/piper"))
    args = p.parse_args()
    enroll(args.out, args.piper, args.previous)
