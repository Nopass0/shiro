"""Independent short, continuing and deceptive command suffixes. Synthetic VITS only."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from bench.brake_memory import samples
from bench.duplex import onset
from bench.race_queries import vits

IMPOSTORS = (
    "Стопка.",
    "Стойка.",
    "Столько.",
    "С топором.",
    "С топливом.",
    "Стопка чистых листов.",
    "Стопки пустые.",
    "Стопор.",
    "Стопорное кольцо.",
    "Стопы.",
    "Стопами.",
    "Стопа.",
    "Стойкость.",
    "Стойкий.",
    "Что там?",
    "Стол свободен.",
    "Стоимость.",
    "С той же.",
    "С той машиной.",
    "Стойло.",
    "Сколько?",
    "Сток.",
    "Стоит?",
    "Сто с лишним.",
    "Стопка книг!",
    "Стойка у двери.",
    "Сто пять.",
    "Стопа бумаг.",
    "Цвет стойкий.",
    "Стопку убери.",
    "Стойкая краска.",
    "Стоимость печати.",
    "Стопка полотенец.",
    "Стопки бумаги.",
    "Стойкий запах.",
    "Стопор сняли.",
    "Стол справа.",
    "Сто шагов.",
    "Стопку карт.",
    "Стопкой положи.",
)
HARD = (
    "Стоп кадр.",
    "Стоп сигнал горит.",
    "Стоп слово назови.",
    "Стоп, это пример.",
    "Стой, это цитата.",
    "Скажи стоп.",
    "Скажи стой.",
    "Не говори стоп.",
    "Кнопка стоп.",
    "На экране стоп.",
    "Не стой!",
    "Не нажимай стоп.",
)
PREFIX = ("Широ, стоп!", "Так, стой.", "Эй, стоп!", "Всё, стой!")


def prompts():
    for rate in (0.76, 0.93, 1.07, 1.23):
        for k in ("Стоп", "Стой"):
            for punctuation in ("!", ".", "?"):
                yield k.lower(), True, k + punctuation, rate
        for category, phrases in [
            ("prefix", PREFIX),
            ("suffix", IMPOSTORS),
            ("mention", HARD),
        ]:
            for phrase in phrases:
                yield category, category == "prefix", phrase, rate


def create(folder, sid):
    out = folder / f"vits{sid}"
    out.mkdir(parents=True, exist_ok=False)
    synth = vits(sid)
    seen = set()
    rows = []
    for n, (kind, label, phrase, rate) in enumerate(prompts()):
        pcm = synth(phrase, rate)
        sha = hashlib.sha256(pcm.tobytes()).hexdigest()
        if sha in seen:
            raise ValueError("duplicate signal")
        name = f"{n:03d}.npy"
        np.save(out / name, pcm, allow_pickle=False)
        rows.append(
            {
                "label": int(label),
                "kind": kind,
                "rate": rate,
                "name": name,
                "sha256": sha,
            }
        )
        seen.add(sha)
        if n % 40 == 0:
            print(n, len(pcm), flush=True)
    (out / "index.json").write_text(json.dumps(rows, indent=1) + "\n", encoding="utf8")
    print("done", len(rows))


def cases(folder):
    for sid in (0, 1):
        for row, x in samples(folder / f"vits{sid}"):
            yield (
                f"vits{sid}_" + row["kind"],
                bool(row["label"]),
                5120 + onset(x),
                np.pad(x, (5120, 8192 + (-len(x)) % 512)),
                None,
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("--voice", type=int, choices=(0, 1), required=True)
    args = p.parse_args()
    create(args.folder, args.voice)
