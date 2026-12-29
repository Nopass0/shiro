"""Create private speech inputs for supervised Russian word endings."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from bench.voice_challenge import canonical, verified_count
from bench.voice_clock import ROOT, digest
from bench.voice_diction_data import PROMPTS, manifest
from shira.articulation import ArticulatedFront

CUES = (
    (
        "края",
        (
            "У самого края.",
            "От края рамки.",
            "До края листа.",
            "Вдоль края поля.",
            "Не вижу края.",
            "По линии края.",
            "До края стола.",
            "Без левого края.",
        ),
    ),
    (
        "начнём",
        (
            "С фона начнём?",
            "Мы тут начнём?",
            "С письма начнём?",
            "Сперва начнём.",
            "С чего мы начнём?",
            "С угла начнём?",
            "С тебя начнём?",
            "С них и начнём.",
        ),
    ),
    (
        "искать",
        (
            "Как это искать?",
            "Кого там искать?",
            "Его надо искать.",
            "Где ещё искать?",
            "Пора искать.",
            "Их нужно искать.",
            "Что же искать?",
            "А где мне искать?",
        ),
    ),
    (
        "открытку",
        (
            "Я вижу открытку.",
            "Пишу открытку.",
            "Возьми открытку.",
            "Забыл открытку?",
            "Выбрал открытку.",
            "Мою открытку?",
            "Держи открытку.",
            "Читаю открытку.",
        ),
    ),
    (
        "спешки",
        (
            "Сидим без спешки.",
            "Пока без спешки.",
            "Никакой спешки.",
            "Да, без спешки.",
            "Могу без спешки.",
            "Иду без спешки.",
            "Делаю без спешки.",
            "Не надо спешки.",
        ),
    ),
    (
        "широ",
        (
            "Мой ник Широ.",
            "Я Широ, привет!",
            "Тебя ждёт Широ.",
            "А я Широ, да.",
            "Я Широ. Как ты?",
            "Широ на связи.",
            "Я Широ, слушаю.",
            "Зовут меня Широ.",
        ),
    ),
)


def build(anchor, accent, source, reference, out):
    front = ArticulatedFront(accent)
    # The second supplement deliberately keeps its original manual targets,
    # independent of the optional ё index on the playback side.
    front.readings = None
    with np.load(anchor, allow_pickle=False) as z:
        template = manifest(
            z["voice"], json.loads(z["manifest"].tobytes()), front, seed=756381
        )
    data = json.loads(template["manifest"].tobytes())
    seed = data["seed"]
    rows = []
    for j in range(8):
        for _, texts in CUES:
            sentence = texts[j]
            stress = (
                front.stress(sentence)
                .replace("кра+я", "кр+ая")
                .replace("самог+о", "с+амого")
                .replace("п+исьма", "письм+а")
                .replace("пол+я", "п+оля")
                .replace("п+ора", "пор+а")
                .replace("б+егу", "бег+у")
            )
            code = hashlib.sha256(
                (str(seed) + "/" + sentence).encode("utf8")
            ).hexdigest()
            rows.append(
                {
                    "id": code[:20],
                    "text": sentence,
                    "stress": stress,
                    "source": "accent-2",
                    "frames": 146,
                    "seed": int(code[:7], 16),
                    "split": "train" if j < 6 else "valid",
                    "style": 0,
                }
            )
    data["speech"] = rows
    if {canonical(t) for t in PROMPTS} & {canonical(r["text"]) for r in rows}:
        raise ValueError("overlap with first supplement")
    checked = verified_count(
        list(enumerate(r["text"] for r in rows)), source, reference
    )
    raw = np.frombuffer(json.dumps(data, ensure_ascii=False).encode("utf8"), dtype="u1")
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, manifest=raw, voice=template["voice"])
    print({"checked": checked, "source": digest(anchor), "data": digest(out)})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--anchor", type=Path, default=Path("data/raw/voice2/batches.npz"))
    p.add_argument("--accent", type=Path, default=Path(".local/models/accent.bin"))
    p.add_argument("--source", type=Path, default=ROOT)
    p.add_argument("--reference", type=Path, default=ROOT / "cl15/report.json")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    build(args.anchor, args.accent, args.source, args.reference, args.out)


if __name__ == "__main__":
    main()
