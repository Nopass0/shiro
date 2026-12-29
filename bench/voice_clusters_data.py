"""Build 48 private teacher prompts, interleaving four articulation problems.

Reuses the same approved voice anchor as the previous two supplements.
Only the input sentences, models and aggregate metrics are published.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from bench.voice_challenge import canonical, verified_count
from bench.voice_clock import ROOT, digest
from bench.voice_diction_data import PROMPTS, manifest
from bench.voice_release_data import CUES
from shira.articulation import ArticulatedFront
from shira.mel_stress import lookup

DATA = {
    "анна": [
        "Анна принесла ключи.",
        "Анна ждёт ответа.",
        "Анна прочла письмо.",
        "Анна готовит чай.",
        "Анна ищет сумку.",
        "Анна ждёт на улице.",
        "Анна пришла вовремя.",
        "Анна позвала брата.",
        "Анна ответила мне.",
        "Анна вышла из дома.",
        "Анна сейчас придёт.",
        "Анна нашла перчатки.",
    ],
    "открыла": [
        "Я открыла дверь.",
        "Я открыла почту.",
        "Я открыла газету.",
        "Я открыла вкладку.",
        "А я открыла книгу.",
        "Я открыла коробку.",
        "Я открыла не то.",
        "Вот я открыла файл.",
        "И я открыла кран.",
        "Я открыла карту.",
        "Я открыла ноутбук.",
        "Я открыла ящик.",
    ],
    "исправлю": [
        "Вернусь и исправлю.",
        "Ошибку исправлю.",
        "А я исправлю.",
        "Сейчас я исправлю.",
        "Найду и исправлю.",
        "И это исправлю.",
        "Сама исправлю.",
        "Тогда исправлю.",
        "Ну ладно, исправлю.",
        "Да, я всё исправлю.",
        "Утром исправлю.",
        "Позже исправлю.",
    ],
    "уголок": [
        "Я вижу уголок.",
        "А где уголок?",
        "Чей это уголок?",
        "Тут острый уголок.",
        "Верхний уголок.",
        "Маленький уголок.",
        "Левый уголок.",
        "Тихий уголок.",
        "Подогни уголок.",
        "Какой уголок?",
        "Красный уголок.",
        "Согни уголок.",
    ],
}


def build(anchor, accent, readings, source, reference, out):
    front = ArticulatedFront(accent)
    front.readings = lookup(readings)
    if front.readings is None:
        raise ValueError("missing ё profile")
    with np.load(anchor, allow_pickle=False) as z:
        template = manifest(
            z["voice"], json.loads(z["manifest"].tobytes()), front, seed=81567321
        )
    data = json.loads(template["manifest"].tobytes())
    rows = []
    for j in range(12):
        for word, phrases in DATA.items():
            text = phrases[j]
            t = front.stress(text)
            k = {
                "анна": "+анна",
                "открыла": "откр+ыла",
                "исправлю": "испр+авлю",
                "уголок": "угол+ок",
            }[word]
            if k not in t:
                raise ValueError(f"unexpected pronunciation of {word}")
            code = hashlib.sha256(
                (str(data["seed"]) + "/" + text).encode("utf8")
            ).hexdigest()
            frames = 146 if word in ("анна", "открыла") else 130
            rows.append(
                {
                    "id": code[:20],
                    "text": text,
                    "stress": t,
                    "source": "accent-4",
                    "frames": frames,
                    "seed": int(code[:7], 16),
                    "split": "train" if j < 9 else "valid",
                    "style": 0,
                }
            )
    data["speech"] = rows
    other = tuple(PROMPTS) + tuple(t for _, lines in CUES for t in lines)
    if {canonical(t) for t in other} & {canonical(r["text"]) for r in rows}:
        raise ValueError("overlap with preceding supplements")
    verified = verified_count(
        list(enumerate(r["text"] for r in rows)), source, reference
    )
    out.parent.mkdir(exist_ok=True)
    np.savez(
        out,
        manifest=np.frombuffer(
            json.dumps(data, ensure_ascii=False).encode("utf8"), dtype="u1"
        ),
        voice=template["voice"],
    )
    print({"checked": verified, "source": digest(anchor), "data": digest(out)})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--anchor", type=Path, default=Path("data/raw/voice2/batches.npz"))
    p.add_argument("--accent", type=Path, default=Path(".local/models/accent.bin"))
    p.add_argument("--readings", type=Path, default=Path("models/voice_stress.bin"))
    p.add_argument("--source", type=Path, default=ROOT)
    p.add_argument("--reference", type=Path, default=ROOT / "cl15/report.json")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    build(a.anchor, a.accent, a.readings, a.source, a.reference, a.out)


if __name__ == "__main__":
    main()
