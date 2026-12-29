"""Build a small, reproducible Russian pronunciation supplement from local F5.

Use only the same synthetic voice anchor as the first cl15 shards. This script
writes a private prompt manifest. Nothing from that manifest is read at
runtime. Run scripts.speech_shards separately to generate and filter targets.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from bench.voice_challenge import verified_count
from bench.voice_clock import ROOT, digest
from shira.articulation import ArticulatedFront

PROMPTS = (
    "Сверю наши планы.",
    "Тихо светит маяк.",
    "Твой ферзь на доске.",
    "Лист для отчёта.",
    "Где теперь маяк?",
    "Сверю все числа.",
    "Мой ферзь под боем.",
    "Копия отчёта.",
    "Где белый ферзь?",
    "Здесь есть маяк?",
    "Сверю два письма.",
    "Итоги отчёта.",
    "Сверю наши часы.",
    "Это мой ферзь.",
    "Какой там маяк?",
    "Часть отчёта.",
    "Сверю наш ответ.",
    "Сверху виден маяк.",
    "Чёрный ферзь тут.",
    "Текст отчёта готов.",
    "Вижу этот маяк.",
    "Я выбрала ферзя.",
    "Сверю два адреса.",
    "Листы для расчёта.",
    "Я нашла маяк.",
    "Сверю ваши ответы.",
    "Я поставлю ферзя.",
    "Файл для отчёта.",
    "Этот ферзь твой?",
    "И вижу маяк!",
    "Сверю наш список.",
    "Версия отчёта.",
)


def manifest(original, header, front, seed=744121):
    rows = []
    for i, sentence in enumerate(PROMPTS):
        stressed = front.stress(sentence).replace("ферзь", "ф+ерзь")
        code = hashlib.sha256((str(seed) + "/" + sentence).encode("utf8")).hexdigest()
        rows.append(
            {
                "id": code[:20],
                "text": sentence,
                "stress": stressed,
                "source": "accent-probe",
                "frames": 136 if i < 16 else 160,
                "seed": int(code[:7], 16),
                "split": "valid" if i >= 24 else "train",
                "style": 0,
            }
        )
    crop = 240 * 239
    prefix = header["reference"].split("?", 1)[0] + "?"
    if not prefix.endswith("мест+ами?") or len(original) != 94320:
        raise ValueError("unexpected anchor")
    data = {
        "speech": rows,
        "reference": prefix,
        "seed": seed,
        "anchor": header["anchor"],
    }
    buf = np.frombuffer(json.dumps(data, ensure_ascii=False).encode("utf8"), dtype="u1")
    return {"manifest": buf, "voice": original[:crop]}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--anchor", type=Path, default=Path("data/raw/voice2/batches.npz"))
    p.add_argument("--accent", type=Path, default=Path(".local/models/accent.bin"))
    p.add_argument("--source", type=Path, default=ROOT)
    p.add_argument("--reference", type=Path, default=ROOT / "cl15/report.json")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    checked = verified_count(list(enumerate(PROMPTS)), a.source, a.reference)
    with np.load(a.anchor, allow_pickle=False) as z:
        header = json.loads(z["manifest"].tobytes())
        data = manifest(z["voice"], header, ArticulatedFront(a.accent))
    a.out.parent.mkdir(exist_ok=True, parents=True)
    np.savez(a.out, **data)
    print(
        {"checked": checked, "anchor_sha": digest(a.anchor), "data_sha": digest(a.out)}
    )


if __name__ == "__main__":
    main()
