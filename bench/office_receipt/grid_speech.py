"""Контроль одноразовой диктовки адреса в таблице без записи микрофона.

Номера и фразы задаются до синтеза. Для каждой записи тот же Front и
декодер, что в приложении. Звуки не записываются. Разбор проверяет Rust.
"""

import argparse
import json
import random
from hashlib import sha256
from pathlib import Path

import numpy as np

from bench.office_mail_verify import check
from bench.office_repair_data import MODES, Listener, chunks, synthesizer

SPEAKERS = ("cl15", "denis", "natasha", "dmitri")
HEADERS = ("Итого", "Цена", "Сумма", "Долг", "Оплата", "Выручка", "Остаток", "Расход")
NUMS = [
    "ноль",
    "один",
    "два",
    "три",
    "четыре",
    "пять",
    "шесть",
    "семь",
    "восемь",
    "девять",
]


def templates(seed, speaker):
    rng = random.Random(seed + SPEAKERS.index(speaker) * 4099)
    wanted = list(range(24))
    rng.shuffle(wanted)
    for i in range(36):
        valid = i % 3 != 2
        combination = wanted.pop() if valid else rng.randrange(24)
        label = HEADERS[combination % len(HEADERS)]
        k = rng.randint(4, 9)
        code = "".join(rng.choices("0123456789", k=k))
        if i % 2 == 0:
            code = "0" + code[1:]
        if code == "003291":
            code = "970515"

        def digits(s, sep=", " if i % 4 < 2 else " "):
            return sep.join(NUMS[int(c)] for c in s)

        phrase = digits(code)
        if not valid:
            # Некорректный номер, запрещённое действие, два адреса или отрицание.
            phrase = (
                digits(code[:3]),
                phrase + " отправь письмо",
                phrase + " или номер " + digits(code[::-1]),
                "не " + phrase,
            )[(i // 3) % 4]
        prefix = ("номер", "заявка", "строка")[combination // 8]
        header = ("столбец", "колонка")[i % 2]
        text = f"{prefix} {phrase}, {header} {label.lower()}."
        if (i // 2) % 2 == 1:
            text = f"{header} {label.lower()}, {prefix} {phrase}."
        text = text.capitalize()
        if speaker == "cl15":
            text = text.replace("ноль", "н+оль").replace("итого", "ит+ого")
        yield {
            "id": i,
            "speaker": speaker,
            "text": text,
            "target": [code, label] if valid else None,
            "mode": MODES[i % 4],
            "scale": (1.0, 0.9, 1.08, 0.97)[i % 4],
            "seed": rng.randrange(200000, 999999),
        }


def run(args):
    spec = list(templates(args.seed, args.speaker))
    draw = synthesizer(args.speaker, args.models, args.piper)
    ears = [Listener(p, threads=1, with_events=False) for p in (args.models, args.q7)]
    with args.file.open("x", encoding="utf8") as out:
        for line in spec:
            pcm = draw(line)
            check(
                pcm.dtype == np.dtype("<i2") and 8000 <= len(pcm) <= 368000,
                "Некорректный аудиопример",
            )
            records = []
            for base, listener in zip((args.models, args.q7), ears, strict=True):
                events, ms = chunks(base, listener, pcm)
                ok = [e["event"] for e in events] == ["voicing", "heard"]
                records.append(
                    {"ok": ok, "ms": ms, "heard": events[1]["text"] if ok else ""}
                )
            packet = {
                **line,
                "sha256": sha256(pcm.tobytes()).hexdigest(),
                "duration_ms": round(len(pcm) / 16),
                "base": records[0],
                "q7": records[1],
            }
            print(json.dumps(packet, ensure_ascii=False), file=out, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("file", type=Path)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--speaker", choices=SPEAKERS, required=True)
    p.add_argument("--models", type=Path, required=True)
    p.add_argument("--piper", type=Path, required=True)
    p.add_argument("--q7", type=Path, required=True)
    run(p.parse_args())


if __name__ == "__main__":
    main()
