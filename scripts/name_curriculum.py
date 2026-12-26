"""Supplementary name samples. Only the teacher sees the pronunciation guide."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

PATTERNS = (
    "я ш+иро. {}",
    "мен+я зов+ут ш+иро. {}",
    "моё +имя ш+иро. {}",
    "ты позв+ал? +это я, ш+иро. {}",
    "ш+иро на св+язи. {}",
    "прив+ет, я ш+иро! {}",
    "я ш+иро, и {}",
    "да, я ш+иро. {}",
)
ENDING = (
    "я сл+ушаю.",
    "что случ+илось?",
    "р+ада теб+я сл+ышать.",
    "как мне теб+я назыв+ать?",
    "о чём погов+орим?",
    "дав+ай знак+омиться!",
    "как тво+и дел+а?",
    "что б+удем д+елать?",
    "ты же мен+я п+омнишь?",
    "мне т+оже при+ятно.",
    "я теб+я в+ижу.",
    "я уж+е всё зап+омнила.",
    "у нас есть вр+емя.",
    "я реш+ила попр+обовать.",
    "я хот+ела теб+я спрос+ить.",
    "а ты кто?",
)


def run(source, dest):
    with np.load(source, allow_pickle=False) as f:
        data = json.loads(f["manifest"].tobytes())
        x = f["voice"]
    new = []
    for r in data["speech"]:
        if "ш+иро" not in r["stress"]:
            continue
        new.append(r.copy())
    for i, pattern in enumerate(PATTERNS):
        for j, ending in enumerate(ENDING):
            if i == 6 and not ending.startswith("я "):
                continue
            s = pattern.format(ending)
            if i == 6:
                s = s.replace("и я ", "и ")
            new.append(
                {
                    "stress": s,
                    "text": s.replace("+", ""),
                    "style": 0,
                    "source": "name",
                    "split": "valid" if (i * len(ENDING) + j) % 21 == 0 else "train",
                }
            )
    keys = set()
    rows = []
    for j, r in enumerate(new):
        s = r["stress"]
        key = hashlib.sha256(("utterance " + s).encode()).hexdigest()[:20]
        if key in keys or len(s) > 122:
            continue
        keys.add(key)
        # A word-internal hyphen or repeated final vowel in teacher conditioning
        # helps prevent the name from changing, without moving the lexical stress.
        r.update(
            id=key,
            reading=s.replace("ш+иро", "ш+ир-о" if j % 4 != 3 else "ш+ироо"),
            seed=12791 + j * 7,
            frames=int(
                np.clip(
                    round((len(s.replace("+", "")) * 0.077 + 0.48) * 93.75 / 16) * 16,
                    208,
                    624,
                )
            ),
        )
        rows.append(r)
    data["speech"] = rows
    np.savez_compressed(
        dest,
        manifest=np.frombuffer(
            json.dumps(data, ensure_ascii=False).encode(), dtype="u1"
        ),
        voice=x,
    )
    print(len(rows), dest.stat().st_size)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--source", type=Path, default=Path("data/raw/voice2/batches.npz"))
    p.add_argument("--dest", type=Path, default=Path("data/raw/voice2/names.npz"))
    run(**vars(p.parse_args()))
