"""Отдельный контроль замороженной модели крайних символов."""

import argparse
import hashlib
import json
from pathlib import Path

import cv2

from bench.train_office_initial import DEV, TRAIN, metrics, sample
from integrations.office.initial import Initial

HELD = (
    "noto/NotoSansMono-Regular.ttf",
    "open-sans/OpenSans-CondBold.ttf",
    "open-sans/OpenSans-Light.ttf",
    "dejavu/DejaVuSerifCondensed-Bold.ttf",
    "liberation/LiberationMono-Bold.ttf",
)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", type=Path, default=Path("models/office_initial.npz"))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=9604613)
    args = ap.parse_args()
    if set(HELD) & (set(TRAIN) | set(DEV)):
        raise ValueError("Повтор шрифта")
    cv2.setNumThreads(1)
    net = Initial(args.model)
    xx, yy = sample(HELD, 192, args.seed)
    p = net.scores(xx)
    correct = p.argmax(1) == yy
    by_threshold = []
    for t in (0.9, 0.98, 0.99, 0.995, 0.999):
        sure = p.max(1) >= t
        by_threshold.append(
            {
                "threshold": t,
                "classified": int(sure.sum()),
                "wrong": int((sure & ~correct).sum()),
            }
        )
    result = {
        "hash": hashlib.sha256(args.model.read_bytes()).hexdigest(),
        "seed": args.seed,
        "fonts": HELD,
        "summary": metrics(p, yy),
        "by_threshold": by_threshold,
    }
    text = json.dumps(result, ensure_ascii=False, indent=2)
    args.out.write_text(text + "\n", encoding="utf8")
    print(text)


if __name__ == "__main__":
    main()
