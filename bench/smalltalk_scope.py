"""A controlled negation intervention with a fixed base and unused test roots."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from shira.spoken_scope import scoped


def negatives():
    train = (
        "мне страшно",
        "я грущу",
        "мне скучно",
        "я злюсь",
        "я одинока",
        "мне тревожно",
        "я поссорился с другом",
        "я переживаю из-за работы",
        "я нервничаю перед экзаменом",
        "я обижаюсь",
        "я проиграл",
        "я устала сегодня",
        "я переживала из-за выступления",
        "я отвлекаюсь сейчас",
        "я вымоталась",
        "я тревожусь",
        "я радуюсь",
        "я боюсь экзамена",
        "я волнуюсь за друга",
        "я откладываю работу",
        "я готовлюсь к экзамену",
        "я ссорилась с братом",
        "я скучаю",
        "я беспокоюсь за себя",
        "мне грустно сегодня",
        "я боюсь выступать",
    )
    for sentence in train:
        name, part = sentence.split(" ", 1)
        for word in ("уже не", "совсем не", "вовсе не", "не", "сегодня не"):
            yield f"{name} {word} {part}"


def build(src, dest):
    from shira.semantic import Meaning

    items = json.loads((src / "cases.json").read_text("utf8"))
    with np.load(src / "encoded.npz", allow_pickle=False) as data:
        v = data["semantic"]
    original = {k[-1] for k in items}
    new = [("train", "scope", "skip", s) for s in negatives() if s not in original]
    extra = Meaning(Path(".local/models")).encode([s[-1] for s in new])
    hidden = np.concatenate([v, extra])
    items += new
    dest.mkdir(exist_ok=True, parents=True)
    digest = hashlib.sha256(json.dumps(items, ensure_ascii=False).encode()).hexdigest()
    ids = [scoped(q) for *_, q in items]
    table = np.full((len(items), max(map(len, ids))), -1, dtype=np.int16)
    for row, values in zip(table, ids):
        row[: len(values)] = values
    np.savez(
        dest / "encoded.npz",
        split=np.array([p for p, *_ in items]),
        source=np.array([s for _, s, *_ in items]),
        tags=np.array([tag for _, _, tag, _ in items]),
        semantic=hidden,
        lex=table,
        digest=digest,
    )
    (dest / "cases.json").write_text(
        json.dumps(items, ensure_ascii=False, indent=2), "utf8"
    )
    print(digest, hidden.shape, table.shape, flush=True)


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("src", type=Path)
    p.add_argument("dest", type=Path)
    args = p.parse_args()
    build(args.src, args.dest)
