"""Compare causal decoding with one and two denoising passes on the same prompts."""

import argparse
import json
import os
import statistics
import time
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

from shira.dialogue import Dialogue

PROMPTS = [
    "Почему небо кажется голубым? Ответь одним предложением.",
    "Подскажи, как включить тёмную тему в Windows 11.",
    "Кто ты и что умеешь?",
    "Что такое оперативная память простыми словами?",
    "Сколько будет 17 умножить на 24?",
    "Объясни разницу между дождём и снегом.",
    "Какие папки мне завести для писем по работе?",
    "Перечисли три способа проверить звук в наушниках.",
]


def run(a):
    start = time.perf_counter()
    bot = Dialogue(a.root, a.models, a.threads, backend="cpu", model=a.model)
    load = time.perf_counter() - start
    if not bot.draft:
        raise ValueError("missing draft.npz")
    bot.generate("Привет", length=12)
    settings = [(0, 0.25), (1, 0.20), (2, 0.25), (2, 0.50)]
    table = {str(s): [] for s in settings}
    prompts = PROMPTS[: a.n]
    for i, query in enumerate(prompts):
        for s in settings[i % 4 :] + settings[: i % 4]:
            text = bot.generate(query, passes=s[0], min_conf=s[1], length=a.length)
            row = dict(query=query, text=text, **bot.trace)
            table[str(s)].append(row)
            print(
                i,
                s,
                round(row["tps"], 1),
                row["tokens"],
                row["accepted"],
                row["proposed"],
                row["fallback"],
                text[:75],
                flush=True,
            )
    res = []
    for s in settings:
        rows = table[str(s)]

        def total(k):
            return sum(r[k] for r in rows)

        same = sum(
            x["text"] == y["text"] for x, y in zip(rows, table[str(settings[0])])
        )
        res.append(
            dict(
                passes=s[0],
                confidence=s[1],
                identical=same,
                n=len(rows),
                accepted=total("accepted"),
                proposed=total("proposed"),
                tokens=total("tokens"),
                forwards=total("forwards"),
                median_first_ms=round(
                    statistics.median(x["first_ms"] for x in rows), 1
                ),
                tps=round(
                    total("tokens") * 1000 / (total("total_ms") - total("prefill_ms")),
                    2,
                ),
                draft_ms=round(total("draft_ms"), 2),
            )
        )
    q = "Что такое шифр?"
    reply = bot.generate(q, length=35)
    length = bot.engine.length
    bot.generate(
        "Приведи пример.", history=[("user", q), ("assistant", reply)], length=8
    )
    print("history cache:", length, bot.trace["cached"])
    print(*res, sep="\n")
    data = dict(
        load_s=round(load, 3),
        threads=a.threads,
        model=bot.engine.bundle.name,
        cached=bot.trace["cached"],
        history=length,
        summary=res,
        examples=table,
    )
    bot.close()
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(
        json.dumps(data, ensure_ascii=False, indent=1) + "\n", encoding="utf8"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path(".local/gguf"))
    p.add_argument("--models", type=Path, default=Path("models"))
    p.add_argument("--model")
    p.add_argument("--length", type=int, default=52)
    p.add_argument("--n", type=int, default=len(PROMPTS))
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--out", type=Path, default=Path("reports/generation.json"))
    run(p.parse_args())
