"""Measure first visible and speakable text from the delivery model on CPU."""

import argparse
import hashlib
import json
import time
from pathlib import Path

from shira.dialogue import Dialogue
from shira.race_comment import counters

TESTS = (
    "почему небо голубое",
    "как лучше проходить повороты",
    "как понять что я иду слишком быстро",
    "зачем мы меняем цвет ворот",
    "сколько будет тридцать семь плюс восемнадцать",
    "почему облака не падают на землю",
    "чем тренировка отличается от соревнования",
    "что значат эти цвета",
)

SCENE = [2, 1, 0, 1, 1, 68]


def stamp(start):
    return round((time.perf_counter() - start) * 1000, 3)


def test(bot, query, context, passes, limit, emit):
    initial = time.perf_counter()
    first = None
    early = None
    sent = None

    def stream(text):
        nonlocal first, early, sent
        if not text:
            return
        if first is None:
            first = stamp(initial)
        if early is None and emit(text):
            early = stamp(initial)
            sent = text[: emit(text)]

    line = bot.generate(
        query,
        context=context,
        length=limit,
        passes=passes,
        min_conf=0.52,
        cancel=lambda: False,
        on_text=stream,
    )
    end = stamp(initial)
    assert not sent or line.startswith(sent.rstrip())
    r = dict(
        query=query,
        context=context,
        first=first,
        first_chunk=early or end,
        early=sent,
        total=end,
        reply=line,
        **bot.trace,
    )
    print(query, r["cached"], r["prompt"], first, early, r["tps"], line, flush=True)
    return r


def old_boundary(s):
    import re

    for p in re.finditer(r"[.!?…](?:\s|$)", s):
        if p.end() >= 29 and p.end() < len(s):
            return p.end()
    return 0


def file_id(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def evaluate(args):
    from shira.playout import cpu_budget

    t = time.perf_counter()
    bot = Dialogue(
        args.root,
        args.models,
        threads=args.threads,
        backend="cpu",
        model=args.model,
        verify=None if args.client else True,
    )
    try:
        opened = stamp(t)
        samples = []
        for i in range(args.count):
            q = TESTS[i % len(TESTS)]
            if args.mode == "empty":
                info = ""
            elif args.mode == "short":
                info = "Слалом. Ворота: 2 из 6. Цель — янтарные. Цвет чередуется."
            elif args.mode == "select":
                from shira.race_comment import relevant

                info = relevant(q, SCENE)
            else:
                info = counters(SCENE)
            samples.append(test(bot, q, info, args.passes, args.limit, old_boundary))
            if not args.warm:
                bot.clear()
        print("Scoring complete, validating model digest", flush=True)
        return {
            "policy": "client" if args.client else "draft",
            "cpus": cpu_budget(),
            "threads": args.threads,
            "passes": args.passes,
            "load_ms": opened,
            "mode": args.mode,
            "warm": args.warm,
            "weights": file_id(bot.engine.bundle),
            "samples": samples,
        }
    finally:
        print("Releasing dialogue buffers", flush=True)
        bot.close()
        print("Dialogue released", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--root", type=Path, default=Path(".local/gguf"))
    parser.add_argument("--models", type=Path, default=Path("models"))
    parser.add_argument("--model", default="Qwen3.5-2B-Q4_K_M.gguf")
    parser.add_argument("--threads", type=int, default=3)
    parser.add_argument("--warm", action="store_true")
    parser.add_argument(
        "--client", action="store_true", help="use the shipped CPU policy"
    )
    parser.add_argument(
        "--mode", choices=("full", "empty", "short", "select"), default="full"
    )
    parser.add_argument("--passes", type=int, default=2)
    parser.add_argument("--count", type=int, default=8)
    parser.add_argument("--limit", type=int, default=64)
    a = parser.parse_args()
    a.out.write_text(
        json.dumps(evaluate(a), ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
