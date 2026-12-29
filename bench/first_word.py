"""Separate opening, public prefill, first text and a speakable fragment on CPU.

Run from the root with python -m bench.first_word OUTPUT. In a clean
Windows bundle pass the absolute path to this script to runtime/python.exe
and use --root gguf. No mic, screen, account or network is used.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import time
from pathlib import Path

from shira.dialogue import Dialogue
from shira.speakable import boundary

QUESTIONS = (
    "Придумай короткое тёплое название для кафе у вокзала и объясни его одной фразой.",
    "Почему летом днём на асфальте иногда видны лужи, которых там нет?",
    "За минуту до выступления я начинаю волноваться. Как успокоиться?",
    "Объясни однокласснику смысл слова «свойство» на примере яблока.",
)
MODELS = {"2B": "Qwen3.5-2B-Q4_K_M.gguf", "0.8B": "Qwen3.5-0.8B-Q4_K_M.gguf"}


def ms(start):
    return round((time.perf_counter() - start) * 1000, 2)


def trial(bot, prompt, passes, limit, threshold, name, index):
    first = unit = chunk = None
    cpu = time.process_time()
    started = time.perf_counter()

    def on_text(text):
        nonlocal first, unit, chunk
        if not text:
            return
        if first is None:
            first = ms(started)
        if unit is None:
            n = boundary(text)
            if n:
                unit = ms(started)
                chunk = text[:n]

    reply = bot.generate(
        prompt,
        length=limit,
        passes=passes,
        min_conf=threshold,
        on_text=on_text,
        cancel=lambda: False,
    )
    end = ms(started)
    elapsed = round((time.process_time() - cpu) * 1000, 2)
    if chunk and not reply.startswith(chunk.rstrip()):
        raise AssertionError("uncommitted prefix")
    r = {
        "case": name,
        "index": index,
        "passes_requested": passes,
        "query": prompt,
        "reply": reply,
        "limit": limit,
        "min_conf": threshold,
        "elapsed_ms": end,
        "cpu_ms": elapsed,
        "first_utf8_ms": first,
        "first_phrase_ms": unit or end,
        "first_phrase": chunk or reply,
        "trace": dict(bot.trace),
    }
    print(
        name, index, passes, round(end), first, unit, bot.trace.get("tps"), flush=True
    )
    return r


def measure(args):
    t = time.perf_counter()
    c = time.process_time()
    bot = Dialogue(
        args.root,
        args.models,
        threads=args.threads,
        backend="cpu",
        model=MODELS[args.model],
        verify=not args.plain,
    )
    opened = ms(t)
    load_cpu = round((time.process_time() - c) * 1000, 2)
    try:
        row = {
            "system": platform.system(),
            "python": platform.python_version(),
            "threads": args.threads,
            "cpu_count": os.cpu_count(),
            "processor": platform.machine(),
            "gguf": args.model,
            "plain": args.plain,
            "load_ms": opened,
            "load_cpu_ms": load_cpu,
            "speculative_slots": int(bot.engine.snapshots),
            "trials": [],
        }

        def write():
            args.output.write_text(
                json.dumps(row, indent=2, ensure_ascii=False) + "\n", encoding="utf8"
            )

        write()
        for index in range(args.start, args.start + args.count):
            q = QUESTIONS[index % len(QUESTIONS)]
            passes = [0] if args.plain else args.passes
            if (index - args.start) % 2:
                passes = list(reversed(passes))
            if index == args.start and args.first:
                row["trials"].append(
                    trial(bot, q, passes[0], args.limit, args.minimum, "first", index)
                )
                write()
            bot.clear()
            if not bot.prefix:
                t = time.perf_counter()
                warm = bot.warm(lambda: False)
                row.setdefault("prepare", []).append({"ready": bool(warm), "ms": ms(t)})
            for n in passes:
                bot.clear()
                row["trials"].append(
                    trial(bot, q, n, args.limit, args.minimum, "prepared", index)
                )
                write()
        with bot.engine.bundle.open("rb") as f:
            row["sha256"] = hashlib.file_digest(f, "sha256").hexdigest()
        write()
    finally:
        bot.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--root", type=Path, default=Path(".local/gguf"))
    p.add_argument("--models", type=Path, default=Path("models"))
    p.add_argument("--model", choices=MODELS, default="2B")
    p.add_argument("--threads", type=int, default=3)
    p.add_argument("--count", type=int, default=2)
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--limit", type=int, default=32)
    p.add_argument("--passes", type=int, nargs="+", default=[2, 0])
    p.add_argument("--minimum", type=float, default=0.52)
    p.add_argument("--first", action="store_true")
    p.add_argument("--plain", action="store_true")
    measure(p.parse_args())
