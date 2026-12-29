"""Capture *public* model decisions for offline draft selection, no personal data.

Stores just the causal history, top scores and actual verifier decisions in
an ignored measurement directory. A new controller is reset for each query.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np

from shira.corpus import internet, original, permitted
from shira.dialogue import Dialogue
from shira.draft import ranking
from shira.draft_data import END, PAD, H
from shira.llama import Controller


def queries(root, limit):
    """Balanced, deterministic streams. Keep duplicates together by normalized hash."""
    seen = set()
    n = max(1, limit // 4)

    def source(name, pairs):
        found = 0
        for q, a in pairs:
            if not permitted(q, a) or len(q) > 160 or len(a) > 370 or len(q) < 15:
                continue
            key = hashlib.sha256(" ".join(q.casefold().split()).encode()).hexdigest()
            if key in seen or not key.startswith(("0", "1", "2")):
                continue
            seen.add(key)
            yield name, key, q
            found += 1
            if found == n:
                break

    def public():
        yield from source("original", ((q, a) for _, q, a, _ in original()))
        active = None
        pools = {}
        for topic, q, a in internet(root):
            if topic != active:
                active = topic
                pools[topic] = []
            if len(pools[topic]) < n * 30:
                pools[topic].append((q, a))
            if topic == "ruqa" and len(pools[topic]) >= n * 30:
                break
        for topic, items in pools.items():
            yield from source(topic, items)

    cases = list(public())
    return sorted(cases, key=lambda x: x[1][2:])[:limit]


class Log:
    def __init__(self):
        self.buffer = []

    def propose(self, history, logits, anchor, passes, min_conf):
        idx, p = ranking(logits)
        ids = (H - len(history)) * [PAD] + history[-H:]
        self.buffer.append((ids, idx, p, anchor))
        return [], []


def record(a):
    root = a.output
    root.mkdir(exist_ok=True, parents=True)
    all_questions = queries(a.raw, a.count)
    config = {
        "count": len(all_questions),
        "limit": a.limit,
        "threads": a.threads,
        "identifiers": [[k, i] for k, i, _ in all_questions],
    }
    path = root / "protocol.json"
    if path.exists() and json.loads(path.read_text()) != config:
        raise ValueError("already another protocol")
    path.write_text(json.dumps(config, indent=1) + "\n")
    done = len(list(root.glob("trial*.npz")))
    print("selected", len(all_questions), "resume", done, flush=True)
    bot = Dialogue(a.root, threads=a.threads, backend="cpu", verify=True)
    fresh = time.perf_counter()
    try:
        for j, (source, key, q) in enumerate(all_questions):
            dst = root / f"trial{j:05d}.npz"
            if dst.exists():
                continue
            bot.clear()
            if not bot.prefix:
                bot.warm(lambda: False)
            bot.draft = Log()
            bot.generate(
                q, length=a.limit, passes=2, min_conf=0.52, history=(), context=""
            )
            buf = bot.draft.buffer
            n = bot.trace["tokens"]
            if len(buf) != min(n, a.limit - 1):
                raise ValueError("missing verifier step")
            tokens = bot.ids[-n:] if n else []
            if bot.trace["stop"] == "end":
                tokens = tokens + [END]
            if not all(tok == r[-1] for tok, r in zip(tokens, buf)):
                raise ValueError("mismatch in trace")
            tmp = dst.with_suffix(".partial")
            with tmp.open("wb") as stream:
                np.savez(
                    stream,
                    source=source,
                    key=key,
                    ids=np.array([r[0] for r in buf], np.int32),
                    top=np.array([r[1] for r in buf], np.int32),
                    scores=np.array([r[2] for r in buf], np.float32),
                    tokens=np.array(tokens, np.int32),
                    trace=json.dumps(bot.trace),
                )
            tmp.rename(dst)
            if j % 5 == 0 or j + 1 == len(all_questions):
                print(
                    j + 1,
                    len(all_questions),
                    source,
                    n,
                    round(time.perf_counter() - fresh, 1),
                    flush=True,
                )
    finally:
        bot.close()


def micro(a):
    runs = []
    for snapshots in (0, 4):
        engine = Controller(a.root, a.threads, backend="cpu", snapshots=snapshots)
        try:
            ids = engine.tokenize(
                "Сравни две строки с одинаковой датой. Я тоже попробую найти различия. "
            )
            engine.forward(ids)
            engine.forward([ids[-1]])
            rng = np.random.default_rng(a.seed)
            for i in range(a.rounds):
                sizes = rng.permutation(np.arange(1, 5))
                for size in sizes:
                    size = int(size)
                    if engine.length > 800:
                        engine.reset()
                        engine.forward(ids)
                    t = time.perf_counter()
                    c = time.process_time()
                    engine.forward(ids[-size:], all_outputs=size > 1)
                    elapsed = time.perf_counter() - t
                    cost = time.process_time() - c
                    if size > 1 and snapshots:
                        start = time.perf_counter()
                        ok = engine.retract(size - 1)
                        rollback = (time.perf_counter() - start) * 1000
                    else:
                        ok = True
                        rollback = None
                    runs.append(
                        {
                            "i": i,
                            "slots": snapshots,
                            "block": size,
                            "ms": round(elapsed * 1000, 3),
                            "cpu_ms": round(cost * 1000, 3),
                            "retract_ms": rollback,
                            "ready": ok,
                        }
                    )
        finally:
            engine.close()
    medians = {}
    for s in (0, 4):
        for size in range(1, 5):
            rows = [
                r
                for r in runs
                if r["slots"] == s and r["block"] == size and r["i"] >= 3
            ]
            medians[f"{s}/{size}"] = [
                round(float(np.median([r[k] for r in rows])), 3)
                for k in ("ms", "cpu_ms")
            ]
    a.output.write_text(
        json.dumps(
            {"threads": a.threads, "median_ms_and_cpu": medians, "runs": runs}, indent=1
        )
        + "\n"
    )
    print(medians, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["micro", "record"])
    p.add_argument("output", type=Path)
    p.add_argument("--root", type=Path, default=Path(".local/gguf"))
    p.add_argument("--raw", type=Path, default=Path("data/raw"))
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--count", type=int, default=240)
    p.add_argument("--limit", type=int, default=44)
    p.add_argument("--seed", type=int, default=5446)
    p.add_argument("--rounds", type=int, default=28)
    args = p.parse_args()
    if args.mode == "record":
        record(args)
    else:
        micro(args)
