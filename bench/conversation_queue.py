"""Measure interruption through the worker reader and execution queues.

Use in-memory JSON lines and ephemeral state. No screen, account, voice output,
keyboard or action executor is connected. Threads only relay control traffic,
and one CPU thread does all model computation.
"""

from __future__ import annotations

import argparse
import json
import queue
import statistics
import threading
import time
from pathlib import Path
from unittest.mock import patch

from bench.conversation import Dialogue, elapsed, save, sha
from shira.worker import run


class Pipe:
    def __init__(self):
        self.input = queue.Queue()
        self.output = queue.Queue()
        self.seen = []

    def readline(self, size):
        return self.input.get()

    def write(self, b):
        self.output.put(json.loads(b))
        return len(b)

    def flush(self):
        pass

    def request(self, i, text):
        self.input.put(
            json.dumps({"cmd": "ask", "text": text, "id": i}).encode() + b"\n"
        )

    def wait_for(self, kind, i=None):
        while True:
            e = self.output.get(timeout=120)
            self.seen.append((e["event"], e.get("id")))
            if e["event"] == "error":
                raise RuntimeError(e["text"])
            if e.get("id") == i:
                if e["event"] == kind:
                    return e
                if e["event"] == "answer":
                    raise RuntimeError("request finished before probe")


class CPU(Dialogue):
    def __init__(self, *a, **kw):
        kw["threads"] = 1
        kw["backend"] = "cpu"
        super().__init__(*a, **kw)


def probe_queue(base, models, gguf):
    pipe = Pipe()
    worker = threading.Thread(
        target=run, args=(base, models, gguf, None, pipe, pipe), daemon=True
    )
    rows = []
    with patch("shira.dialogue.Dialogue", CPU):
        worker.start()
        try:
            pipe.wait_for("ready")
            pipe.request(1, "Сколько углов у квадрата? Только число.")
            initial = pipe.wait_for("answer", 1)
            assert initial["source"] == "model"
            for j, delay in enumerate((0.055, 0.12, 0.23, 0.43, None, None, None)):
                current = 2 + 2 * j
                if delay is not None:
                    pipe.request(
                        current,
                        "Объясни разницу между картой и компасом с учётом записок. "
                        + ("Утром туман. Днём ясно. " * (24 + j)),
                    )
                    pipe.wait_for("mood", current)
                    threading.Event().wait(delay)
                else:
                    pipe.request(
                        current,
                        "Расскажи подробно, как выбрать маршрут прогулки в горах. Дай восемь советов.",
                    )
                    pipe.wait_for("stream", current)
                start = time.perf_counter()
                pipe.request(current + 1, "Стоп.")
                reply = pipe.wait_for("answer", current + 1)
                rows.append(
                    {
                        "phase": "prefill" if delay is not None else "stream",
                        "after_ms": round(1000 * delay) if delay is not None else None,
                        "stop_ms": elapsed(start),
                        "stopped": reply["route"] == "stop"
                        and reply["status"] == "stopped"
                        and "stats" not in reply,
                        "superseded_answer": ("answer", current) in pipe.seen,
                    }
                )
            pipe.request(30, "На какой планете мы живём? Ответь одним словом.")
            recovery = pipe.wait_for("answer", 30)
        finally:
            pipe.input.put(b"")
            worker.join(timeout=15)
            if worker.is_alive():
                raise TimeoutError("worker shutdown")
    return {
        "stops": len(rows),
        "p50_ms": statistics.median(r["stop_ms"] for r in rows),
        "max_ms": max(r["stop_ms"] for r in rows),
        "recovery": recovery["text"],
        "rows": rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--base", type=Path, default=Path(".local/models"))
    parser.add_argument("--models", type=Path, default=Path("models"))
    parser.add_argument("--gguf", type=Path, default=Path(".local/gguf"))
    a = parser.parse_args()
    result = probe_queue(a.base, a.models, a.gguf)
    result["threads"] = 1
    result["dialogue"] = sha(Path(Dialogue.generate.__code__.co_filename))
    result["worker"] = sha(Path(run.__code__.co_filename))
    save(a.out, result)
    print(result)


if __name__ == "__main__":
    main()
