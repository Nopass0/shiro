import json
import random
import tempfile
import time
from pathlib import Path

import numpy as np
import psutil

from shira.memory import Memory


def run(n=100000):
    rng = random.Random(81)
    proc = psutil.Process()
    with tempfile.TemporaryDirectory() as folder:
        m = Memory(folder)
        before = proc.memory_info().rss
        t = time.perf_counter()
        for i in range(0, n, 512):
            m.append_many(
                f"Проект №{j} для компании Шишка{j} запланирован на {j % 28 + 1} мая. Встреча в кабинете {100 + j % 173}."
                for j in range(i, min(i + 512, n))
            )
        elapsed = time.perf_counter() - t
        m.close()
        size = sum(p.stat().st_size for p in Path(folder).iterdir())
        m = Memory(folder)
        records = []
        for i in rng.sample(range(n), min(n, 300)):
            t = time.perf_counter()
            out = m.notes(f"Шишка{i}", 3)
            records.append((time.perf_counter() - t) * 1000)
            if not out or out[0]["id"] != i + 1:
                raise AssertionError("miss")
        m.shrink()
        report = dict(
            notes=n,
            queries=len(records),
            write_s=elapsed,
            bytes=size,
            rss_growth=proc.memory_info().rss - before,
            p50_ms=np.percentile(records, 50),
            p95_ms=np.percentile(records, 95),
            scenario="single selective indexed synthetic identifier per query after reopen. Warm OS cache.",
        )
        m.close()
        print(report)
        Path("reports/memory.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    run()
