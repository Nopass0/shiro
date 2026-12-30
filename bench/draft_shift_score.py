"""Compare a bounded second pass to original requests on identical input."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from bench.draft_offsets import NEG, POS
from bench.draft_replay import second_look
from shira.agenda_speech import suggest
from shira.draft_intent import FILENAME, Intent, clear_read, read_margin
from shira.hearing import Listener


def report(rows, name):
    def right(row):
        return row[name] == "read"

    return {
        "read": sum(right(r) for r in rows if r["label"] == "read"),
        "expected": sum(r["label"] == "read" for r in rows),
        "false_read": sum(right(r) for r in rows if r["label"] != "read"),
        "controls": sum(r["label"] != "read" for r in rows),
        "wrong_edit": sum(r[name] not in {None, "read", "repeat"} for r in rows),
        "all_four": sum(
            all(right(r) for r in rows[i : i + 4])
            for i in range(0, len(rows), 4)
            if rows[i]["label"] == "read"
        ),
    }


def evaluate(model, listener, path):
    rows = []
    for i in range(4 * (len(POS) + len(NEG))):
        with np.load(path / f"{i}.npz", allow_pickle=False) as z:
            s, x, pcm = z["raw"].item(), z["y"], z["pcm"]
        q = (POS + NEG)[i // 4]
        first = suggest(s, list(x.reshape(-1, 10, 35)), model)
        start = time.perf_counter_ns()
        extra = first in (None, "repeat") and second_look(model, s, x, listener, pcm)
        elapsed = (time.perf_counter_ns() - start) / 1e6
        margin = read_margin(s, x) if clear_read(s) and len(x) else None
        rows.append(
            {
                "phrase": q,
                "ms": i % 4 * 8,
                "raw": s,
                "label": "read" if q in POS else "reject",
                "margin": round(margin, 3)
                if margin is not None and np.isfinite(margin)
                else None,
                "first": first,
                "checked": "read" if extra else first,
                "additional_ms": round(elapsed, 3),
            }
        )
        if extra:
            print(i, q, s, round(elapsed, 2), flush=True)
    info = json.loads((path / "index.json").read_text(encoding="utf8"))
    assert all(
        all(r[k] == target[k] for k in ("phrase", "ms", "raw", "label"))
        for r, target in zip(rows, info["rows"], strict=True)
    )
    numbers = {k: report(rows, k) for k in ("first", "checked")}
    print(path, numbers, flush=True)
    return {**info, "rows": rows, "summary": numbers}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("folders", nargs="+", type=Path)
    p.add_argument("--base", type=Path, required=True)
    a = p.parse_args()
    listener = Listener(a.base, threads=1, with_events=False)
    model = Intent(Path("models") / FILENAME)
    results = [evaluate(model, listener, q) for q in a.folders]
    a.out.write_text(
        json.dumps(results, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf8",
    )


if __name__ == "__main__":
    main()
