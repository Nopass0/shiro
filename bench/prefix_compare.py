"""Time exact prefill overlap using causal T-One events as seen in the Rust chat."""

import json
import statistics
import time

from bench.first_word import trial
from shira.dialogue import Dialogue


def select(events):
    parts = []
    for ms, kind, text in events:
        if kind == "partial":
            if len(text) >= 26 and len(text.split()) >= 4:
                parts.append((ms, text))
        elif kind == "heard":
            return (parts[0] if parts else None), ms, text
    raise ValueError("missing final")


def summary(rows):
    results = []
    for j in range(len(rows) // 2):
        before, overlap = sorted(rows[j * 2 : j * 2 + 2], key=lambda x: x["case"])
        assert before["index"] == overlap["index"] == j
        results.append(
            {
                "same": before["reply"] == overlap["reply"],
                "gain": overlap["trace"]["heard_prefix"],
                "extra": overlap["prep_ms"],
                "first0": before["first_utf8_ms"],
                "first1": overlap["first_utf8_ms"] + overlap["wait_ms"],
                "cpu0": before["cpu_ms"],
                "cpu1": overlap["cpu_ms"] + overlap["prep_cpu_ms"],
                "wait": overlap["wait_ms"],
                "aborted": overlap["aborted"],
            }
        )
    valid = [r for r in results if r["first0"] and r["first1"]]

    def med(k):
        return round(statistics.median(r[k] for r in valid), 2)

    return {
        "n": len(results),
        "same": sum(v["same"] for v in results),
        "used": sum(v["gain"] > 0 for v in results),
        "aborted": sum(v["aborted"] for v in results),
        "equal_first_token_inputs": len(valid),
        "first_ms": [med("first0"), med("first1")],
        "prep_ms": med("extra"),
        "wait_ms": med("wait"),
        "prep_tokens": med("gain"),
        "wins": sum(v["first1"] < v["first0"] for v in valid),
        "saved_ms": round(
            statistics.median(v["first0"] - v["first1"] for v in valid), 2
        ),
        "paired_cpu_ratio": round(
            statistics.median(v["cpu1"] / v["cpu0"] for v in valid), 4
        ),
    }


def measure(traces, args):
    bot = Dialogue(args.root, threads=args.threads, backend="cpu", verify=False)
    assert bot.warm(lambda: False)
    bot.generate("Привет", passes=0, length=5)
    rows = []
    output = {"threads": args.threads, "realtime": args.realtime, "rows": rows}
    try:
        for j, x in enumerate(traces[: args.count]):
            partial, end, text = select(x["events"])
            for prepare in (j % 2 == 1, j % 2 == 0):
                bot.clear()
                elapsed = cpu = wait = 0
                saved = 0
                aborted = False
                if partial and prepare:
                    start, body = partial
                    gap = end - start
                    tick = time.perf_counter()
                    deadline = tick + gap * 0.001
                    c = time.process_time()
                    saved = bot.hear(
                        body, lambda stop=deadline: time.perf_counter() >= stop
                    )
                    cpu = round((time.process_time() - c) * 1000, 3)
                    elapsed = round((time.perf_counter() - tick) * 1000, 3)
                    wait = max(0, elapsed - gap)
                    aborted = not saved and elapsed >= gap
                    if args.realtime and deadline > time.perf_counter():
                        time.sleep(max(0, deadline - time.perf_counter()))
                r = trial(
                    bot,
                    text,
                    0,
                    args.length,
                    0.52,
                    "overlap" if prepare else "baseline",
                    j,
                )
                r.update(
                    voice=x["voice"],
                    prep_ms=elapsed,
                    prep_cpu_ms=cpu,
                    wait_ms=wait,
                    prep_tokens=saved,
                    aborted=aborted,
                )
                rows.append(r)
            args.output.write_text(
                json.dumps(output, ensure_ascii=False, indent=1) + "\n", encoding="utf8"
            )
    finally:
        bot.close()
    output["results"] = summary(rows)
    args.output.write_text(
        json.dumps(output, ensure_ascii=False, indent=1) + "\n", encoding="utf8"
    )
    print(output["results"])
