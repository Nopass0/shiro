"""Summarize paired GGUF trials, separating launch, first text and complete phrase."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import median


def group(run, passes):
    rows = [
        r
        for r in run["trials"]
        if r["case"] == "prepared" and r["passes_requested"] == passes
    ]
    for r in rows:
        if r["trace"]["backend"] != "cpu":
            raise ValueError("cannot combine GPU and CPU results")

    def mid(field):
        values = [r.get(field, r["trace"].get(field)) for r in rows]
        return (
            round(median(x for x in values if x is not None), 2)
            if any(x is not None for x in values)
            else None
        )

    return {
        "n": len(rows),
        "first_ms": mid("first_utf8_ms"),
        "phrase_ms": mid("first_phrase_ms"),
        "total_ms": mid("elapsed_ms"),
        "tps": mid("tps"),
        "draft_ms": mid("draft_ms"),
        "prefill_ms": mid("prefill_ms"),
        "released": sum(x["first_phrase_ms"] is not None for x in rows),
    }


def summarize(root):
    records = {}
    for name in sorted(root.glob("*.json")):
        run = json.loads(name.read_text(encoding="utf8"))
        if not run.get("sha256") or run["trials"][0]["case"] != "first":
            continue
        first, *rows = run["trials"]
        case = name.stem
        if not (case.startswith(("lin", "wine"))):
            continue
        run["host"] = "Wine / Windows binaries" if case.startswith("wine") else "Linux"
        run["first_text_with_load_ms"] = round(
            run["load_ms"] + first["first_utf8_ms"], 2
        )
        mode = sorted({r["passes_requested"] for r in rows})
        run["preloaded"] = {str(n): group(run, n) for n in mode}
        records[case] = run
    pairs = []
    for case, run in records.items():
        if run["plain"]:
            continue
        if set(run["preloaded"]) != {"0", "2"}:
            raise ValueError("incomplete pair")
        left = {}
        for r in run["trials"][1:]:
            key = (r["index"], r["query"], r["limit"], r["min_conf"])
            left.setdefault(key, {})[r["passes_requested"]] = r
        for key, t in left.items():
            ref, alt = t[0], t[2]
            pairs.append(
                {
                    "case": case,
                    "index": key[0],
                    "equal": ref["reply"] == alt["reply"],
                    "delta": round(alt["elapsed_ms"] - ref["elapsed_ms"], 2),
                    "proposed": alt["trace"]["proposed"],
                    "accepted": alt["trace"]["accepted"],
                    "cpu_delta": round(alt["cpu_ms"] - ref["cpu_ms"], 2),
                }
            )
    delta = lambda k: round(median(p[k] for p in pairs), 2)
    return {
        "conditions": "EPYC Linux host, concurrent jobs. No cold disk eviction. Prepared trials alternate order. First UTF-8 text and phrase are callbacks, before speech synthesis. Not independent queries or physical Windows hardware.",
        "paired": {
            "n": len(pairs),
            "identical": sum(p["equal"] for p in pairs),
            "faster": sum(p["delta"] < 0 for p in pairs),
            "median_extra_ms": delta("delta"),
            "median_extra_cpu_ms": delta("cpu_delta"),
            "proposed": sum(p["proposed"] for p in pairs),
            "accepted": sum(p["accepted"] for p in pairs),
        },
        "differences": pairs,
        "runs": records,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    result = summarize(args.root)
    args.out.write_text(
        json.dumps(result, indent=1, ensure_ascii=False) + "\n", encoding="utf8"
    )
    print(result["paired"])
    for case, r in result["runs"].items():
        print(
            case,
            r["first_text_with_load_ms"],
            r["preloaded"].get("2", r["preloaded"]["0"]),
        )
