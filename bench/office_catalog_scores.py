"""Сверяет парные диктовки с обеими реализациями разбора в Rust."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
import subprocess
from collections import Counter
from pathlib import Path

from bench.office_catalog_pairs import inputs


def field_names(row):
    return row["index"], row["variant"]


def prepare(path):
    rows = [json.loads(s) for s in path.read_text(encoding="utf8").splitlines()]
    for rec, row in zip(inputs(), rows, strict=True):
        if (
            any(row[k] != v for k, v in rec.items())
            or len(row["sha256"]) != 64
            or row["control"] != row["text"].lower().replace(",", "").rstrip(".")
            or row["accepted"]
            and len(row["heard"]) != 1
        ):
            raise ValueError("Подмена команд в паре")
        row["sound"] = row["heard"][0] if row["accepted"] else ""
    return rows


def evaluate(probe, rows):
    feed = []
    for row in rows:
        for key in ("control", "sound"):
            fields = [row[key], *row["names"]]
            if any(set(s).intersection("\t\r\n\0/\\") for s in fields):
                raise ValueError("Лишние поля в записи")
            feed.append("\t".join(fields))
    raw = subprocess.run(
        [str(probe.resolve(strict=True))],
        input=("\n".join(feed) + "\n").encode(),
        stdout=subprocess.PIPE,
        timeout=15,
        check=True,
    )
    answers = raw.stdout.decode("utf8").splitlines()
    if len(answers) != len(feed) * 3:
        raise ValueError("Не все ответы получены")
    stream = iter(answers)
    for row in rows:
        for source in ("control", "sound"):
            for ver in ("baseline", "extended", "client"):
                answer = next(stream)
                name, sep, query = answer.partition("\t")
                if sep:
                    if name not in row["names"] or not query.startswith("Сверь "):
                        raise ValueError("Неизвестный формат ответа")
                    proposal = [name, query]
                elif name in ("list", "syntax"):
                    proposal = None
                else:
                    raise ValueError("Нет причины отказа")
                row[f"{source}_{ver}"] = proposal
    return rows


def outcome(row, key):
    expected, item = row["expected"], row[key]
    if item == expected:
        return "correct" if expected else "blocked"
    if not expected:
        return "false_proposal"
    return "wrong" if item else "clarified"


def count(rows, key):
    c = Counter(outcome(row, key) for row in rows)
    return {
        k: c[k] for k in ("correct", "wrong", "clarified", "blocked", "false_proposal")
    }


def sign_test(more, less):
    n = less + more
    p = sum(math.comb(n, j) for j in range(min(more, less) + 1)) / 2**n
    return round(min(1, p * 2), 6)


def compare(rows):
    rows_by_case = {field_names(r): r for r in rows}
    full = [r for r in rows if r["variant"] == "full"]
    short = [rows_by_case[r["index"], "short"] for r in full]
    if len(rows_by_case) != len(rows) or 2 * len(full) != len(rows):
        raise ValueError("Повторные или неполные пары")
    previous = "sound_baseline"
    updated = "sound_extended"
    stats = {}
    crossed, errors = [], []
    for k, records in [("full", full), ("short", short)]:
        stats[k] = {
            f"{source}_{ver}": count(records, f"{source}_{ver}")
            for source in ("control", "sound")
            for ver in ("baseline", "extended")
        }
        stats[k].update(
            {
                "admitted_turns": sum(r["accepted"] for r in records),
                "exact_transcripts": sum(
                    r["sound"] == r["control"].replace("ё", "е") for r in records
                ),
                "median_duration_ms": statistics.median(
                    r["duration_ms"] for r in records
                ),
                "median_asr_cpu_ms": round(
                    statistics.median(r["asr_ms"] for r in records), 2
                ),
                "voice_modes": dict(Counter(r["mode"] for r in records)),
            }
        )
        for r in records:
            if r[previous] != r[updated]:
                crossed.append([r["index"], k, outcome(r, updated)])
            if outcome(r, updated) not in {"correct", "blocked"}:
                errors.append(
                    {
                        "index": r["index"],
                        "variant": k,
                        "source": r["text"],
                        "heard": r["heard"],
                        "proposal": r[updated],
                        "outcome": outcome(r, updated),
                    }
                )

    differences = Counter()
    for a, b in zip(full, short, strict=True):
        for key in ("expected", "names", "mode", "seed"):
            if a[key] != b[key]:
                raise ValueError("Задачи не совпали")
        if a["expected"] is not None:
            x, y = a[previous] == a["expected"], b[updated] == b["expected"]
            differences[
                ("both", "full_only", "short_only", "neither")[(not x) * 2 + (not y)]
            ] += 1
    before, after = differences["full_only"], differences["short_only"]
    return {
        "pairs": len(full),
        "comparison": stats,
        "paired_valid": {
            k: differences[k] for k in ("both", "full_only", "short_only", "neither")
        },
        "paired_sign_two_sided": sign_test(after, before),
        "median_speech_saved_ms": statistics.median(
            a["duration_ms"] - b["duration_ms"]
            for a, b in zip(full, short, strict=True)
        ),
        "changed_proposals_for_identical_transcripts": crossed,
        "extended_misses": errors,
    }


def audit(probe, path, *, model="T-One"):
    records = evaluate(probe, prepare(path))
    h = hashlib.sha256()
    for r in records:
        h.update(bytes.fromhex(r["sha256"]))
    result = {
        "fixture": "796424b",
        "asr": model,
        "source": "cl15 synthetic speech, single CPU core, T-One local VAD+ASR. No recording or file actions.",
        "concatenated_pcm_digests_sha256": h.hexdigest(),
        **compare(records),
    }
    return result


if __name__ == "__main__":
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument("probe", type=Path)
    arg.add_argument("samples", type=Path)
    arg.add_argument("--out", type=Path)
    arg.add_argument("--asr", choices=("T-One", "T-One q7"), default="T-One")
    a = arg.parse_args()
    result = audit(a.probe, a.samples, model=a.asr)
    text = json.dumps(result, ensure_ascii=False, indent=2)
    if a.out:
        with a.out.open("x", encoding="utf8") as f:
            print(text, file=f)
    else:
        print(text)
