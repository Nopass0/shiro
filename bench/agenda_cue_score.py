"""Measure acoustic hints in isolation. Keep anonymous negative statistics only."""

from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from pathlib import Path

import numpy as np

from shira.agenda_speech import BANK, evidence, suggest
from shira.named_speech import transcript

LITERAL = {
    "прочти черновик",
    "озвучь черновик",
    "прочитай текст черновика",
    "прочитай черновик",
}


def vote(raw, scores):
    if len(scores) == 0 or len(scores) % 10:
        return None
    return suggest(raw, list(scores.reshape(-1, 10, 35)))


def short(rows):
    return dict(sorted(Counter(rows).items()))


def summaries(items):
    result = {}
    for item in items:
        category = (
            "ok"
            if item["winner"] == item["label"]
            else "extra"
            if item["winner"]
            else "miss"
        )
        result[category] = result.get(category, 0) + 1
    return result


def score(path):
    folder = path.parent
    info = json.loads(path.read_text(encoding="utf8"))
    predictions = []
    elapsed = []
    for i, row in enumerate(info["rows"]):
        x = np.load(folder / f"{i}.npy", allow_pickle=False)
        raw = row["raw"]
        assert x.shape == (row["frames"], 35)
        assert not len(x) or transcript(x) == raw
        start = time.perf_counter_ns()
        tag = vote(raw, x)
        elapsed.append((time.perf_counter_ns() - start) * 0.001)
        m = evidence(raw, x)
        best = m.tag if m else None
        row["label"]
        predictions.append(
            dict(
                i=i,
                **row,
                literal=BANK.get(raw),
                acoustic=best,
                winner=tag if tag != "repeat" else None,
                repeat=tag == "repeat",
                excess=round(m.excess, 3) if m else None,
                margin=round(min(100, m.margin), 3) if m else None,
            )
        )
    positives = [r for r in predictions if r["label"] != "reject"]
    rejects = [r for r in predictions if r["label"] == "reject"]
    over = {}
    for key in ("literal", "acoustic", "winner"):
        success = sum(r[key] == r["label"] for r in positives)
        errors = sum(bool(r[key]) and r[key] != r["label"] for r in positives)
        false = sum(bool(r[key]) for r in rejects)
        reads = sum(r[key] == "read" and r["label"] == "read" for r in positives)
        over[key] = {
            "correct": success,
            "wrong": errors,
            "spurious": false,
            "read_ok": reads,
            "false_read": sum(
                r[key] == "read" and r["label"] != "read" for r in predictions
            ),
        }
    overview = {
        "targets": len(positives),
        "rejects": len(rejects),
        "reads": sum(r["label"] == "read" for r in positives),
        "exact_old_read": sum(
            r["raw"] in LITERAL and r["label"] == "read" for r in positives
        ),
        "by_class": {
            key: summaries([r for r in positives if r["label"] == key])
            for key in sorted({r["label"] for r in positives})
        },
        "hints_only": over,
        "repeat": short(
            [
                "request" if r["label"] != "reject" else "other"
                for r in predictions
                if r["repeat"]
            ]
        ),
        "runtime_us": [
            round(float(t), 1) for t in np.percentile(elapsed, [50, 95, 100])
        ],
    }
    return {
        "speaker": info["speaker"],
        "rate": info["rate"],
        "mode": info["mode"],
        "summary": overview,
        "rows": predictions,
    }


def field(p, base, intent=None):
    from bench.agenda_spoken import Stream
    from bench.far_audio import SHA, dataset
    from bench.phrase_assets import fingerprint

    front = Stream(base)
    if intent is not None:
        from hashlib import sha256

        from shira.draft_intent import Intent

        front.decoder.draft_intent = Intent(intent)
    tags = Counter()
    orig = front.decoder.notify

    def collect(m):
        if m.get("event") == "heard":
            cue = m.get("draft_cue")
            tags["heard"] += 1
            if cue:
                tags[cue] += 1
        orig(m)

    front.decoder.notify = collect
    started = time.perf_counter()
    seen = commands = 0
    for ref, wav in dataset(p):
        seen += 1
        if ref in BANK:
            commands += 1
        front.hear(wav, 30, 16000)
        if seen % 100 == 0:
            print(seen, tags, round(time.perf_counter() - started, 1), flush=True)
    return {
        "corpus": "Golos Farfield test",
        **({"intent": sha256(intent.read_bytes()).hexdigest()} if intent else {}),
        "sha256": SHA,
        "assets": fingerprint(base),
        "utterances": seen,
        "exact_references": commands,
        "counts": dict(tags),
        "seconds": round(time.perf_counter() - started, 3),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("paths", type=Path, nargs="*")
    p.add_argument("--golos", type=Path)
    p.add_argument("--base", type=Path)
    p.add_argument(
        "--intent", type=Path, help="Optional extra head for field audio only"
    )
    a = p.parse_args()
    output = {}
    if a.golos:
        output["real"] = field(a.golos, a.base, a.intent)
    if a.paths:
        output["synthetic"] = [score(folder / "index.json") for folder in a.paths]
        for r in output["synthetic"]:
            print(r["speaker"], r["mode"], r["summary"]["hints_only"])
    a.out.write_text(
        json.dumps(output, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf8",
    )


if __name__ == "__main__":
    main()
