"""Count read-only guide matches on a frozen collection of real Russian speech.

This task is *not* annotated for our support topics. Report trigger counts, not
false positive rates. Keep all samples and transcripts out of the report.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from bench.far_audio import SHA, dataset, digest, load
from bench.windows_help_fit import predict
from shira.help_acoustic import FILE, Acoustic, accepted
from shira.reply_match import matrix, normalize
from shira.semantic import Meaning
from shira.windows_help import Help


def study(args):
    base = args.base
    typed = Help(args.models)
    acoustic = Acoustic(args.models / FILE)
    encoder = Meaning(base)
    listener = load(args.graph, base, 1)
    start = time.perf_counter()
    counts = {
        "reference": 0,
        "recognized": 0,
        "considered_audio": 0,
        "added_audio": 0,
        "both": 0,
        "n": 0,
    }
    for ref, y in dataset(args.input):
        listener.asr.rows.clear()
        raw = listener.transcribe(y)
        matches = []
        for key, text in (("reference", ref), ("recognized", raw)):
            q = normalize(text)
            ok = False
            if q and typed.possible(q, text):
                v = matrix([q], encoder)[0]
                ok = bool(predict(typed, text, v, "learned", typed.cut))
            matches.append(ok)
            counts[key] += int(ok)
        if matches[0] and matches[1]:
            counts["both"] += 1
        if not matches[1] and accepted(raw) and listener.asr.rows:
            rows = np.concatenate(listener.asr.rows)
            if 25 <= len(rows) <= 180:
                counts["considered_audio"] += 1
                counts["added_audio"] += int(bool(acoustic.choose(raw, rows)))
        counts["n"] += 1
        if counts["n"] % 100 == 0 or counts["n"] == 1:
            print(counts, round(time.perf_counter() - start, 1), flush=True)
        if args.limit and counts["n"] >= args.limit:
            break
    report = {
        "corpus": "Golos far field test",
        "sha256": SHA,
        "asr": digest(args.graph),
        "guide": digest(args.models / FILE),
        "counts": counts,
        "note": "Guide trigger counts on whole utterances. No topic annotations. No VAD. No audio retained.",
    }
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")
    print(counts)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("input", type=Path)
    p.add_argument("graph", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--models", type=Path, default=Path("models"))
    p.add_argument("--base", type=Path, default=Path(".local/models"))
    p.add_argument("--limit", type=int)
    study(p.parse_args())
