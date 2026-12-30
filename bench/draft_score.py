"""Report the old acoustic bank, classifier, guards and joint decision independently."""

from __future__ import annotations

import argparse
import json
import time
from hashlib import sha256
from pathlib import Path

import numpy as np

from shira.agenda_speech import suggest
from shira.draft_intent import Intent, normalize
from shira.named_speech import transcript


def counts(rows, key):
    yes = [r for r in rows if r["label"] != "reject"]
    no = [r for r in rows if r["label"] == "reject"]
    return {
        "targets": len(yes),
        "controls": len(no),
        "ok": sum(r["label"] == r[key] for r in yes),
        "wrong": sum(r[key] is not None and r[key] != r["label"] for r in yes),
        "spurious": sum(r[key] is not None for r in no),
        "false_read": sum(r[key] == "read" and r["label"] != "read" for r in rows),
    }


def evaluate(net, path, known):
    info = json.loads((path / "index.json").read_text(encoding="utf8"))
    elapsed = []
    rows = []
    for i, r in enumerate(info["rows"]):
        x = np.load(path / f"{i}.npy", allow_pickle=False)
        raw = r["raw"]
        assert x.shape == (r["frames"], 35) and len(x) % 10 == 0
        assert not len(x) or transcript(x) == raw
        frames = list(x.reshape(-1, 10, 35))
        tag, p = net.score(raw)
        bank = suggest(raw, frames)
        fast = suggest(raw, frames, net, beam=False)
        start = time.perf_counter_ns()
        full = suggest(raw, frames, net)
        elapsed.append((time.perf_counter_ns() - start) * 0.001)

        def valid(x):
            return x if x not in (None, "repeat", "reject") else None

        rows.append(
            {
                **r,
                "known": normalize(r["phrase"]) in known,
                "bank": valid(bank),
                "text": valid(tag) if p >= 0.88 else None,
                "guard": valid(fast),
                "joint": valid(full),
                "asked_again": full == "repeat",
            }
        )
    return dict(
        **{k: v for k, v in info.items() if k != "rows"},
        rows=rows,
        microseconds=np.round(np.percentile(elapsed, [50, 95, 100]), 1).tolist(),
    )


def summarize(rows):
    return {k: counts(rows, k) for k in ("bank", "text", "guard", "joint")}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("paths", type=Path, nargs="+")
    p.add_argument(
        "--models", type=Path, nargs="+", default=[Path("models/draft_intent.npz")]
    )
    p.add_argument(
        "--known",
        action="store_true",
        help="Remove verbatim matches to development and training for secondary analysis",
    )
    a = p.parse_args()
    known = set()
    if a.known:
        from bench.draft_examples import contrastive

        train, dev = contrastive()
        known = set(train) | set(dev)
    results = []
    for f in a.models:
        net = Intent(f)
        records = [evaluate(net, path, known) for path in a.paths]
        groups = {}
        for rec in records:
            groups.setdefault(rec["mode"], []).extend(rec["rows"])
        stats = {}
        for mode, rows in groups.items():
            stats[mode] = {"all": summarize(rows)}
            if a.known:
                stats[mode]["unseen"] = summarize([r for r in rows if not r["known"]])
            print(
                f,
                mode,
                *[
                    f"{k} {c['ok']}/{c['wrong']}/{c['spurious']}/{c['false_read']}"
                    for k, c in stats[mode]["all"].items()
                ],
                flush=True,
            )
        results.append(
            {
                "file": str(f),
                "sha256": sha256(f.read_bytes()).hexdigest(),
                "stats": stats,
                "sets": records if len(a.models) == 1 else [],
            }
        )
    a.out.write_text(
        json.dumps(results, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf8",
    )


if __name__ == "__main__":
    main()
