"""Rerun fixed traces with the additional tense check, without changing ASR."""

from __future__ import annotations

import argparse
import json
from hashlib import sha256
from pathlib import Path

import numpy as np

from bench.draft_shift_score import report
from shira.agenda_speech import suggest
from shira.draft_intent import FILENAME, Intent


def compare(root, baseline, net):
    data = json.loads(baseline.read_text(encoding="utf8"))
    records = []
    for group in data:
        path = root / f"offset-{group['speaker']}"
        info = json.loads((path / "index.json").read_text(encoding="utf8"))
        assert group["assets"] == info["assets"] and group["rate"] == info["rate"]
        rows = []
        changes = []
        for i, (r, z) in enumerate(zip(group["rows"], info["rows"], strict=True)):
            assert all(r[k] == z[k] for k in z)
            with np.load(path / f"{i}.npz", allow_pickle=False) as old:
                assert old["raw"].item() == z["raw"]
                y = old["y"]
            new = suggest(z["raw"], list(y.reshape(-1, 10, 35)), net)
            if new != r["first"]:
                changes.append({"i": i, "before": r["first"], "after": new, **z})
            rows.append({"new": new, **z})
        stats = report(rows, "new")
        print(group["speaker"], stats, flush=True)
        records.append(
            {
                "speaker": group["speaker"],
                "baseline": group["summary"]["first"],
                "new": stats,
                "changes": changes,
            }
        )
    return {"original": sha256(baseline.read_bytes()).hexdigest(), "traces": records}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--before", type=Path, default=Path("reports/draft-offsets.json"))
    p.add_argument(
        "--speech",
        type=Path,
        help="Optional full output from bench.draft_score for the same weights",
    )
    a = p.parse_args()
    model = Path("models") / FILENAME
    stats = compare(a.root, a.before, Intent(model))
    if a.speech:
        (result,) = json.loads(a.speech.read_text(encoding="utf8"))
        assert sha256(model.read_bytes()).hexdigest() == result["sha256"]
        stats["speech"] = result["stats"]
        stats["model"] = result["sha256"]
    a.out.write_text(
        json.dumps(stats, ensure_ascii=False, indent=2) + "\n", encoding="utf8"
    )


if __name__ == "__main__":
    main()
