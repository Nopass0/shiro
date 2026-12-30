"""Test modal-infinitive joins, two ASR shifts and the session's ordinary voice."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
from unittest.mock import patch

import numpy as np

from bench import voice_groups as audit
from bench.voice_req import scope
from bench.voice_req_board import SIGNATURE, board
from shira import mel_lift
from shira.vocos import HOP

MODES = dict.fromkeys(
    ("plain", "quick", "close"), ("expressive", False, False, "expressive")
)
WINDOWS = {"quick": 6, "close": 4}
PAIRS = (("plain", "quick"), ("plain", "close"), ("quick", "close"))


def transition(y, marks):
    if not marks:
        return None
    a, b, cut = marks[0]
    removed = 0 if cut is None else cut[1] - cut[0]
    b -= removed
    if len(y) % HOP or not 1 <= a < b < len(y) // HOP - 1:
        raise ValueError("unexpected intro timing")
    power = np.mean(y.astype("f").reshape(-1, HOP) ** 2, axis=1)
    reference = max(float(np.percentile(power, 90)), 1.0)
    local = power[a:b] / reference
    quiet = local < 1.0e-3
    runs = np.flatnonzero(np.diff(np.r_[False, quiet, False])).reshape(-1, 2)
    longest = int(np.max(runs[:, 1] - runs[:, 0], initial=0))
    middle = np.mean(local[max(0, len(local) // 2 - 1) : len(local) // 2 + 2])
    return {
        "blank": len(local),
        "midpoint_db": round(float(10 * np.log10(max(middle, 1.0e-9))), 4),
        "deepest_ms": round(longest * HOP / 24.0, 4),
        "removed": int(removed),
    }


def run(a):
    render = audit.render
    report = audit.report
    marks = []
    active = []

    def trial(voice, mode):
        active.clear()
        active.append(mode)
        return scope(voice, WINDOWS[mode], marks)

    def synth(voice, *args):
        voice.lift = True
        marks.clear()
        if not active:
            # The timing probe records the original gap in the control too.
            with scope(voice, 999, marks):
                y, info = render(voice, *args)
        else:
            active.clear()
            y, info = render(voice, *args)
        info["boundary"] = transition(y, marks)
        if not active and info["boundary"] and not info["removed"]:
            # A predicted quiet middle can contain a real hiss after denoising.
            # Preserve the complete baseline power trace around the join only.
            a, b, _ = marks[0]
            e = np.mean(np.square(y.astype("f").reshape(-1, HOP)), axis=1)
            ref = max(float(np.percentile(e, 90)), 1.0)
            info["boundary"]["levels"] = (
                (10 * np.log10(np.maximum(e[a:b] / ref, 1.0e-8)))
                .astype(float)
                .round(3)
                .tolist()
            )
        if info["boundary"] and info["removed"]:
            info["boundary"]["start"] = marks[0][2][0] - marks[0][0]
        return y, info

    def summarize(data, **kw):
        rows = data["records"]
        for i, (g, *_) in enumerate(board()):
            if g == "other" and any(
                v[i]["hash"] != rows["plain"][i]["hash"] for v in rows.values()
            ):
                raise ValueError(f"control changed at {i}")
            for arm in rows.values():
                removed = arm[i]["removed"]
                if not 0 <= removed <= 7 or not np.isclose(
                    arm[i]["duration"] + HOP * removed / 24.0,
                    rows["plain"][i]["duration"],
                    atol=0.002,
                ):
                    raise ValueError(f"unexpected duration at {i}")
        result = report(data, **kw)
        for l, r in PAIRS:
            check = result["checks"][f"{l}_to_{r}"]
            ids = check["changed_indices"]
            check["joined"] = audit.category(
                *([rows[key][i] for i in ids] for key in (l, r))
            )
            if l == "plain" and ids:
                peak = []
                for i in ids:
                    right = rows[r][i]["boundary"]
                    baseline = rows[l][i]["boundary"]
                    s = right["start"]
                    peak.append(max(baseline["levels"][s : s + right["removed"]]))
                check["omitted_baseline_db_relative"] = {
                    "max": max(peak),
                    "median": float(np.median(peak)),
                    "above_minus_30": sum(v > -30 for v in peak),
                }
        return result

    with patch.object(audit, "render", synth), patch.object(audit, "report", summarize):
        audit.run(
            a,
            prompts=list(board()),
            expected=SIGNATURE,
            modes=MODES,
            pairs=PAIRS,
            scope=trial,
            tint=True,
            contacts=True,
            fingerprint={
                "retained_frames": WINDOWS,
                "lift": hashlib.sha256(mel_lift.WEIGHTS.tobytes()).hexdigest(),
            },
        )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", type=Path, default=Path(".local/models"))
    p.add_argument("--asr", type=Path, default=Path(".local/models"))
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--audio", action="store_true")
    p.add_argument("--resume", type=int, default=0)
    p.add_argument("--out", type=Path, default=Path("reports/voice_req.json"))
    run(p.parse_args())


if __name__ == "__main__":
    main()
