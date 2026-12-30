"""Replay the new question control on captured inputs and measure CPU cost.

No fixed text-to-speech result is substituted for a live measurement.
This deliberately isolates the small pre-flow module, without changing
neural trajectories, clocks or sampling. Use the OS timing benchmark for
end-to-end latency, which includes decoding, playback and audio buffering.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from time import process_time_ns
from unittest.mock import patch

import numpy as np

from bench.voice_endings import signature
from bench.voice_flow_questions_board import SIGNATURE, board
from bench.voice_links import save
from shira import mel_lift
from shira.mel_emphasis import SOURCE
from shira.mel_sampler import DesktopVoice


def measure(base, report, repeats):
    prior = json.loads(report.read_text(encoding="utf-8"))
    prompts = list(board())
    digest = hashlib.sha256(mel_lift.WEIGHTS.tobytes()).hexdigest()
    if (
        signature(prompts) != SIGNATURE
        or prior["signature"] != SIGNATURE
        or prior["weights"] != digest
        or prior["source"] != SOURCE
    ):
        raise ValueError("need matching live report and weights")
    voice = DesktopVoice(base, threads=1, lift=True)
    if (
        voice.identity != SOURCE
        or not voice.clusters
        or not voice.tint
        or not voice.dialogue
    ):
        raise ValueError("missing cl15 calibration")
    voice.fast_cpu = False
    originals = mel_lift.adjust
    changed = []
    trials = []

    class Ready(Exception):
        pass

    def trace(*args):
        start = process_time_ns()
        out = originals(*args)
        elapsed = (process_time_ns() - start) * 1.0e-6
        before, prior = args[4:6]
        active = not (np.array_equal(before, out[0]) and np.array_equal(prior, out[1]))
        trials.append((active, elapsed))
        raise Ready

    def skip(*args, **kwargs):
        raise Ready

    with (
        patch.object(voice.synth, "_emit", skip),
        patch.object(mel_lift, "adjust", trace),
    ):
        for epoch in range(1 + repeats):
            order = np.random.default_rng(8002 + epoch).permutation(len(prompts))
            for i in order:
                _, style, t, r = prompts[i]
                n = len(trials)
                try:
                    next(voice.stream(t, style=style, rate=r))
                except Ready:
                    if len(trials) == n + 1 and epoch == 0 and trials[-1][0]:
                        changed.append(int(i))
            if epoch == 0:
                trials.clear()
    if sorted(changed) != prior["checks"]["plain_to_live"]["changed_indices"]:
        raise ValueError("active population differs from speech audit")
    result = {
        "signature": SIGNATURE,
        "weights": digest,
        "source": SOURCE,
        "repeats": repeats,
        "threads": 1,
        "clock": "process_time_ns",
        "unit": "ms",
        "warmup": len(prompts),
        "active": len(changed),
        "operation": "mel_lift.adjust, including the conditional resonance correction",
        "conditions": {},
    }
    for key, active in (("changed", True), ("unchanged", False), ("all_called", None)):
        sample = [v for ok, v in trials if active is None or active == ok]
        if sample:
            result["conditions"][key] = {
                "n": len(sample),
                **{
                    f"p{j}": round(float(np.percentile(sample, j)), 4)
                    for j in (25, 50, 75, 95, 99)
                },
                "mean": round(float(np.mean(sample)), 4),
            }
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", type=Path, default=Path(".local/models"))
    p.add_argument("--report", type=Path, default=Path("reports/voice_lift_live.json"))
    p.add_argument("--out", type=Path, default=Path("reports/voice_lift_cost.json"))
    p.add_argument("--repeats", type=int, default=4)
    a = p.parse_args()
    if a.repeats < 1:
        raise ValueError("positive repeat count required")
    result = measure(a.base, a.report, a.repeats)
    save(a.out, result)
    print(result["conditions"])


if __name__ == "__main__":
    main()
