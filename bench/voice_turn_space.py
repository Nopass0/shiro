"""Compare a PCM-only silent extension against unedited turns on the local CPU.

There is no audio replacement. Require exact identity of all unaffected
PCM, including transitions around every changed near-silent frame.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import soundfile as sf

from bench.voice_clock import digest
from bench.voice_endings import signature
from bench.voice_groups import assess
from bench.voice_links import save
from bench.voice_noise import Judge
from bench.voice_turn_eval import observations, probe, stats
from bench.voice_turn_homes import SIGNATURE, board
from bench.voice_turn_live import render, summary
from shira import mel_turn
from shira.mel_emphasis import SOURCE
from shira.mel_sampler import DesktopVoice
from shira.vocos import HOP


def measured(voice, row):
    marks = []
    edits = []
    shift = 0
    apply = mel_turn.extend

    def inspect(x, first, rests):
        nonlocal shift
        y = apply(x, first, rests)
        if y is not x:
            for rest in rests:
                a = rest.frame * HOP - first
                if not 0 <= a <= len(x) - HOP:
                    continue
                segment = x[a : a + HOP]
                changed = apply(segment, rest.frame * HOP, (rest,))
                if changed is not segment:
                    edits.append((shift + a, rest.frames))
        shift += len(x)
        return y

    with patch.object(mel_turn, "extend", inspect), probe(voice, "stock", marks):
        y, info = render(voice, row)
    edges = [(pos / HOP, k) for pos, k in edits]

    def warp(t):
        return t + sum(k for start, k in edges if start < t)

    return y, info, [(warp(a), warp(b), cross) for a, b, cross in marks], edits


def unchanged(x, y, edits):
    """Changed regions are bound to a single 10.67 ms low-energy source frame."""
    lag = 0
    pos = 0
    for start, extra in edits:
        if not pos <= start <= len(x) - HOP or not 3 <= extra <= 18:
            raise ValueError("invalid pause edit")
        original = x[start : start + HOP].astype("f8")
        if (
            np.max(np.abs(original)) > 320
            or np.mean(original**2) > (0.003 * 32768) ** 2
        ):
            raise ValueError("unsafe pause level")
        if not np.array_equal(x[pos:start], y[pos + lag : start + lag]):
            raise ValueError("changed speech")
        lag += extra * HOP
        pos = start + HOP
    if not np.array_equal(x[pos:], y[pos + lag :]):
        raise ValueError("changed ending")


def run(a):
    rows = list(board())
    archive = json.loads(a.audit.read_text(encoding="utf8"))
    meta = archive["header"]
    sources = {
        "source": SOURCE,
        "signature": SIGNATURE,
        "tint": digest(a.base / "voice_tint.npz"),
        "boundaries": digest(a.base / "voice_boundaries.npz"),
        "recognition": digest(a.asr / "tone.onnx"),
        "speaker_space": digest(Path("data/raw/camp.onnx")),
    }
    if signature(rows) != SIGNATURE or any(meta[k] != v for k, v in sources.items()):
        raise ValueError("different original audit")
    previous = archive["records"]["previous"]
    if len(previous) != len(rows):
        raise ValueError("incomplete baseline")
    header = {
        **sources,
        "gain_db": 0,
        "views_ms": [0, 220],
        "modes": ["previous", "live"],
        "columns": ["previous", "live", "difference", "lower_95", "upper_95"],
        "scope": "Development audit on the same 48 household utterances, one CPU thread. Both streams played again. Original PCM must match the previous study and every non-edited sample outside each verified low-energy 256-sample frame must match exactly. Latency is measured without an observer. T-One, CAM++ and harmonic scores from the actual full waveform. Paired resampling by utterance.",
    }
    voice = DesktopVoice(a.base, threads=1)
    if (
        voice.identity != SOURCE
        or not voice.boundaries
        or not voice.tint
        or not voice.reactions
    ):
        raise ValueError("incomplete cl15")
    voice.fast_cpu = False
    voice.turn_pauses = False
    list(voice.stream("Я на месте. Ты меня слышишь?"))
    judge = Judge(a.asr)
    a.work.mkdir(exist_ok=True, parents=True)
    dest = a.work / "scores.json"
    records = {"previous": [], "live": []}
    data = {"header": header, "records": records}
    if a.resume:
        old = json.loads(dest.read_text(encoding="utf8"))
        if old["header"] != header or any(
            len(v) < a.resume for v in old["records"].values()
        ):
            raise ValueError("mismatched checkpoint")
        for k in records:
            records[k] = old["records"][k][: a.resume]
    for i, row in enumerate(rows):
        if i < a.resume:
            continue
        results = {}
        for active in (True, False) if i % 2 else (False, True):
            voice.turn_pauses = active
            results[active] = render(voice, row)
        x, base = results[False]
        y, live = results[True]
        ref = previous[i]
        if ref["hash"] != base["hash"]:
            raise ValueError(f"baseline changed at {i}")
        voice.turn_pauses = True
        z, observed, marks, edits = measured(voice, row)
        if observed["hash"] != live["hash"] or not np.array_equal(z, y):
            raise ValueError(f"non-repeatable speech at {i}")
        unchanged(x, y, edits)
        result = ref
        if edits:
            result = assess(judge, row[0], row[2], y)
            result.update(observations(y, marks), boundary=None)
        if a.audio:
            sf.write(a.work / f"{i:02}.wav", y, 24000, subtype="PCM_16")
        records["previous"].append({**ref, **base})
        records["live"].append({**result, **live, "edits": edits})
        if (i + 1) % 2 == 0:
            save(dest, data)
            print("Scored", i + 1, flush=True)
    report = summary(data)
    report["ordinary_timing"] = stats(
        *(
            [r for r, row in zip(mode, rows, strict=True) if row[0] != "protected"]
            for mode in records.values()
        )
    )
    report["extended_pauses"] = sum(len(r["edits"]) for r in records["live"])
    report["unchanged_pcm_outside_verified_frames"] = True
    save(a.out, report)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", type=Path, default=Path(".local/models"))
    p.add_argument("--asr", type=Path, default=Path(".local/models"))
    p.add_argument("--audit", type=Path, required=True)
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--audio", action="store_true")
    p.add_argument("--resume", type=int, choices=range(49), default=0)
    p.add_argument("--out", type=Path, default=Path("reports/voice_turn_space.json"))
    run(p.parse_args())
