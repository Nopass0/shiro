"""Development-only check for the final-word readout after actual synthesis.

These 20 prompts were selected *after* listening and reviewing earlier
pacing/ending studies, including known failures. They cannot be used to
estimate generalization. All variants keep the same predicted durations.
"""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
from time import process_time_ns
from unittest.mock import patch

import numpy as np

from bench import voice_final, voice_pacing
from bench.voice_clock import digest
from bench.voice_context_fit import SUFFIX, WIDTH, Q, inputs
from bench.voice_endings import score
from bench.voice_links import save
from bench.voice_noise import Judge
from shira import mel_final
from shira.mel_emphasis import SOURCE
from shira.mel_rhythm import alternative
from shira.mel_sampler import DesktopVoice

DEVELOPMENT = (
    "tail31",
    "hold37",
    "hold12",
    "tail43",
    "tail55",
    "hold27",
    "tail15",
    "tail62",
    "tail16",
    "tail20",
    "tail35",
    "tail8",
    "hold23",
    "hold43",
    "hold47",
    "hold51",
    "hold8",
    "hold58",
    "tail79",
    "hold5",
)


def examples():
    rows = {"hold": list(voice_pacing.examples()), "tail": list(voice_final.examples())}
    for key in DEVELOPMENT:
        yield rows[key[:4]][int(key[4:])]


def load(path, rank):
    with np.load(path, allow_pickle=False) as archive:
        a, b = (archive[key].astype("f") for key in ("encoder", "decoder"))
    if (
        a.shape != (5 * WIDTH + 24, rank)
        or b.shape != (rank, WIDTH)
        or not np.isfinite(a).all()
        or not np.isfinite(b).all()
    ):
        raise ValueError("unexpected projection")
    return a, b


def apply(text, word, style, enc, x, variant):
    if variant == "clock_only":
        return x
    n = len(word.replace("+", ""))
    start = x.shape[1] - 1 - n - 4
    row = x[0, start:-1]
    if variant == "mixture":
        cue = np.zeros_like(row)
        for weight, suffix in zip(Q[-1], SUFFIX, strict=True):
            y, _ = alternative(text[:-1] + suffix, style, enc)
            cue += weight * (y[0, start : x.shape[1] - 1] - row)
    else:
        a, b = variant
        cue = (inputs(text, word, x, start) @ a) @ b
    idx = np.arange(n + 4, dtype="f")
    # Same interpolation as mel_final.encode, on a reduced-rank change.
    w = 0.83 * mel_final.ramp(idx / 5) * (1 - 0.15 * mel_final.ramp((5 - idx) / 2))
    out = x.copy()
    out[0, start:-1] += w[:, None] * cue
    return out


def run(a):
    voice = DesktopVoice(a.base, threads=1, pacing=True, final_clock=True)
    if not voice.clusters or not voice.boundaries or voice.identity != SOURCE:
        raise ValueError("requires calibrated cl15")
    voice.fast_cpu = False
    list(voice.stream("Проверяю звук."))
    judge = Judge(a.asr)
    variants = {
        "clock_only": "clock_only",
        "reference": "reference",
        "mixture": "mixture",
    }
    for rank in (24, 48):
        for k in (0, 3):
            key = f"context{k}-{rank}"
            variants[key] = load(a.work / (key + ".npz"), rank)
    rows = {key: [] for key in variants}
    names = list(rows)
    old = mel_final.encode
    for i, (style, text, rate) in enumerate(examples()):
        k = i % len(names)
        for name in names[k:] + names[:k]:
            times = []

            def trace(t, word, s, enc, x, *, variant=variants[name], costs=times):
                start = process_time_ns()
                value = (
                    old(t, word, s, enc, x)
                    if variant == "reference"
                    else apply(t, word, s, enc, x, variant)
                )
                costs.append((process_time_ns() - start) * 1e-6)
                return value

            with patch.object(mel_final, "encode", trace):
                y, info = voice_pacing.play(voice, style, text, rate)
            if len(times) != 1:
                raise ValueError("expected a single selected word")
            info["readout_ms"] = times[0]
            info.update(score(judge, text, y))
            rows[name].append(info)
        if i % 4 == 3:
            print("Rendered", i + 1, flush=True)
            save(a.work / "speech.json", rows)
    save(a.out, summarize(rows, voice.identity, digest(a.asr / "tone.onnx")))


def summarize(rows, source, asr):
    metrics = {}
    for key, data in rows.items():
        if len(data) != len(DEVELOPMENT):
            raise ValueError("incomplete comparison")
        row = {
            k: int(sum(r[k] for r in data))
            for k in ("words", "errors", "errors_220", "last", "clicks")
        }
        for field in ("timbre", "within", "hnr_db", "duration", "readout_ms"):
            values = [r[field] for r in data if r[field] is not None]
            row[field] = round(
                float(np.median(values) if field == "readout_ms" else np.mean(values)),
                6,
            )
        row["pcm_sequence"] = hashlib.sha256(
            "".join(r["hash"] for r in data).encode()
        ).hexdigest()
        metrics[key] = row
    return {
        "development_only": True,
        "selected_after_listening": True,
        "items": len(DEVELOPMENT),
        "asr": asr,
        "source": source,
        "median_cpu_ms": "readout_ms",
        "scores": metrics,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", type=Path, required=True)
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--asr", type=Path, default=Path(".local/models"))
    p.add_argument("--out", type=Path, default=Path("reports/voice_context.json"))
    run(p.parse_args())


if __name__ == "__main__":
    main()
