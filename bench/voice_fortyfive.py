"""Check terminal «пять» on the deployed acoustic graphs with two timing trials.

All adjustments are test-only. Keep the same voice, unmarked prompt, ordinary
speech frontend, seed policy and noise schedule. Never pass ASR hypotheses to
the voice. Abort early for stale exports whose language frontend is different.
"""

from __future__ import annotations

import argparse
import json
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

from bench.hearing import edit
from bench.voice_challenge import verified_count
from bench.voice_clock import ROOT, digest
from bench.voice_endings import signature
from bench.voice_fortyfive_board import LEX, OTHER
from bench.voice_groups import margin
from bench.voice_quality import measure
from bench.voice_turn_live import render
from shira import mel_numbers, mel_stream
from shira.hearing import Listener
from shira.language import clean
from shira.mel_emphasis import SOURCE
from shira.mel_rhythm import alternative
from shira.mel_sampler import DesktopVoice

SIGNATURE = "0287e5eb1e209bf76c6b4b6e65ae6d668c3e02c5bb2528de2713c75aa60bc721"
MODES = ("stock", "longer", "extra")
VIEWS = (0, 220)


def verify(base):
    from scripts import package_windows as pkg

    # Compare content, including symlink targets in research workspaces.
    for folder, files in (
        (base / "mel", pkg.MEL),
        (
            base,
            {
                "accent.bin": pkg.BASE["accent.bin"],
                **{
                    "voice_" + k + (".bin" if k == "stress" else ".npz"): getattr(
                        pkg, "VOICE_" + k.upper()
                    )
                    for k in (
                        "profile",
                        "diction",
                        "release",
                        "dialogue",
                        "clusters",
                        "expression",
                        "reactions",
                        "gestures",
                        "boundaries",
                        "tint",
                        "stress",
                    )
                },
            },
        ),
    ):
        for name, expected in files.items():
            path = folder / name
            if not path.is_file() or digest(path) != expected:
                raise ValueError(
                    f"Wrong voice version at {path}. Use the pinned portable voice base."
                )
    if signature(LEX + OTHER) != SIGNATURE:
        raise ValueError("changed digit panel")


@contextmanager
def option(mode):
    timing, connect = mel_numbers.timing, mel_stream.connect

    def longer(plain, spans, rate, group):
        out = timing(plain, spans, rate, group)
        if mode == "stock" or plain[group.space + 1 : group.end] != "пять":
            return out
        i = group.space + 1
        result = out.copy()
        low = np.rint(np.array([5, 8, 4, 2]) * rate / 1.09)
        result[i : i + 4] = np.maximum(out[i : i + 4], low)
        return result

    def extra(text, controls, enc, x, d):
        x, d = connect(text, controls, enc, x, d)
        if mode != "extra" or not text.replace("+", "").endswith((" пять.", " пять!")):
            return x, d
        # Context is an auxiliary encoder input only. The speech timeline
        # always contains exactly the original digits, even for non-times.
        home = text.rfind(" ") + 1
        i = len(text[:home].replace("+", ""))
        alt, _ = alternative(text[:home] + "пять мин+ут" + text[-1], controls, enc)
        w = np.array([0.16, 0.35, 0.84, 0.62, 0.24, 0.13], "f")
        out = x.copy()
        out[:, i - 2 : i + 4] += w[None, :, None] * (
            alt[:, i - 2 : i + 4] - x[:, i - 2 : i + 4]
        )
        return out, d

    with (
        patch.object(mel_numbers, "timing", longer),
        patch.object(mel_stream, "connect", extra),
    ):
        yield


def read(ear, text, y, pad):
    pcm = resample_poly(y.astype("f"), 2, 3)
    pcm = np.rint(np.pad(pcm, (pad * 16, 0))).clip(-32768, 32767).astype("<i2")
    ear.reset()
    ear.turn_scores = []
    ear.score_limit = 64
    chunk = 4800
    data = np.pad(pcm, (0, (-len(pcm)) % chunk + 3 * chunk))
    for j in range(0, len(data), chunk):
        ear.recognize(data[j : j + chunk])
    hyp = clean(ear.buffer)
    ref = clean(text)
    if not ref.endswith(" пять") or ear.turn_scores is None:
        raise ValueError("unaligned ending")
    alternatives = [
        ref,
        ref[:-5],
        *[
            ref[:-4] + s
            for s in ("петь", "ять", "едь", "девять", "пят", "еж", "тять", "пядь")
        ],
    ]
    return {
        "margin": margin(ear, alternatives, ear.turn_scores),
        "match": int(hyp.split()[-1:] == ["пять"]),
        "errors": edit(ref.split(), hyp.split()),
    }


def report(data, items):
    summary = {}
    for mode in MODES:
        rows = [data[key][mode] for key, _, _ in items]
        views = [r for row in rows for r in row["reads"]]
        summary[mode] = {
            "items": len(rows),
            "words_per_view": sum(len(clean(t).split()) for _, _, t in items),
            "changed": sum(row["changed"] for row in rows),
            "target_correct": sum(r["match"] for r in views),
            "word_errors": sum(r["errors"] for r in views),
            "mean_margin": round(float(np.mean([r["margin"] for r in views])), 4),
            **{
                k: round(float(np.mean([row[k] for row in rows])), 4)
                for k in ("duration_ms", "hnr_db", "tail_dbfs")
            },
        }
    return summary


def run(base, asr, source, audio=None):
    verify(base)
    checked = verified_count(
        [(style, t) for _, style, t in LEX + OTHER], source, source / "cl15/report.json"
    )
    voice = DesktopVoice(base, threads=1, turn_pauses=True)
    if (
        voice.identity != SOURCE
        or not voice.tint
        or not voice.boundaries
        or not voice.numbers
    ):
        raise ValueError("missing identity, timbre or number profiles")
    voice.fast_cpu = False
    ear = Listener(asr, 1, with_events=False)
    if audio:
        audio.mkdir(parents=True, exist_ok=True)
    data = {}
    for key, style, text in LEX + OTHER:
        baseline = None
        options = {}
        for mode in MODES:
            with option(mode):
                y, info = render(voice, (key, style, text, 1.0, {}))
            if baseline is None:
                baseline = y
            if audio:
                sf.write(audio / f"{key}-{mode}.wav", y, 24000, subtype="PCM_16")
            if mode != "stock" and np.array_equal(y, baseline):
                options[mode] = dict(options["stock"])
                continue
            x = y.astype("f") / 32768
            level = 10 * np.log10(
                1e-10 + (x[-20 * 720 :].reshape(-1, 720) ** 2).mean(1)
            )
            options[mode] = {
                "changed": mode != "stock",
                "duration_ms": info["duration"],
                "tail_dbfs": float(level[-9:].max()),
                "hnr_db": float(measure(x)["hnr_db"]),
                "reads": [read(ear, text, y, pad) for pad in VIEWS],
            }
        data[key] = options
        print(key, flush=True)
    return {
        "acoustic_source": SOURCE,
        "recognition": digest(asr / "tone.onnx"),
        "verified_training_utterances": checked,
        "prompt_signature": SIGNATURE,
        "pads_ms": list(VIEWS),
        "forty_five": report(data, LEX),
        "other_tens": report(data, OTHER),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", type=Path, required=True)
    p.add_argument("--asr", type=Path, required=True)
    p.add_argument("--source", type=Path, default=ROOT)
    p.add_argument("--audio", type=Path)
    p.add_argument("--output", type=Path, default=Path("reports/voice_fortyfive.json"))
    args = p.parse_args()
    out = run(args.base, args.asr, args.source, args.audio)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(out, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf8",
    )
