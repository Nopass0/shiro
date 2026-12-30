"""Blind desktop comparison of onset, final pitch and vowel timing.

Reactions keep their own model and dedicated time base. They are evaluated
separately, with ASR scored on the spoken words after the short cue.
"""

from __future__ import annotations

import argparse
import itertools
import json
from collections import Counter
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import welch

from bench.hearing import edit
from bench.voice_articulation import asr
from bench.voice_cadence_board import SIGNATURE, board
from bench.voice_challenge import verified_count
from bench.voice_clock import ROOT, digest
from bench.voice_endings import comparison_pair, score, signature
from bench.voice_links import save
from bench.voice_noise import Judge
from bench.voice_pacing import RATE, duplicate_frames, play
from bench.voice_quality import _level, _tracks
from bench.voice_reactions_eval import Trace, junction
from shira.language import clean
from shira.mel_cadence import COEFFICIENTS
from shira.mel_emphasis import SOURCE
from shira.mel_reactions import select
from shira.mel_sampler import DesktopVoice
from shira.vocos import HOP

MODES = {
    "baseline": (False, False),
    "attack": ("attack", False),
    "contour": ("contour", False),
    "speech": ("speech", False),
    "pace": ("speech", "phrase"),
}


def ends(y):
    x = y.astype("f") / 32768
    ref = float(np.percentile(_level(x), 90))
    q, _ = _tracks(x, ref)
    f, r, _, p, _, inter, *_ = q
    voiced = (r > 0.64) & (p > ref * 0.015) & (f > 85) & (f < 450)
    k = np.arange(len(f))
    onset = voiced & (k < 65)
    tail = voiced & (k >= len(f) - 43)
    low = tail & (f < 180)
    ff, power = welch(x[-14400:], 24000, window="hann", nperseg=2400, noverlap=1600)
    bass = float(np.sum(power[(ff >= 100) & (ff < 175)]) * 10)
    return {
        "onset_p95_hz": float(np.percentile(f[onset], 95)) if onset.any() else None,
        "final_hz": float(np.median(f[tail])) if tail.any() else None,
        "final_voiced_ms": int(tail.sum() * 10),
        "final_low_ms": int(low.sum() * 10),
        "bass_dbfs": float(10 * np.log10(max(1e-12, bass))),
        "interharmonic_db": float(np.median(inter[tail])) if tail.any() else None,
    }


def reaction(judge, style, full, y, intro):
    cue = select(full, style)
    if not cue or intro is None:
        raise ValueError("missing reaction plan")
    at = intro.speech_boundary
    ref = clean(full.split(",", 1)[1]).split()
    x = y.astype("f") / 32768
    content = x[at * HOP :]
    errors = []
    for ms in [0, 220]:
        hyp = asr(judge.listener, np.pad(content, (ms * 24, 0))).split()
        errors.append(edit(ref, hyp))
    return {
        "words": len(ref),
        "content_errors": errors,
        "reaction": cue,
        "junction": junction(x, at),
        "intro_ms": at * HOP / 24,
        "block_repeats": duplicate_frames(y),
        "peak": int(np.max(np.abs(y.astype("i4")))),
    }


def compare(records, left, right):
    result = comparison_pair(records, left, right)
    for scope, indices in (
        ("all", range(len(records[left]))),
        ("changed", result["changed_indices"]),
    ):
        if not indices:
            continue
        for key in (
            "onset_p95_hz",
            "final_hz",
            "final_voiced_ms",
            "final_low_ms",
            "bass_dbfs",
            "interharmonic_db",
        ):
            pairs = np.asarray(
                [[records[tag][i][key] for tag in (left, right)] for i in indices],
                float,
            )
            pairs = pairs[np.isfinite(pairs).all(1)]
            if not len(pairs):
                result[scope][key] = None
                continue
            changes = pairs[:, 1] - pairs[:, 0]
            rng = np.random.default_rng(455603)
            draws = rng.integers(0, len(pairs), (10000, len(pairs)))
            ci = np.percentile(changes[draws].mean(1), [2.5, 97.5])
            vals = [*pairs.mean(0), changes.mean(), *ci]
            result[scope][key] = [round(float(v), 5) for v in vals]
    return result


def reaction_summary(rows):
    def summarize(items):
        joins = [r["junction"] for r in items if r["junction"] is not None]

        def median(key):
            if not joins:
                return None
            return round(float(np.median([abs(j[key]) for j in joins])), 4)

        return {
            "items": len(items),
            "spoken_words_per_view": sum(r["words"] for r in items),
            "errors": np.sum([r["content_errors"] for r in items], axis=0).tolist(),
            "junctions_voiced_both_sides": len(joins),
            "abs_step_st": median("step_st"),
            "abs_step_db": median("step_db"),
            "unvoiced_ms": median("unvoiced_ms"),
            "mean_intro_ms": round(float(np.mean([r["intro_ms"] for r in items])), 4),
            "block_repeats": sum(r["block_repeats"] for r in items),
            "peak_pcm16": max(r["peak"] for r in items),
        }

    return {
        "all": summarize(rows),
        **{
            name: summarize([r for r in rows if r["reaction"] == name])
            for name in sorted({r["reaction"] for r in rows})
        },
    }


def report(data):
    prompts = list(board())
    records = data["records"]
    if data["header"]["signature"] != signature(prompts):
        raise ValueError("changed board")
    for group in ("protected", "reactions"):
        for i, trial in enumerate(prompts):
            if (
                trial[0] == group
                and len({rows[i]["hash"] for rows in records.values()}) != 1
            ):
                raise ValueError(f"changed {group} trial {i}")

    def pick(groups):
        return {
            mode: [r for r, t in zip(items, prompts, strict=True) if t[0] in groups]
            for mode, items in records.items()
        }

    speech = pick(("calm", "playful", "mixed", "joins"))
    all_modes = list(MODES)
    contrasts = {
        f"{left}_to_{right}": compare(speech, left, right)
        for left, right in itertools.pairwise(all_modes)
    }
    result = {
        **data["header"],
        "groups": dict(Counter(row[0] for row in prompts)),
        "views_ms": [0, 220],
        "threads": 1,
        "modes": MODES,
        "bootstrap_utterances": 10000,
        "columns": [
            "left",
            "right",
            "difference",
            "paired_lower_95",
            "paired_upper_95",
        ],
        "speech": compare(speech, "baseline", "pace"),
        "stages": contrasts,
        "groups_speech": {
            name: compare(pick([name]), "baseline", "pace")
            for name in ("calm", "playful", "mixed", "joins")
        },
        "control_pcm_unchanged": True,
        "reactions": reaction_summary(pick(["reactions"])["baseline"]),
    }
    return result


def run(a):
    prompts = list(board())
    if signature(prompts) != SIGNATURE:
        raise ValueError("changed prompts")
    checked = verified_count(
        [(s, t) for _, s, t, _ in prompts], ROOT, ROOT / "cl15/report.json"
    )
    voice = DesktopVoice(
        a.base,
        threads=1,
        pacing=False,
        final_clock=False,
        cadence=False,
        groups=False,
        entry=False,
        bridge=False,
    )
    if voice.identity != SOURCE or not voice.clusters or not voice.boundaries:
        raise ValueError("need calibrated cl15 with boundaries")
    voice.fast_cpu = False
    list(voice.stream("Хорошо, давай начнём."))
    trace = Trace(voice.synth)
    judge = Judge(a.asr)
    a.work.mkdir(parents=True, exist_ok=True)
    header = {
        "signature": SIGNATURE,
        "source": voice.identity,
        "training_examples_checked": checked,
        "boundaries": digest(a.base / "voice_boundaries.npz"),
        "asr": digest(a.asr / "tone.onnx"),
        "camp": digest(Path("data/raw/camp.onnx")),
        "coefficient_count": COEFFICIENTS.size,
    }
    records = {mode: [] for mode in MODES}
    if a.resume:
        previous = json.loads((a.work / "scores.json").read_text(encoding="utf8"))
        if previous["header"] != header or list(previous["records"]) != list(MODES):
            raise ValueError("incompatible speech checkpoint")
        if any(len(rows) < a.resume for rows in previous["records"].values()):
            raise ValueError("invalid speech checkpoint extent")
        if not 0 < a.resume <= len(prompts):
            raise ValueError("invalid resume point")
        records = {tag: rows[: a.resume] for tag, rows in previous["records"].items()}
    data = {"header": header, "records": records}
    # Rotate arm order before scoring. Score byte-identical PCM only once
    # per text, but always render each arm with the actual desktop streams.
    for i, (group, style, text, rate) in enumerate(prompts):
        if i < a.resume:
            continue
        cache = {}
        order = list(MODES)
        j = i % len(order)
        for mode in order[j:] + order[:j]:
            voice.cadence, voice.pacing = MODES[mode]
            trace.intro = None
            y, info = play(voice, style, text, rate)
            key = info["hash"]
            if key not in cache:
                if group == "reactions":
                    cache[key] = reaction(judge, style, text, y, trace.intro)
                else:
                    cache[key] = {**score(judge, text, y), **ends(y)}
                if a.audio:
                    sf.write(a.work / (key + ".wav"), y, RATE, subtype="PCM_16")
            records[mode].append({**cache[key], **info})
        if i % 4 == 3:
            print("Scored", i + 1, group, flush=True)
            save(a.work / "scores.json", data)
    save(a.work / "scores.json", data)
    save(a.out, report(data))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", type=Path, default=Path(".local/models"))
    p.add_argument("--asr", type=Path, default=Path(".local/models"))
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--out", type=Path, default=Path("reports/voice_cadence.json"))
    p.add_argument("--audio", action="store_true")
    p.add_argument(
        "--resume", type=int, default=0, help="reuse completed trials before this index"
    )
    p.add_argument("--report-only", action="store_true")
    args = p.parse_args()
    if args.report_only:
        save(
            args.out,
            report(json.loads((args.work / "scores.json").read_text(encoding="utf8"))),
        )
    else:
        run(args)


if __name__ == "__main__":
    main()
