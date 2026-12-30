"""A continuous Sound recording and one cl15 streaming call on identical text.

Use the local pick04 file only, without re-creating or redistributing its
training set. The report contains no transcript, PCM or speaker vectors.
No timing transfer, reference mel, sampled gesture or postprocessing is
used to synthesize the student. Keep appended player padding out of metrics.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

from bench.hearing import edit
from bench.voice_articulation import asr
from bench.voice_challenge import canonical
from bench.voice_clock import ROOT, digest
from bench.voice_continuity import (
    Timbre,
    levels,
    mono,
    pauses,
    pitch_summary,
    pitch_track,
)
from bench.voice_links import save
from bench.voice_quality import measure
from shira.hearing import Listener
from shira.language import clean
from shira.mel_emphasis import SOURCE
from shira.mel_sampler import DesktopVoice

TRIALS = (("long", 12, 16), ("short", 15, 15))
SR = 24000
ORIGINAL = "pick04"
ORDER = ("original", "stream")


def excerpt(folder, start, end):
    meta = json.loads((folder / (ORIGINAL + ".json")).read_text(encoding="utf8"))
    if not 0 <= start <= end < len(meta):
        raise ValueError("invalid source window")
    selected = meta[start : end + 1]
    # One contiguous interval including every pause of the original recording.
    left, right = selected[0]["start"] - 0.24, selected[-1]["end"] + 0.22
    if (
        left < 0
        or start > 0
        and left < meta[start - 1]["end"]
        or end + 1 < len(meta)
        and right > meta[end + 1]["start"]
    ):
        raise ValueError("invalid recording boundaries")
    x, sr = sf.read(
        folder / (ORIGINAL + ".wav"),
        dtype="float32",
        always_2d=True,
        start=round(left * 48000),
        stop=round(right * 48000),
    )
    if sr != 48000 or x.shape != (round((right - left) * 48000), 2):
        raise ValueError("unexpected master format")
    return (
        np.rint(np.clip(resample_poly(x.mean(1), 1, 2), -1.0, 0.99996) * 32768).astype(
            "<i2"
        ),
        [r["text"] for r in selected],
        (left, right),
    )


def overlaps(source):
    data = {}
    for path, expected in json.loads((source / "cl15/report.json").read_text())[
        "shards"
    ].items():
        if digest(source / path) != expected:
            raise ValueError("changed corpus")
        with np.load(source / path, allow_pickle=False) as z:
            rows = json.loads(z["manifest"].tobytes())["examples"]
        for row in rows:
            key = canonical(row["stress"])
            data.setdefault(key, set()).add(
                ("direct" if path.startswith("direct/") else "synthetic")
                + "_"
                + row["split"]
            )
    return data


def render(voice, text):
    # No playback bank. One stream with the natural text-derived seed.
    blocks = list(voice.stream(text, style="playful", rate=1.0))
    if not blocks or any(x.dtype != np.int16 or x.ndim != 1 for x in blocks):
        raise ValueError("invalid streamed PCM")
    return np.concatenate(blocks), len(blocks)


def listen(listener, camp, raw, transcript):
    x = raw.astype(np.float32) / 32768.0
    q = measure(x)
    b = mono(x, SR)
    e, thr = levels(b)
    breaks = pauses(e, thr)
    f = pitch_summary(pitch_track(b, thr))
    ref = clean(transcript).split()
    views = [
        edit(ref, asr(listener, np.pad(x, (delay, 0))).split()) for delay in (0, 5280)
    ]
    features = {
        "samples": len(raw),
        "sha256": hashlib.sha256(raw.tobytes()).hexdigest(),
        "seconds": round(len(raw) / SR, 4),
        "words": len(ref),
        "word_errors": views,
        "pitch": f,
        "pauses": {
            k: breaks[k]
            for k in (
                "leading_ms",
                "trailing_ms",
                "gaps_ms",
                "longest_ms",
                "gap_fraction",
                "abrupt_dropouts",
            )
        },
        "levels": {
            k: q[k]
            for k in (
                "p90_dbfs",
                "peak_dbfs",
                "hnr_db",
                "weak_core_pct",
                "interharmonic_db",
                "clipped_pct",
                "clicks",
            )
        },
    }
    return features, camp.representations(b)


def run(a):
    a.work.mkdir(parents=True, exist_ok=True)
    corpus = overlaps(a.root)
    voice = DesktopVoice(
        a.base, turn_pauses=False, threads=1, reactions=False, breaths=False
    )
    if (
        voice.identity != SOURCE
        or not voice.tint
        or not voice.dialogue
        or voice.reactions
    ):
        raise ValueError("need calibrated cl15 without sampled reactions")
    voice.fast_cpu = False
    camp = Timbre(Path("data/raw/camp.onnx"))
    listener = Listener(a.asr, 1, with_events=False)
    rows = {}
    for name, i, j in TRIALS:
        x, lines, interval = excerpt(a.origin, i, j)
        text = " ".join(lines)
        y, blocks = render(voice, text)
        stats = {}
        reps = []
        for key, raw in zip(ORDER, (x, y), strict=True):
            stats[key], z = listen(listener, camp, raw, text)
            reps.append(z)
            # Exactly the same 260 ms player margin, only on listening copies.
            sf.write(
                a.work / f"{name}-{key}.wav",
                np.pad(raw, (0, 6240)),
                SR,
                subtype="PCM_16",
            )
        matched = (reps[0] * reps[1]).sum(1)
        rows[name] = {
            "first_last_zero_based": [i, j],
            "seconds": interval,
            "direct_or_exact_training_match": [
                sorted(corpus.get(canonical(t), set())) for t in lines
            ],
            "text_hash": hashlib.sha256(text.encode("utf8")).hexdigest(),
            "blocks": blocks,
            "stats": stats,
            "cosine_camp_full": round(float(matched[0]), 5),
            "cosine_camp_active": round(float(matched[1]), 5),
        }
        print(name, blocks, [v["seconds"] for v in stats.values()], flush=True)
    save(
        a.out,
        {
            "source": ORIGINAL,
            "master": digest(a.origin / f"{ORIGINAL}.wav"),
            "original_script": digest(a.origin / f"{ORIGINAL}.json"),
            "voice": voice.identity,
            "tint": digest(a.base / "voice_tint.npz"),
            "recognizer": digest(a.asr / "tone.onnx"),
            "speaker_space": digest(Path("data/raw/camp.onnx")),
            "sampling_hz": SR,
            "asr_shifts_ms": [0, 220],
            "scope": "Same script. A is one original excerpt converted from 48 kHz stereo. B is one cl15 text-only playful stream. No audio splices. Source phrases partly seen by cl15. Neither a blind study nor an identity test.",
            "player_margin_ms": 260,
            "trials": rows,
        },
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--base", type=Path, default=Path(".local/models"))
    p.add_argument("--asr", type=Path, default=Path(".local/models"))
    p.add_argument("--origin", type=Path, required=True)
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--out", type=Path, default=Path("reports/voice_same.json"))
    run(p.parse_args())


if __name__ == "__main__":
    main()
