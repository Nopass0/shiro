"""Local comparison on the first 30 household turns with the VITS fallback.

The reference is the exported Russian VITS from the same desktop package.
It has different speaker training and does not accept the cl15 affect vector.
Nothing produced by either model is used to train the other one.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from time import process_time

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

from bench.voice_cadence import compare
from bench.voice_clock import digest
from bench.voice_endings import signature
from bench.voice_groups import assess, category
from bench.voice_links import save
from bench.voice_noise import Judge
from bench.voice_req_live import describe
from bench.voice_turn_eval import observations
from bench.voice_turn_homes import SIGNATURE, board
from shira.mel_emphasis import SOURCE
from shira.speech import Voice

SEED = 418131
EXPECTED = {
    "say.onnx": "0abe006cad4b0d5fa15a81902a942bc8595071111f97119c8cb7635f84e86708",
    "wave.onnx": "94800fe8b957268b7b6d8773647b0a9e6f98a4e2a9abf1801f86a20c6eb94cc0",
}
MODES = ("vits", "live")


def voice_style(style):
    if style in ("playful", "joy", "surprised"):
        return "bright"
    return "calm" if style == "calm" else "neutral"


def render(voice, row, i):
    _, style, text, rate, _ = row
    start = process_time()
    stream = voice.stream(text, style=voice_style(style), rate=rate, seed=SEED + i)
    head = next(stream)
    first_ms = (process_time() - start) * 1000
    pcm = np.concatenate([head, *stream])
    cpu_rtf = (process_time() - start) * 16000 / len(pcm)
    # Use the same ASR input conversion, 220 ms pad, quality functions and
    # CAM++ windows as the cl15 audit. Native timings exclude this resampling.
    replay = resample_poly(pcm.astype("f"), 3, 2)
    y = np.rint(np.clip(replay, -32768, 32767)).astype("<i2")
    return y, {
        "hash": hashlib.sha256(y.tobytes()).hexdigest(),
        "cpu_first": first_ms,
        "cpu_rtf": cpu_rtf,
        "duration": len(pcm) / 16,
    }


def comparator(home, check, rows):
    header = home["header"]
    s = check["header"]
    if (
        any(
            header[k] != s[k]
            for k in ("signature", "source", "recognition", "speaker_space")
        )
        or header.get("gain_db") != 0
    ):
        raise ValueError("unmatched cl15 audit")
    previous = check["records"]
    reference = home["records"]["live"][: len(rows)]
    if len(previous) != len(rows) or len(reference) != len(rows):
        raise ValueError("need all ordinary short and medium utterances")
    pairs = {"vits": previous, "live": reference}
    metrics = compare(pairs, *MODES)
    for key in ("cpu_first", "cpu_rtf"):
        metrics[key] = [describe([r[key] for r in scores]) for scores in pairs.values()]
    metrics["groups"] = {}
    for name in sorted({r[0] for r in rows}):
        pair = [
            [item[i] for i, row in enumerate(rows) if row[0] == name]
            for item in pairs.values()
        ]
        metrics["groups"][name] = category(*pair)
    return {**s, "items": len(rows), "results": metrics}


def run(a):
    all_rows = list(board())
    if signature(all_rows) != SIGNATURE:
        raise ValueError("changed prompts")
    rows = all_rows[:30]
    if any(r[0] not in ("question", "exclamation", "household") for r in rows):
        raise ValueError("modified test groups")
    if {k: digest(a.vits / k) for k in EXPECTED} != EXPECTED:
        raise ValueError("need the expressive VITS fallback from the same build")
    a.work.mkdir(exist_ok=True, parents=True)
    path = a.work / "vits.json"
    header = {
        "source": SOURCE,
        "signature": SIGNATURE,
        "recognition": digest(a.asr / "tone.onnx"),
        "speaker_space": digest(Path("data/raw/camp.onnx")),
        "vits": EXPECTED,
        "dictionary": digest(a.accent),
        "vits_seed": SEED,
        "threads": 1,
        "modes": list(MODES),
        "views_ms": [0, 220],
        "columns": ["vits", "live", "difference", "lower_95", "upper_95"],
        "scope": "Same 30 written household prompts, rates and target moods. cl15 uses normal-volume dialogue expressions. VITS uses the three available style codes with bright for playful/joy/surprised, calm for calm, neutral otherwise. Separate voices. VITS streams at 16 kHz and is resampled to 24 kHz before analysis, so high-frequency measures are not comparable. CPU times recorded in different runs are descriptive only. No speech or weight transfer.",
    }
    data = {"header": header, "records": []}
    if a.resume:
        old = json.loads(path.read_text(encoding="utf8"))
        if old["header"] != header or len(old["records"]) < a.resume:
            raise ValueError("changed VITS run")
        data["records"] = old["records"][: a.resume]
    if a.resume < len(rows):
        voice = Voice(a.vits, threads=1, accent=a.accent)
        list(voice.stream("Я на месте. Ты меня слышишь?", seed=0))
        judge = Judge(a.asr)
        for i, row in enumerate(rows):
            if i < a.resume:
                continue
            pcm, info = render(voice, row, i)
            score = assess(judge, row[0], row[2], pcm)
            score.update(observations(pcm, []), boundary=None)
            data["records"].append({**score, **info})
            if a.audio:
                sf.write(a.work / f"vits-{i:02}.wav", pcm, 24000, subtype="PCM_16")
            if (i + 1) % 2 == 0:
                save(path, data)
                print("Scored VITS", i + 1, flush=True)
    home = json.loads(a.audit.read_text(encoding="utf8"))
    save(a.out, comparator(home, data, rows))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--vits", type=Path, default=Path("runs/timbre"))
    p.add_argument("--accent", type=Path, default=Path(".local/models/accent.bin"))
    p.add_argument("--asr", type=Path, default=Path(".local/models"))
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--audit", type=Path, required=True)
    p.add_argument("--out", type=Path, default=Path("reports/voice_turn_vits.json"))
    p.add_argument("--audio", action="store_true")
    p.add_argument("--resume", type=int, choices=range(31), default=0)
    run(p.parse_args())
