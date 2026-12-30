"""Independent check for normal-volume cl15 dialogue through DesktopVoice.

Deliveries have explicit, fixed affect controls as in automatic dialogue.
The observer records clock boundaries, without editing durations or PCM.
Each output is played again without the observer before saving a report.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from time import process_time

import numpy as np
import soundfile as sf

from bench.voice_cadence import compare
from bench.voice_challenge import verified_count
from bench.voice_clock import ROOT, digest
from bench.voice_endings import signature
from bench.voice_groups import assess, category
from bench.voice_links import save
from bench.voice_noise import Judge
from bench.voice_req_live import describe
from bench.voice_turn_eval import observations, probe, stats
from bench.voice_turn_homes import SIGNATURE, board
from shira.mel_emphasis import SOURCE
from shira.mel_sampler import DesktopVoice

MODES = ("previous", "live")


def render(voice, row):
    _, style, text, rate, expression = row
    begin = process_time()
    stream = voice.stream(text, style=style, rate=rate, expression=expression)
    first = next(stream)
    start_ms = (process_time() - begin) * 1000
    pcm = np.concatenate([first, *stream])
    ratio = (process_time() - begin) * 24000 / len(pcm)
    return pcm, {
        "hash": hashlib.sha256(pcm.tobytes()).hexdigest(),
        "cpu_first": start_ms,
        "cpu_rtf": ratio,
        "duration": len(pcm) / 24,
    }


def verify(voice, rows, records):
    for i, row in enumerate(rows):
        for mode in MODES[:: 1 if i % 2 else -1]:
            voice.turn_pauses = "prior" if mode == "live" else False
            _, measured = render(voice, row)
            if measured["hash"] != records[mode][i]["hash"]:
                raise ValueError(f"unmatched replay {mode} {i}")
            records[mode][i].update(measured)
        if (i + 1) % 8 == 0:
            print("Replayed", i + 1, flush=True)


def summary(data):
    rows = list(board())
    records = data["records"]
    if any(len(records[k]) != len(rows) for k in MODES):
        raise ValueError("incomplete audit")
    a, b = [records[k] for k in MODES]
    metrics = compare(records, *MODES)
    metrics["timing"] = stats(a, b)
    for key in ("cpu_first", "cpu_rtf"):
        metrics[key] = [describe([item[key] for item in arm]) for arm in (a, b)]
    groups = {}
    for name in sorted({x[0] for x in rows}):
        arms = [
            [arm[i] for i, row in enumerate(rows) if row[0] == name] for arm in (a, b)
        ]
        result = category(*arms)
        if name == "protected" and result["changed"]:
            raise ValueError("changed protected controls")
        result.update(stats(*arms))
        groups[name] = result
    return {
        **data["header"],
        "measurements": metrics,
        "groups": groups,
        "replayed_hashes": len(rows) * 2,
    }


def run(a):
    rows = list(board())
    if signature(rows) != SIGNATURE:
        raise ValueError("modified text or settings")
    checked = verified_count(
        [(s, t) for _, s, t, *_ in rows], ROOT, ROOT / "cl15/report.json"
    )
    voice = DesktopVoice(a.base, threads=1)
    if (
        voice.identity != SOURCE
        or not voice.tint
        or not voice.boundaries
        or not voice.reactions
    ):
        raise ValueError("complete cl15 setup required")
    voice.fast_cpu = False
    list(voice.stream("Я на месте. Ты меня слышишь?"))
    header = {
        "signature": SIGNATURE,
        "source": SOURCE,
        "examples_checked": checked,
        "boundaries": digest(a.base / "voice_boundaries.npz"),
        "tint": digest(a.base / "voice_tint.npz"),
        "recognition": digest(a.asr / "tone.onnx"),
        "speaker_space": digest(Path("data/raw/camp.onnx")),
        "gain_db": 0,
        "question_base": 34,
        "modes": list(MODES),
        "views_ms": [0, 220],
        "columns": ["previous", "live", "difference", "lower_95", "upper_95"],
        "scope": "48 previously unrendered turns, normal output level, one CPU thread. Fixed expressions including 12 protected controls. Paired utterance bootstrap. Process CPU times through the first yielded PCM and the complete utterance, excluding the recognition and output drivers. Pause observations from unmodified punctuation boundaries of regular speech only.",
    }
    a.work.mkdir(parents=True, exist_ok=True)
    path = a.work / "scores.json"
    records = {k: [] for k in MODES}
    if a.resume:
        old = json.loads(path.read_text(encoding="utf8"))
        if old["header"] != header or any(
            len(old["records"][k]) < a.resume for k in MODES
        ):
            raise ValueError("unmatched checkpoint")
        records = {k: old["records"][k][: a.resume] for k in MODES}
    data = {"header": header, "records": records}
    if a.resume < len(rows):
        judge = Judge(a.asr)
        for i, row in enumerate(rows):
            if i < a.resume:
                continue
            cache = {}
            group, _, text, *_ = row
            for mode in MODES[:: 1 if i % 2 else -1]:
                voice.turn_pauses = "prior" if mode == "live" else False
                marks = []
                with probe(voice, "stock", marks):
                    pcm, info = render(voice, row)
                h = info["hash"]
                if h not in cache:
                    result = assess(judge, group, text, pcm)
                    result.update(observations(pcm, marks), boundary=None)
                    cache[h] = result
                records[mode].append({**cache[h], **info})
                if a.audio and not (a.work / (h + ".wav")).exists():
                    sf.write(a.work / (h + ".wav"), pcm, 24000, subtype="PCM_16")
            if (i + 1) % 2 == 0:
                save(path, data)
                print("Scored", i + 1, group, flush=True)
        del judge
    verify(voice, rows, records)
    save(path, data)
    save(a.out, summary(data))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", type=Path, default=Path(".local/models"))
    p.add_argument("--asr", type=Path, default=Path(".local/models"))
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--resume", type=int, choices=range(49), default=0)
    p.add_argument("--audio", action="store_true")
    p.add_argument("--out", type=Path, default=Path("reports/voice_turn_live.json"))
    run(p.parse_args())
