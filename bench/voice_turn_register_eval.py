"""Ablate register transport on exactly the 88 voice_turn examples.

The reference pass is replayed from a frozen per-utterance log. Every new
arm runs through the same single-threaded streaming client. Only identical
PCM (same SHA-256) can reuse its independent transcription.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from contextlib import contextmanager
from functools import partial
from pathlib import Path
from unittest.mock import patch

import numpy as np
import soundfile as sf

from bench import voice_turn
from bench import voice_turn_eval as audit
from bench import voice_turn_register as contour
from bench.voice_cadence import compare
from bench.voice_clock import digest
from bench.voice_endings import signature
from bench.voice_groups import assess, category
from bench.voice_links import save
from bench.voice_noise import Judge
from bench.voice_pacing import play
from bench.voice_turn_board import SIGNATURE, board
from shira.mel_emphasis import SOURCE
from shira.mel_sampler import DesktopVoice

MODES = ("clock", "soft", "tone")
PAIRS = (
    ("level", "clock"),
    ("clock", "soft"),
    ("clock", "tone"),
    ("turn", "soft"),
    ("turn", "tone"),
    ("level", "soft"),
    ("level", "tone"),
)


@contextmanager
def variant(voice, mode, style, model, marks):
    apply = partial(contour.adjust, mode=mode, style=style, model=model)
    with audit.probe(voice, "turn", marks), patch.object(voice_turn, "adjust", apply):
        yield


def summary(data):
    records = data["records"]
    prompts = list(board())
    checks = {}
    for l, r in PAIRS:
        x, y = records[l], records[r]
        leg = compare(records, l, r)
        leg["timing"] = audit.stats(x, y)
        leg["groups"] = {}
        for name in sorted({g for g, *_ in prompts}):
            arms = [
                [z[i] for i, (g, *_) in enumerate(prompts) if g == name] for z in (x, y)
            ]
            group = category(*arms)
            group.update(audit.stats(*arms))
            if name == "other" and group["changed"]:
                raise ValueError("unmatched protected controls")
            leg["groups"][name] = group
        checks[f"{l}_to_{r}"] = leg
    return {**data["header"], "checks": checks}


def validate(path, first):
    body = json.loads(path.read_text(encoding="utf8"))
    header = body["header"]
    if any(header[k] != v for k, v in first.items()):
        raise ValueError("reference metadata differ")
    return body


def run(a):
    prompts = list(board())
    if signature(prompts) != SIGNATURE:
        raise ValueError("updated prompts")
    frozen = {
        "signature": SIGNATURE,
        "source": SOURCE,
        "boundaries": digest(a.base / "voice_boundaries.npz"),
        "tint": digest(a.base / "voice_tint.npz"),
        "recognition": digest(a.asr / "tone.onnx"),
        "speaker_space": digest(Path("data/raw/camp.onnx")),
        "gain_db": voice_turn.GAIN_DB,
        "views_ms": [0, 220],
    }
    archived = validate(a.audit, frozen)
    ref = archived["records"]
    if any(len(values) != len(prompts) for values in ref.values()):
        raise ValueError("incomplete comparison run")
    fit = json.loads(a.fit.read_text(encoding="utf8"))
    model = np.array(fit["coefficients"], "f")
    if (
        fit["source"] != SOURCE
        or model.shape != (contour.DIM,)
        or not np.all(np.abs(model) < 10)
    ):
        raise ValueError("invalid register model")
    header = {
        **frozen,
        "examples_checked": archived["header"]["examples_checked"],
        "register": digest(a.fit),
        "modes": [*audit.MODES, *MODES],
        "scope": "Development comparisons after inspecting the 88-item dialogue set. Reference and turn arms from the earlier matched audit. Clock changes pause timing only. Soft and tone use the same clock plus learned rank transport. No speech used in the synthesizer. CPU times across separate runs are not comparable.",
    }
    voice = DesktopVoice(a.base, turn_pauses=False, threads=1)
    if voice.identity != SOURCE or not voice.boundaries or not voice.tint:
        raise ValueError("matching cl15 required")
    voice.fast_cpu = False
    list(voice.stream("Сегодня уже светло. Пойдём?"))
    judge = Judge(a.asr)
    a.work.mkdir(exist_ok=True, parents=True)
    path = a.work / "scores.json"
    records = {**ref, **{k: [] for k in MODES}}
    if a.resume:
        previous = validate(path, header)["records"]
        if any(len(previous[k]) < a.resume for k in MODES):
            raise ValueError("incomplete checkpoint")
        for key in MODES:
            records[key] = previous[key][: a.resume]
    data = {"header": header, "records": records}
    for i, (group, style, t, rate) in enumerate(prompts):
        if i < a.resume:
            continue
        cache = {v[i]["hash"]: v[i] for v in ref.values()}
        pos = i % len(MODES)
        for mode in MODES[pos:] + MODES[:pos]:
            marks = []
            with variant(voice, mode, style, model, marks):
                y, info = play(voice, style, t, rate)
            h = hashlib.sha256(y.tobytes()).hexdigest()
            if h != info["hash"]:
                raise ValueError("inconsistent PCM")
            if h not in cache:
                result = assess(judge, group, t, y)
                result.update(audit.observations(y, marks), boundary=None)
                cache[h] = result
            if a.audio and not (a.work / (h + ".wav")).exists():
                sf.write(a.work / (h + ".wav"), y, 24000, subtype="PCM_16")
            records[mode].append({**cache[h], **info})
        if (i + 1) % 4 == 0:
            print("Scored", i + 1, group, flush=True)
            save(path, data)
    save(a.out, summary(data))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", type=Path, default=Path(".local/models"))
    p.add_argument("--asr", type=Path, default=Path(".local/models"))
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--audit", type=Path, required=True)
    p.add_argument(
        "--fit", type=Path, default=Path("reports/voice_turn_register_fit.json")
    )
    p.add_argument(
        "--out", type=Path, default=Path("reports/voice_turn_register_eval.json")
    )
    p.add_argument("--audio", action="store_true")
    p.add_argument("--resume", type=int, default=0)
    run(p.parse_args())


if __name__ == "__main__":
    main()
