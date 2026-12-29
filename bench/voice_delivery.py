"""Independent h4 delivery ablations with fixed words, per-phoneme timing and noise."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from bench.voice_breath import (
    ACCENT,
    MODEL,
    PROMPTS,
    differences,
    masks,
    medians,
    seed,
    teacher_input,
)
from bench.voice_harmonics import Harmonics
from bench.voice_quality import _db, _q, measure

FIELDS = (
    "f0_hz",
    "span_st",
    "hnr_db",
    "hnr_p10_db",
    "weak_core_pct",
    "interharmonic_db",
    "vowel_hf_floor_db",
    "vowel_2_4k_db",
    "vowel_8_12k_db",
    "sibilant_hf_p90_db",
    "cepstral_peak_db",
    "pause_pct",
)
STYLES = {
    "playful": (1.0, 1.0),
    "less_code": (1.0, 0.60),
    "no_code": (1.0, 0.0),
    "less_control": (0.7, 1.0),
    "no_control": (0.0, 1.0),
    "neutral": (0.0, 0.0),
}


def fixed_timing(net, text):
    import torch

    from shira.mel import durations, letters

    ids, hints = letters(text)
    args = (
        torch.from_numpy(v) for v in (ids[None], hints[None], net.controls("playful"))
    )
    _, d = net.net.encode(*args, torch.ones((1, len(ids), 1)))
    return durations(d.numpy(), hints, net.settings["rate"])


def utterances(dataset):
    from shira.ru_front import RussianFront

    if dataset == "new":
        _, _, texts = teacher_input()
        return [
            (v, t, seed(i)) for i, (v, t) in enumerate(zip(PROMPTS, texts, strict=True))
        ]
    from bench.voice_noise import _both, _listen

    front = RussianFront(ACCENT)
    out = []
    for value in _both() if dataset == "standard_playful" else _listen():
        text = front.stress(value)
        digest = hashlib.blake2b(("playful/" + text).encode(), digest_size=8).digest()
        out.append((value, text, int.from_bytes(digest, "big")))
    return out


def parts(mel, bank, mask):
    power = bank.power(mel)
    total = power.sum(1)

    def band(selector):
        return _q(_db(power[:, selector].sum(1) / np.maximum(total, 1e-10))[mask])

    return {
        "raw_2_4": band(bank.presence),
        "raw_8_11": band(bank.air),
        "raw_4_10": band(bank.hf),
    }


def probe(voice, bank, dataset, judge=None, selections=None, natural=False):
    from shira.mel_sampler import interpretation

    ctrl = interpretation("neutral", 0, None, "playful")[1]
    configs = selections or STYLES
    rows = {k: [] for k in configs}
    for i, (value, text, start) in enumerate(utterances(dataset)):
        voice.settings.update(controls=ctrl, acting_gain=1.0)
        timing = fixed_timing(voice, text)
        marks = masks(text.replace("+", ""), timing, int(timing.sum()))
        for name, (controls, acting) in configs.items():
            voice.settings.update(
                controls=ctrl * np.float32(controls), acting_gain=acting
            )
            if natural:
                timing = fixed_timing(voice, text)
                marks = masks(text.replace("+", ""), timing, int(timing.sum()))
            mel = voice.sentence(
                text,
                "playful",
                np.random.default_rng(start),
                lambda: False,
                timing=timing,
            )
            if len(mel) != len(marks[0]):
                raise ValueError("duration changed during a controlled experiment")
            audio = voice.voc.render(mel)
            if dataset != "new":
                audio = (
                    np.floor(np.clip(audio * 1.58, -1, 32767 / 32768) * 32768).astype(
                        "f4"
                    )
                    / 32768
                )
            if judge:
                r = judge.score(i, value, audio)
            else:
                m = measure(audio)
                r = {"index": i, **{k: m[k] for k in FIELDS}}
            r.update(parts(mel, bank, marks[0]))
            r["seconds"] = len(audio) / 24000
            rows[name].append(r)
    results = {}
    for k, records in rows.items():
        info = {
            "medians": medians(records),
            "paired_vs_playful": differences(
                rows["playful"], records, (*FIELDS, "raw_2_4", "raw_8_11", "raw_4_10")
            ),
        }
        if judge:
            info["errors"] = sum(r["errors"] for r in records)
            info["words"] = sum(r["words"] for r in records)
            info["paired_recognition"] = differences(
                rows["playful"], records, ("errors", "timbre", "within", "seconds")
            )
        results[k] = info
    return results


def delivery(output, score=False, natural=False, standard=False):
    from shira.mel import Synth

    if output.exists():
        raise FileExistsError(output)
    net = Synth(
        "runs/mel",
        model=MODEL,
        threads=1,
        accent=ACCENT,
        steps=4,
        temperature=0.72,
        rate=1.09,
        schedule=1,
    )
    filt = Harmonics()
    judge = None
    if score:
        from bench.voice_noise import Judge

        judge = Judge()
    configs = {k: STYLES[k] for k in ("playful", "less_code")} if natural else STYLES
    result = {
        "natural_timing": natural,
        "controls_then_code": configs,
        "sha256": hashlib.sha256(MODEL.read_bytes()).hexdigest(),
    }
    for dataset in ("standard_playful",) if standard else ("new", "listen"):
        result[dataset] = probe(net, filt.bank, dataset, judge, configs, natural)
        for k, v in result[dataset].items():
            m = v["medians"]
            print(
                dataset,
                k,
                *[
                    m[z]
                    for z in (
                        "f0_hz",
                        "span_st",
                        "hnr_db",
                        "interharmonic_db",
                        "vowel_2_4k_db",
                        "vowel_8_12k_db",
                        "sibilant_hf_p90_db",
                        "raw_8_11",
                    )
                ],
                flush=True,
            )
    with output.open("x", encoding="utf8") as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--report", type=Path, required=True)
    p.add_argument("--score", action="store_true")
    p.add_argument(
        "--standard-playful",
        action="store_true",
        help="use EVAL+PROBE with playful style and local per-text seeds",
    )
    p.add_argument(
        "--natural",
        action="store_true",
        help="compare code gains 1 and 0.6 with their respective predicted durations",
    )
    args = p.parse_args()
    delivery(args.report, args.score, args.natural, args.standard_playful)
