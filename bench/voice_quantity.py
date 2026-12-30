"""Check Russian size and quantity readings with both text and audio evidence.

The diagnostic learns from private aligned tracks, never from recordings of
the prompts. T-One and speaker features use the complete ordinary waveform.
The same synthesis clock locates each measured vowel even in the spectral-only
probe. This is a stress proxy and cannot establish perceptual naturalness.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from unittest.mock import patch

import numpy as np
import soundfile as sf
import torch

from bench.voice_agreement import TOKEN, target
from bench.voice_cadence import compare
from bench.voice_challenge import verified_count
from bench.voice_clock import ROOT, digest
from bench.voice_endings import signature
from bench.voice_groups import assess
from bench.voice_links import save
from bench.voice_noise import Judge
from bench.voice_quantity_board import CONTROLS, DEVELOPMENT, MANUAL, TRANSFER
from bench.voice_quantity_fit import VOWELS, project, train
from bench.voice_turn_live import render
from shira import mel_stream, mel_stress, mel_turn
from shira.mel_emphasis import SOURCE
from shira.mel_sampler import DesktopVoice
from shira.russian_flow import Voc
from shira.vocos import HOP

SIGNATURE = "766aa2507d5d4e2eea8d11a2515909e50070f42a616e2f8aa3b03bb178269e8d"
MODES = ("previous", "current")


def locate(voice, row, wanted):
    """Read spans and exact inserted silence in the actually generated PCM."""
    original = mel_stream.letters
    warp = mel_stream.stretch
    extend = mel_turn.extend
    plain = ""
    clocks = []

    def note(text, *args):
        nonlocal plain
        plain = text.replace("+", "")
        return original(text, *args)

    def timed(d):
        if len(d) != len(plain):
            raise ValueError("clock does not match characters")
        clocks.append((plain, d.copy(), []))
        return warp(d)

    def gaps(pcm, start, rests):
        y = extend(pcm, start, rests)
        if y is not pcm:
            n = 0
            for rest in rests:
                a = rest.frame * HOP - start
                if 0 <= a <= len(pcm) - HOP:
                    part = pcm[a : a + HOP]
                    if extend(part, rest.frame * HOP, (rest,)) is not part:
                        clocks[-1][2].append(rest)
                        n += rest.frames * HOP
            if n != len(y) - len(pcm):
                raise ValueError("unobserved silence")
        return y

    with (
        patch.object(mel_stream, "letters", note),
        patch.object(mel_stream, "stretch", timed),
        patch.object(mel_turn, "extend", gaps),
    ):
        pcm, info = render(voice, row)
    start = 0
    spans = []
    for plain, d, rests in clocks:
        edge = np.r_[0, np.cumsum(d)]
        adjusted = edge.copy()
        for rest in rests:
            adjusted[edge > rest.frame] += rest.frames
        for m in TOKEN.finditer(plain):
            if m[0] == wanted:
                if spans:
                    raise ValueError("ambiguous target word")
                for i in range(*m.span()):
                    if plain[i] in VOWELS:
                        spans.append((start + adjusted[i], start + adjusted[i + 1]))
        # The inverse STFT returns n - 1 hops per conditioned window.
        start += int(adjusted[-1]) - 1
    if not spans or start * HOP != len(pcm):
        raise ValueError(f"unmeasured {wanted}: {spans}, {start} vs {len(pcm)//HOP}")
    return pcm, info, spans


def prominence(y, voc, models, spans, expected):
    vowels = [c for c in expected if c in VOWELS]
    idx = sum(c in VOWELS for c in expected.split("+")[0])
    mel = voc.condition(torch.from_numpy(y.astype("f") / 32768)).numpy()
    x = project(mel, spans)
    result = {}
    if len(x) != len(vowels):
        raise ValueError("unmatched vowels")
    for mode in ("spectral", "duration_spectral"):
        logits = []
        for letter, feat in zip(vowels, x, strict=True):
            offset, beta = models[letter][mode]
            logits.append(float(beta[0] + feat[offset:] @ beta[1:]))
        result[mode] = int(np.argmax(logits) == idx)
        result[mode + "_logits"] = np.round(logits, 3).tolist()
    return result


def compact(records):
    body = compare(records, *MODES)["all"]
    report = {
        k: body[k]
        for k in (
            "items",
            "reference_words_per_view",
            "error_sum",
            "last_word_errors",
            "timbre",
            "within",
            "hnr_db",
        )
    }
    for k in ("marked", "spectral", "duration_spectral"):
        report[k] = [sum(row[k] for row in records[m]) for m in MODES]
    report["rows"] = [
        {
            "key": b["key"],
            "expected": b["expected"],
            **{
                mode: {
                    k: x[k]
                    for k in (
                        "reading",
                        "spectral_logits",
                        "duration_spectral_logits",
                        "error_sum",
                    )
                }
                for mode, x in zip(MODES, (a, b), strict=True)
            },
        }
        for a, b in zip(*records.values(), strict=True)
    ]
    return report


def run(a):
    torch.set_num_threads(1)
    if signature((DEVELOPMENT, TRANSFER)) != SIGNATURE:
        raise ValueError("modified stress board")
    checked = verified_count(
        [(s, t.replace("+", "")) for _, s, t in DEVELOPMENT + TRANSFER],
        a.source,
        a.source / "cl15/report.json",
    )
    models, diagnostic = train(a.source)
    print("trained", flush=True)
    voc = Voc(a.vocoder)
    voice = DesktopVoice(a.base, threads=1, turn_pauses=True)
    if (
        voice.identity != SOURCE
        or voice.front.readings is None
        or not voice.tint
        or not voice.boundaries
    ):
        raise ValueError("missing cl15 profile")
    voice.fast_cpu = False
    judge = Judge(a.asr)
    a.work.mkdir(parents=True, exist_ok=True)
    report = {
        "source": SOURCE,
        "training_rows_checked": checked,
        "prompts": SIGNATURE,
        "recognition": digest(a.asr / "tone.onnx"),
        "vocoder_features": digest(a.vocoder / "vocos.pt"),
        "stress_table": digest(a.base / "voice_stress.bin"),
        "diagnostic": diagnostic,
        "arms": list(MODES),
        "views_ms": [0, 220],
        "columns": [
            "previous",
            "current",
            "difference",
            "paired_lower_95",
            "paired_upper_95",
        ],
        "scope": "24 development and 24 new verification sentences, one unmarked target word each. Controls check the accented text only. A vowel detector fitted on other words uses the clock to measure the emitted waveform. Spectral-only features still require that alignment. No perceptual accuracy claim. Timbral and ASR effects also include the normal stress-dependent seed change and are not a stress test.",
    }
    correction = mel_stress.everyday
    controls = []
    for mode in MODES:
        with patch.object(
            mel_stress, "everyday", correction if mode == "current" else lambda *_: None
        ):
            controls.append(
                [voice.front.stress(t.replace("+", "")) for t in CONTROLS]
                + [voice.front.stress(t) for t, _ in MANUAL]
            )
    if controls[0] != controls[1]:
        raise ValueError("changed protected reading")
    for ref, observed in zip(CONTROLS, controls[1][: len(CONTROLS)], strict=True):
        j, k = target(ref)
        if TOKEN.findall(observed)[j] != k:
            raise ValueError("incorrect control")
    for (_, key), observed in zip(MANUAL, controls[1][len(CONTROLS) :], strict=True):
        if key not in TOKEN.findall(observed):
            raise ValueError("changed manual accent")
    report["unmodified_controls"] = len(controls[0])
    for group, rows in (("development", DEVELOPMENT), ("transfer", TRANSFER)):
        records = {m: [] for m in MODES}
        for i, (key, style, prompt) in enumerate(rows):
            idx, expected = target(prompt)
            wanted = expected.replace("+", "")
            text = prompt.replace("+", "")
            for mode in MODES[::-1] if i % 2 else MODES:
                with patch.object(
                    mel_stress,
                    "everyday",
                    correction if mode == "current" else lambda *_: None,
                ):
                    reading = TOKEN.findall(voice.front.stress(text))[idx]
                    y, info, spans = locate(
                        voice, (group, style, text, 1.0, {}), wanted
                    )
                diagnostic = prominence(y, voc, models, spans, expected)
                record = assess(judge, "quantity", text, y)
                if a.audio:
                    sf.write(a.work / f"{key}-{mode}.wav", y, 24000, subtype="PCM_16")
                records[mode].append(
                    dict(
                        key=key,
                        text=text,
                        style=style,
                        reading=reading,
                        expected=expected,
                        marked=int(reading == expected),
                        **info,
                        **diagnostic,
                        **record,
                    )
                )
            save(a.work / f"{group}.json", records)
            print(
                group,
                key,
                records["current"][-1]["spectral"],
                records["current"][-1]["error_sum"],
                flush=True,
            )
        report[group] = compact(records)
    save(a.out, report)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", type=Path, default=Path(".local/models"))
    p.add_argument("--asr", type=Path, default=Path(".local/models"))
    p.add_argument("--source", type=Path, default=ROOT)
    p.add_argument("--vocoder", type=Path, default=Path("data/raw/f5"))
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--audio", action="store_true")
    p.add_argument("--out", type=Path, default=Path("reports/voice_quantity.json"))
    run(p.parse_args())
