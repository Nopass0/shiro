"""Audit optional breath timing on independent Russian conversation prompts.

Both regular and forced-probability variants call the shipped speech path.
Forcing removes the random draw only. All silence protections stay in force.
"""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
from unittest.mock import patch

import numpy as np
import soundfile as sf

from bench.voice_air_board import SIGNATURE, board
from bench.voice_challenge import verified_count
from bench.voice_clock import ROOT, digest
from bench.voice_endings import score, signature
from bench.voice_groups import interval
from bench.voice_links import save
from bench.voice_noise import Judge
from shira import mel_air
from shira.mel_emphasis import SOURCE
from shira.mel_pacing import frame_count
from shira.mel_sampler import DesktopVoice
from shira.mel_tint import profile_path

RATE = 24000
HOP = 256
ARMS = ("dry", "optional", "eligible")


def decibels(y):
    return 10 * np.log10(np.maximum(1e-12, y))


def spectral(y):
    frames = np.lib.stride_tricks.sliding_window_view(y, 512)[::128]
    p = abs(np.fft.rfft(frames * np.hanning(512)[None])) ** 2
    f = np.arange(257) * RATE / 512
    e = np.maximum(1e-12, p.sum(1))
    centroid = (p @ f) / e
    mean = (centroid * e).sum() / e.sum()
    high = decibels(p[:, f > 5500].sum() / e.sum())
    return float(mean), float(high)


def levels(y):
    return decibels((y.reshape(-1, HOP) ** 2).mean(1))


def local(x, y, start, extent):
    if len(x) != len(y) or len(x) % HOP:
        raise ValueError("modified speech clock")
    x, y = (v.astype("f") / 32768 for v in (x, y))
    lo, hi = start * HOP, (start + extent) * HOP
    ref = np.percentile(levels(x), 90)
    delta = y - x
    outside = np.concatenate((delta[:lo], delta[hi:]))
    area = y[lo:hi]
    loud = levels(area) - ref
    centre, high = spectral(area)
    return {
        "frames": int(extent),
        "centroid_hz": centre,
        "hf_db": high,
        "wet_median_db": float(np.median(loud)),
        "wet_peak_db": float(loud.max()),
        "dry_peak_db": float(levels(x[lo:hi]).max() - ref),
        "added_peak_db": float(levels(delta[lo:hi]).max() - ref),
        "outside_pcm": round(float(abs(outside).max(initial=0)) * 32768),
    }


def play(v, text, style, rate, variant, *, coupled=False):
    condition = v.synth._condition
    original = mel_air.pickup
    requested, active, eligible = [], [], []
    cursor = 0

    def trace(model, plain, spans, style, *args):
        requested.append(model.pause(plain, spans, style) is not None)
        for m in mel_air.BOUNDARY.finditer(plain):
            i = m.start()
            if 10 <= i <= len(plain) - 13:
                eligible.append(int(spans[i] + spans[i + 1]))
        item = original(model, plain, spans, style, *args)
        return tuple(item) if coupled and item else item

    def invoke(*args):
        nonlocal cursor
        item = condition(*args)
        if len(item) > 3 and item[3] is not None:
            start, air = item[3]
            if len(item) > 4:
                raise ValueError("gesture or timing edit collided with optional breath")
            active.append((cursor + int(start), len(air)))
        cursor += frame_count(item) - 1
        return item

    with (
        patch.object(mel_air, "pickup", trace),
        patch.object(
            mel_air, "CHANCE", 1.0 if variant == "eligible" else mel_air.CHANCE
        ),
        patch.object(v.synth, "_condition", invoke),
    ):
        pcm = np.concatenate(
            list(v.stream(text, style, rate, expression={"breath": variant != "dry"}))
        )
    if len(pcm) != HOP * cursor or len(active) > 1:
        raise ValueError("unexpected clock or multiple breaths")
    return pcm, active, any(requested), eligible


def summary(data):
    local_keys = (
        "frames",
        "centroid_hz",
        "hf_db",
        "wet_median_db",
        "wet_peak_db",
        "dry_peak_db",
        "added_peak_db",
        "outside_pcm",
    )
    report = {}
    dry = [r["dry"] for r in data]
    for mode in ARMS[1:]:
        arm = [r[mode] for r in data]
        changed = [i for i, r in enumerate(arm) if r["change"]]
        report[mode] = {
            "active": len(changed),
            "indices": changed,
            "groups": {
                name: sum(1 for i in changed if data[i]["group"] == name)
                for name in sorted({record["group"] for record in data})
            },
            "errors": [sum(x["errors"] for x in side) for side in (dry, arm)],
            "errors_on_changes": [
                sum(side[i]["errors"] for i in changed) for side in (dry, arm)
            ],
            "matching_hypotheses": sum(
                a["transcript"] == b["transcript"]
                for a, b in zip(dry, arm, strict=True)
            ),
            "timbre": interval(
                [dry[i]["timbre"] for i in changed], [arm[i]["timbre"] for i in changed]
            ),
            "hnr_db": interval(
                [dry[i]["hnr_db"] for i in changed], [arm[i]["hnr_db"] for i in changed]
            ),
            "quantiles": {
                key: np.percentile(
                    [arm[i]["change"][key] for i in changed], [0, 15, 50, 85, 100]
                )
                .round(4)
                .tolist()
                for key in local_keys
            }
            if changed
            else {},
        }
    return report


def run(a):
    prompts = list(board())
    if signature(prompts) != SIGNATURE:
        raise ValueError("different alignment board")
    verified = verified_count(
        [(s, t) for _, s, t, _ in prompts], ROOT, ROOT / "cl15/report.json"
    )
    v = DesktopVoice(a.base, threads=1)
    if v.identity != SOURCE or v.tint is None or v.dialogue is None:
        raise ValueError("need cl15 with tint and dialogue")
    v.fast_cpu = False
    list(v.stream("Готово."))
    judge = Judge(a.asr)
    a.work.mkdir(exist_ok=True, parents=True)
    records, counters = [], []
    for i, (group, style, text, rate) in enumerate(prompts):
        cache = {}
        current = {"group": group}
        dry = None
        for tag in ARMS:
            y, active, previous, sizes = play(
                v, text, style, rate, tag, coupled=a.coupled
            )
            if dry is None:
                dry = y
            if bool(active) == np.array_equal(dry, y):
                raise ValueError("unreported PCM change")
            if group == "other" and active:
                raise ValueError("negative control changed")
            key = hashlib.sha256(y.tobytes()).hexdigest()
            if key not in cache:
                row = score(judge, text, y)
                cache[key] = {
                    "hash": key,
                    "transcript": [row["hyp"], row["hyp_220"]],
                    "errors": row["error_sum"],
                    "words": row["words"],
                    "hnr_db": row["hnr_db"],
                    "timbre": row["timbre"],
                }
                if a.audio:
                    sf.write(a.work / (key + ".wav"), y, RATE, subtype="PCM_16")
            current[tag] = {
                **cache[key],
                "previous": previous,
                "change": local(dry, y, *active[0]) if active else None,
            }
            if active and not a.coupled and current[tag]["change"]["outside_pcm"]:
                raise ValueError("voice change outside a generated breath")
            if tag == "optional":
                counters.extend(sizes)
        if (
            current["optional"]["change"]
            and current["optional"]["hash"] != current["eligible"]["hash"]
        ):
            raise ValueError("probability gate changed the actual synthesis")
        records.append(current)
        if (i + 1) % 5 == 0:
            print(
                i + 1,
                group,
                sum(bool(r["optional"]["change"]) for r in records),
                flush=True,
            )
            save(a.work / "scores.json", {"signature": SIGNATURE, "rows": records})
    save(
        a.out,
        {
            "signature": SIGNATURE,
            "source": SOURCE,
            "training_examples_checked": verified,
            "dialogue": digest(a.base / "voice_dialogue.npz"),
            "tint": digest(profile_path(a.base)),
            "coupled": a.coupled,
            "asr": digest(a.asr / "tone.onnx"),
            "chance": mel_air.CHANCE,
            "frames_per_second": RATE / HOP,
            "items": len(records),
            "words_per_position": sum(r["dry"]["words"] for r in records),
            "positions_ms": [0, 220],
            "pcm_lengths_equal": True,
            "negative_controls_unchanged": True,
            "legacy": {
                "active": sum(r["optional"]["previous"] for r in records),
                "intervals": len(counters),
                "min_median_max_frames": np.percentile(counters, [0, 50, 100]).tolist()
                if counters
                else [],
            },
            "quantiles": [0, 15, 50, 85, 100],
            "measurement": "energies in dB relative to each utterance's p90 block RMS, PCM signed 16-bit",
            "probes": summary(records),
        },
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", type=Path, default=Path(".local/models"))
    p.add_argument("--asr", type=Path, default=Path(".local/models"))
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--audio", action="store_true")
    p.add_argument("--coupled", action="store_true")
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    if args.out is None:
        report = "voice_air_coupled" if args.coupled else "voice_air"
        args.out = Path("reports") / f"{report}.json"
    run(args)


if __name__ == "__main__":
    main()
