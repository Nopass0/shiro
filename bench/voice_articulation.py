"""Reproducible short-Russian speech tests. No audio device, remote models or prompts.

All utterances are synthetic development material. The samples optionally
written by --listen live outside the model and are not used by the synthesizer.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import os
import time
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly

from bench.hearing import edit
from bench.voice_quality import measure
from shira.hearing import Listener
from shira.language import clean
from shira.mel_sampler import DesktopVoice

RATE = 24_000
DEV = (
    "Я здесь.",
    "Сейчас открою.",
    "Щёлкнула не туда.",
    "Слышишь меня?",
    "Ещё чуть-чуть.",
    "Всё получилось.",
    "Давай сначала проверю.",
)
CHECK = (
    "Что у нас с почтой?",
    "Кажется, я нашла ошибку.",
    "Подожди, пожалуйста, я сверю два списка.",
)
# Diagnostic contrasts. Same two-word construction across a range of consonants.
START = ("Я здесь.", "Я тут.", "Я жду.", "Я вижу.", "Я слышу.", "Я пойду?")
START_TRANSFER = (
    "Я сплю.",
    "Я знаю.",
    "Я смогу.",
    "Я скажу.",
    "Я боюсь.",
    "Я сижу.",
    "Я хочу.",
    "Я жива.",
)
CLAUSES = (
    "Я здесь. Всё в порядке, давай ещё раз, без спешки.",
    "Я тут. А тебя, кажется, не слышно.",
    "Я жду. Скажи, когда можно начинать.",
    "Я слышу. Это у нас за дверью?",
    "Я вижу. Погоди, а где сама таблица?",
    "Я сплю! Кто там опять шумит?",
    "Я знаю. Давай подумаем вместе.",
    "Я смогу. Дай мне ещё одну минуту.",
    "Я скажу. Обещаешь не смеяться?",
    "Я боюсь. А вдруг мы потеряем все данные?",
    "Я всё. Сейчас расскажу, что получилось.",
    "Я сплю. Ты мне приснился.",
    "Я жду! А ты где сейчас?",
    "Я здесь. Как у тебя дела?",
    "Я здесь! Смотри, кто пришёл.",
    "Я сплю? Но почему я тебя слышу?",
    "Я приду. Ты только подожди немного.",
    "Я тут! Уже смотрю на экран.",
)
STRESS = (
    "Сейчас открою.",
    "Открою список.",
    "Сначала открою окно.",
    "Закрою вкладку.",
    "Потом закрою дверь.",
    "Закрою лишнее.",
    "Я прикрою окно.",
    "Пожалуй, прикрою дверь.",
)
STYLES = (("neutral", None), ("calm", None), ("playful", None), ("neutral", 917))
# (Euler steps, initial-state standard deviation, time exponent).
PROFILES = {
    "normal": (4, 0.72, 1.0),
    "cool": (4, 0.60, 1.0),
    "cold": (4, 0.48, 1.0),
    "warm": (4, 0.84, 1.0),
    "early": (4, 0.72, 1.25),
    "late": (4, 0.72, 0.80),
    "more": (6, 0.72, 1.0),
}
SIGNAL = (
    "hnr_db",
    "hnr_p10_db",
    "weak_core_pct",
    "interharmonic_db",
    "f0_hz",
    "span_st",
    "vowel_hf_floor_db",
    "sibilant_hf_p90_db",
    "vowel_2_4k_db",
    "vowel_8_12k_db",
    "clipped_pct",
)


def _runs(mask):
    return np.flatnonzero(np.diff(np.r_[False, mask, False])).reshape(-1, 2)


def frication(wave):
    """Measure unvoiced high-frequency regions, without modifying the samples.

    A local gap needs strong upper-band energy on both sides and no intervening
    low-band vowel. This is a temporal proxy, not a Russian phone recognizer.
    """
    x = np.asarray(wave, dtype=np.float32)
    if x.ndim != 1 or len(x) < 480 or not np.isfinite(x).all():
        raise ValueError("expected at least 20 ms of mono 24 kHz samples")
    frames = np.lib.stride_tricks.sliding_window_view(x, 480)[::120]
    window = np.hanning(480)
    ps = np.abs(np.fft.rfft(frames * window, axis=1)) ** 2
    ps *= 2 / (480 * np.sum(window**2))

    def db(lo, hi):
        return 10 * np.log10(np.maximum(ps[:, lo // 50 : hi // 50].sum(1), 1e-12))

    body, high = db(100, 1800), db(3500, 10500)
    all_db = db(100, 11600)
    peak = float(np.percentile(all_db, 90))
    live = all_db > max(-57, peak - 28)
    active = np.flatnonzero(live)
    hiss = high > np.maximum(body + 4, max(-52, peak - 23))
    bursts = [(i, j) for i, j in _runs(hiss) if j - i >= 4]
    lengths = [int(j - i) * 5 for i, j in bursts]
    depths = []
    for (_, i), (j, _) in itertools.pairwise(bursts):
        if not 1 <= j - i <= 6 or np.max(body[i:j]) > peak - 17:
            continue
        bound = min(
            float(np.median(high[i - 4 : i])), float(np.median(high[j : j + 4]))
        )
        depth = bound - float(np.min(high[i:j]))
        if depth >= 12:
            depths.append(round(depth, 3))
    # Inter-frame level change inside each fricative, excluding its own edges.
    interior = [np.abs(np.diff(high[i + 1 : j - 1])) for i, j in bursts if j - i >= 6]
    return {
        "leading_ms": int(active[0] * 5) if len(active) else None,
        "frication_ms": int(sum(lengths)),
        "frication_max_ms": max(lengths, default=0),
        "frication_gaps": len(depths),
        "frication_gap_db": max(depths, default=None),
        "frication_change_db": round(
            float(np.percentile(np.concatenate(interior), 90)), 3
        )
        if interior
        else None,
    }


def make(base, *, patched=False, gap=True):
    net = DesktopVoice(Path(base), threads=1, articulation=patched, calibrated=False)
    if not gap:
        net.synth.settings["onset_gap"] = 0
    return net


def synthesize(voice, text, style="neutral", seed=None, profile="normal"):
    steps, temp, schedule = PROFILES[profile]
    voice.synth.settings.update(steps=steps, temperature=temp, schedule=schedule)
    blocks, times = [], []
    cpu = time.process_time_ns()
    started = time.perf_counter_ns()
    for frame in voice.stream(text, mode=style, seed=seed):
        times.append((time.perf_counter_ns() - started) * 1e-6)
        if not blocks:
            first = (time.process_time_ns() - cpu) * 1e-6
        blocks.append(frame)
    wall = (time.perf_counter_ns() - started) * 1e-6
    elapsed = (time.process_time_ns() - cpu) * 1e-6
    if not blocks:
        raise ValueError("no generated PCM")
    x = np.concatenate(blocks).astype("f4") / 32768
    time_at = np.r_[0, np.cumsum([len(v) for v in blocks])[:-1]] * (1e3 / RATE)
    length = len(x) * (1e3 / RATE)
    return x, {
        "first_ms": round(times[0], 3),
        "required_ms": round(float(np.max(np.asarray(times) - time_at)), 3),
        "cpu_first_ms": round(first, 3),
        "rtf": round(wall / length, 6),
        "cpu_rtf": round(elapsed / length, 6),
        "length_ms": round(length, 3),
    }


def asr(ear, x):
    pcm = np.rint(np.clip(resample_poly(x, 2, 3), -1, 1) * 32767).astype("<i2")
    return clean(ear.transcribe(pcm))


def score(ear, text, x, *, shifted=False):
    target = clean(text).split()
    hypothesis = asr(ear, x)
    features = measure(x)
    result = {
        "words": len(target),
        "errors": edit(target, hypothesis.split()),
        "hyp": hypothesis,
        **{key: features[key] for key in SIGNAL},
        **frication(x),
    }
    if shifted:
        # ASR sensitivity only. The waveform for listening is unchanged.
        delayed = asr(ear, np.pad(x, (5280, 0)))
        result.update(errors_220=edit(target, delayed.split()), hyp_220=delayed)
    return result


def median(values):
    valid = [v for v in values if v is not None]
    return round(float(np.median(valid)), 4) if valid else None


def aggregate(rows):
    words = sum(r["words"] for r in rows)
    errors = sum(r["errors"] for r in rows)
    summary = {
        "cases": len(rows),
        "exact": sum(r["errors"] == 0 for r in rows),
        "words": words,
        "errors": errors,
        "wer": round(errors / words, 5),
        "frication_gaps": sum(r["frication_gaps"] for r in rows),
        "medians": {
            k: median(r[k] for r in rows)
            for k in (
                *SIGNAL,
                "length_ms",
                "leading_ms",
                "frication_ms",
                "frication_max_ms",
                "frication_change_db",
            )
        },
    }
    if all("errors_220" in r for r in rows):
        summary["errors_220"] = sum(r["errors_220"] for r in rows)
    return summary


def compare(left, right):
    if len(left) != len(right):
        raise ValueError("pair count changed")
    wins = sum(a["errors"] > b["errors"] for a, b in zip(left, right))
    losses = sum(a["errors"] < b["errors"] for a, b in zip(left, right))
    out = {"wer_wins": wins, "wer_losses": losses, "equal": len(left) - wins - losses}
    for key in (
        "hnr_db",
        "hnr_p10_db",
        "weak_core_pct",
        "interharmonic_db",
        "vowel_2_4k_db",
        "vowel_8_12k_db",
        "frication_change_db",
        "length_ms",
        "leading_ms",
    ):
        changes = [
            b[key] - a[key]
            for a, b in zip(left, right)
            if a[key] is not None and b[key] is not None
        ]
        out[key] = {
            "median_delta": median(changes),
            "positive": sum(v > 0 for v in changes),
            "paired": len(changes),
        }
    return out


def timing(samples):
    def pair(key):
        return [
            round(float(x), 4)
            for x in np.percentile([s[key] for s in samples], [50, 95])
        ]

    return {
        k: pair(k)
        for k in ("first_ms", "required_ms", "cpu_first_ms", "cpu_rtf", "rtf")
    }


def group(
    items,
    variants,
    ear,
    *,
    count=1,
    shifted=False,
    listen=None,
    camp=None,
    detail=False,
):
    """Interleave conditions. ASR and signal metrics always run outside timers."""
    if count < 1:
        raise ValueError("positive number of timing repeats required")
    labels = list(variants)
    waves = {k: [] for k in labels}
    rows = {k: [] for k in labels}
    speeds = {k: [] for k in labels}
    for i, (text, style, seed) in enumerate(items):
        for repeat in range(count):
            offset = (repeat + i) % len(labels)
            for name in labels[offset:] + labels[:offset]:
                voice, profile = variants[name]
                x, stats = synthesize(voice, text, style, seed, profile)
                speeds[name].append(stats)
                if repeat:
                    continue
                if listen is not None and i < 3:
                    import soundfile as sf

                    listen.mkdir(parents=True, exist_ok=True)
                    path = listen / f"{i + 1:02d}-{name}.wav"
                    if path.exists() or path.is_symlink():
                        raise FileExistsError(path)
                    sf.write(path, x, RATE, subtype="PCM_16")
                if camp is not None:
                    waves[name].append(x)
                data = score(ear, text, x, shifted=shifted)
                rows[name].append(
                    {
                        "ref": text,
                        "style": style,
                        "seed": seed,
                        "length_ms": stats["length_ms"],
                        **data,
                    }
                )
    if camp is not None:
        from bench.voice_continuity import fbank

        embeds = {
            k: camp.embed(fbank(resample_poly(np.concatenate(waves[k]), 2, 3)))
            for k in labels
        }
    else:
        embeds = {}
    first = labels[0]
    results = {}
    for name in labels:
        sub = rows[name]
        summary = aggregate(sub)
        summary["speed"] = timing(speeds[name])
        if camp is not None:
            summary["cam_cos_vs_first"] = round(float(embeds[first] @ embeds[name]), 5)
        if name != first:
            summary["vs_" + first] = compare(rows[first], sub)
        if detail:
            summary["cases_detail"] = sub
        else:
            summary["mistakes"] = [
                {k: r[k] for k in ("ref", "style", "seed", "hyp")}
                for r in sub
                if r["errors"]
            ]
        results[name] = summary
    return results


def load_voices(args):
    current = make(args.base)
    updated = make(args.base, patched=True)
    earlier = make(args.previous)
    dry = (
        make(args.base, patched=True, gap=False)
        if args.suite in ("starts", "all")
        else None
    )
    for net in (current, updated, earlier, dry):
        if net is not None:
            synthesize(net, "Так.")
    return current, updated, earlier, dry


def digest(path):
    hasher = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def run(args):
    from bench.voice_continuity import Timbre

    # Script, graphs and metrics can evolve independently. Pin each input in
    # the report and avoid mixing revisions if the checkout changes mid-run.
    files = [
        Path(__file__),
        Path("bench/voice_quality.py"),
        Path("bench/hearing.py"),
        Path("bench/voice_continuity.py"),
        Path("shira/articulation.py"),
        *(
            Path("shira") / f"{n}.py"
            for n in (
                "mel",
                "mel_sampler",
                "mel_stream",
                "hearing",
                "vocos",
                "ru_front",
                "pronounce",
            )
        ),
        args.asr / "tone.onnx",
        args.asr / "asr_vocab.json",
        args.camp,
    ]
    for base in (args.base, args.previous):
        files.append(base / "accent.bin")
        files.extend(
            base / "mel" / f"{s}.onnx" for s in ("text", "prior", "flow", "vocos")
        )

    def hashes():
        return {
            str(
                p.relative_to(Path.cwd())
                if p.is_absolute() and p.is_relative_to(Path.cwd())
                else p
            ): digest(p)
            for p in files
        }

    pinned = hashes()
    current, updated, earlier, dry = load_voices(args)
    ear = Listener(args.asr, 1, with_events=False)
    camp = Timbre(args.camp)
    report = {
        "scope": "Local fixed synthetic speech at 24 kHz, one CPU thread. Development diagnostics only. No music, device, private recordings, training, PCM filters or remote services.",
        "method": [
            "Loaded DesktopVoice and the native streaming _emit. The adjusted variant uses the production onset cue, duration margins, isolated two-word introductions and stress fixes. The same controller settings are used on both graphs.",
            "Seven development prompts. Three additional controls first synthesized after choosing the hooks and schedule candidate. These longer controls test non-regression, not broad generalization.",
            "T-One greedy 16 kHz recognition after rational resampling. Case and punctuation insensitive, ё equals е. An optional second recognition pads 220 ms of silence only at the recognizer input.",
            "Timing arrays are warm p50 and p95, interleaved variants. First is wall time to PCM. Required includes protection against later buffer starvation. CPU figures exclude scheduling delays. Signal and recognition checks are outside timers.",
            "CAM++ cosine between concatenated synthetic prompts and the group's first condition is a relative consistency diagnostic. It does not establish identity or naturalness.",
            "Sonorant HNR and weak-period metrics follow bench.voice_quality. Frication uses 20 ms Hann windows, 5 ms grid, 3.5 to 10.5 kHz at least 4 dB above 0.1 to 1.8 kHz for 20 ms. A drop requires at least 12 dB loss for up to 30 ms between two regions without strong voicing. No detected gaps does not rule out an audible defect.",
            "Different styles and seeds of one text are correlated. Differences compare corresponding utterances. Alternative solver settings are diagnostics only.",
        ],
        "threads": 1,
        "timing_repeats": args.repeats,
        "affinity_count": len(os.sched_getaffinity(0))
        if hasattr(os, "sched_getaffinity")
        else None,
        "checkpoints": {"current": current.identity, "earlier": earlier.identity},
        "steps_temperature_schedule": PROFILES,
        "sha256": pinned,
        "groups": {},
    }

    def check(key, prompts, variants, *, styles=(("neutral", None),), **kwargs):
        items = [(t, s, seed) for s, seed in styles for t in prompts]
        value = group(items, variants, ear, **kwargs)
        report["groups"][key] = value
        print(
            key,
            " ".join(
                f"{k}={v['exact']}/{v['cases']}, errors={v['errors']}/{v['words']}"
                for k, v in value.items()
            ),
            flush=True,
        )

    base = {"cl15": (current, "normal"), "adjusted": (updated, "normal")}
    if args.suite in ("core", "all"):
        primary = {**base, "adv1": (earlier, "normal"), "adjusted08": (updated, "late")}
        check(
            "dev",
            DEV,
            primary,
            count=args.repeats,
            shifted=True,
            camp=camp,
            detail=True,
            listen=args.listen,
        )
        check(
            "check",
            CHECK,
            primary,
            count=args.repeats,
            shifted=True,
            camp=camp,
            detail=True,
        )
        check("stress", STRESS, base, shifted=True, camp=camp, detail=True)
    if args.suite in ("texture", "all"):
        check("solver", DEV, {k: (updated, k) for k in PROFILES}, camp=camp)
        check(
            "speaker_modes",
            DEV,
            {"normal": (updated, "normal"), "late": (updated, "late")},
            styles=STYLES[1:],
            camp=camp,
        )
    if args.suite in ("starts", "all"):
        starts = {**base, "lead_only": (dry, "normal")}
        check("starts", START, starts, styles=STYLES, camp=camp)
        check("starts_transfer", START_TRANSFER, starts, styles=STYLES, camp=camp)
        check(
            "starts_style",
            START + START_TRANSFER,
            base,
            styles=(("focused", None), ("serious", None)),
            camp=camp,
        )
    if args.suite in ("clauses", "all"):
        check("clauses", CLAUSES, base, styles=STYLES[:3], camp=camp)
    if hashes() != pinned:
        raise RuntimeError("Changed benchmark inputs. Run on a stable checkout.")
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", type=Path, default=Path("runs/mel90-base"))
    p.add_argument("--previous", type=Path, default=Path(".local/models"))
    p.add_argument("--asr", type=Path, default=Path(".local/models"))
    p.add_argument("--camp", type=Path, default=Path("data/raw/camp.onnx"))
    p.add_argument(
        "--suite",
        choices=("core", "starts", "clauses", "texture", "all"),
        default="core",
    )
    p.add_argument(
        "--listen",
        type=Path,
        help="Optional directory for numbered synthetic WAV comparisons",
    )
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--report", type=Path, required=True)
    args = p.parse_args()
    if args.repeats < 1:
        p.error("--repeats must be positive")
    if args.report.exists() or args.report.is_symlink():
        p.error("use a fresh report path")
    report = run(args)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    with args.report.open("x", encoding="utf8") as f:
        json.dump(report, f, indent=2, allow_nan=False, ensure_ascii=False)
        f.write("\n")


if __name__ == "__main__":
    main()
