"""Offline diagnostic of pauses, local pitch steps and within-take consistency.

Only numeric summaries and the public sample basenames enter the report. PCM,
filterbanks, pitch tracks, embeddings and controlled perturbations stay in RAM.
A similarity score is a relative acoustic measurement, never an identity test.
"""

from __future__ import annotations

import argparse
import io
import json
import math
import zipfile
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy import fft, signal

from shira.ocr import session

SR = 16000
HOP = 160
PART = 110  # 1.10 s of foreground frames for a fixed-length comparison.
GAP_FRAMES = 12
SPEED_RATIO = (3, 2)


def mono(samples, sr):
    """Downmix and resample with a polyphase anti-aliasing filter."""
    x = np.asarray(samples, dtype=np.float32)
    if x.ndim == 2:
        x = x.mean(1)
    if x.ndim != 1 or not len(x) or not np.isfinite(x).all() or sr <= 0:
        raise ValueError("invalid waveform")
    if sr == SR:
        return x
    divisor = math.gcd(sr, SR)
    return signal.resample_poly(x, SR // divisor, sr // divisor)


def runs(mask):
    """Contiguous true intervals as half-open indices."""
    return np.flatnonzero(np.diff(np.r_[False, mask, False])).reshape(-1, 2)


def db(x):
    return 10.0 * np.log10(np.maximum(1.0e-12, x))


def levels(x):
    # A 10 ms grid counts whole bins only. Edges are not internal pauses.
    y = x[: len(x) // HOP * HOP].reshape(-1, HOP)
    level = db(np.mean(np.square(y), axis=1))
    threshold = (
        max(-65.0, float(np.percentile(level, 90)) - 30.0) if len(level) else -65.0
    )
    return level, threshold


def pauses(level, threshold):
    active = np.flatnonzero(level > threshold)
    if not len(active):
        return {
            "has_foreground": False,
            "leading_ms": 10 * len(level),
            "trailing_ms": 0,
            "gaps_ms": [],
            "intervals_ms": [],
            "includes_long_zero_ms": [],
            "other_gaps_ms": [],
            "longest_ms": None,
            "gap_fraction": None,
            "zero_runs_200ms": 0,
            "abrupt_dropouts": 0,
        }
    start, end = int(active[0]), int(active[-1]) + 1
    gaps, intervals, with_zero, other = [], [], [], []
    for i, j in runs(level[start:end] <= threshold):
        if j - i < GAP_FRAMES:
            continue
        duration = 10 * int(j - i)
        gaps.append(duration)
        intervals.append([10 * int(start + i), 10 * int(start + j)])
        has_zero = any(
            b - a >= 20 for a, b in runs(level[start + i : start + j] <= -100.0)
        )
        (with_zero if has_zero else other).append(duration)
    long_zeros = abrupt = 0
    # Count a hard cut only with strong immediate flanks. This excludes normal
    # closures and fades leading to deliberately inserted montage separators.
    for i, j in runs(level <= -100.0):
        if i <= start or j >= end:
            continue
        long_zeros += int(j - i >= 20)
        if 2 <= j - i < 20 and min(level[i - 1], level[j]) > threshold + 8:
            abrupt += 1
    return {
        "has_foreground": True,
        "leading_ms": 10 * start,
        "trailing_ms": 10 * (len(level) - end),
        "gaps_ms": gaps,
        "intervals_ms": intervals,
        "includes_long_zero_ms": with_zero,
        "other_gaps_ms": other,
        "longest_ms": max(gaps, default=0),
        "gap_fraction": round(sum(gaps) / (10 * (end - start)), 4),
        "zero_runs_200ms": long_zeros,
        "abrupt_dropouts": abrupt,
    }


def pitch_track(x, threshold):
    """Normalized autocorrelation, 40 ms frames with 10 ms hop, 75–500 Hz."""
    n = 640
    if len(x) < n:
        return np.empty(0)
    filt = signal.butter(4, [60, 1550], fs=SR, btype="bandpass", output="sos")
    filtered = signal.sosfiltfilt(filt, x)
    frames = np.lib.stride_tricks.sliding_window_view(filtered, n)[::HOP]
    lo, hi = int(SR / 500), int(SR / 75)
    spec = fft.rfft(frames, 2 * n, workers=1)
    corr = fft.irfft(np.abs(spec) ** 2, workers=1)[:, : hi + 2]
    power = np.cumsum(np.pad(frames**2, ((0, 0), (1, 0))), axis=1)
    lag = np.arange(hi + 2)
    denom = power[:, n - lag] + power[:, n : n + 1] - power[:, lag]
    nsdf = 2 * corr / np.maximum(1e-12, denom)
    mid = nsdf[:, lo : hi + 1]
    peaks = (mid >= nsdf[:, lo - 1 : hi]) & (mid > nsdf[:, lo + 1 : hi + 2])
    best = np.max(np.where(peaks, mid, 0.0), axis=1)
    eligible = peaks & (mid >= np.maximum(0.65, 0.9 * best[:, None]))
    reliable = eligible.any(1) & (db(power[:, n] / n) > threshold + 5)
    # The earliest near-optimal local maximum avoids harmonic multiples.
    chosen = np.argmax(eligible, axis=1) + lo
    idx = np.arange(len(chosen))
    a, b, c = [nsdf[idx, chosen + j] for j in (-1, 0, 1)]
    offset = np.clip((a - c) / np.minimum(-1e-10, 2 * (a - 2 * b + c)), -0.5, 0.5)
    return np.where(reliable, SR / (chosen + offset), np.nan)


def rounded(value):
    return round(float(value), 4) if value is not None and np.isfinite(value) else None


def pitch_summary(f0):
    voiced = np.isfinite(f0)
    values = f0[voiced]
    if not len(values):
        return {
            "voiced_s": 0.0,
            "median_hz": None,
            "range_st": None,
            "p95_step_st": None,
            "max_step_st": None,
            "largest_step_at_ms": None,
            "steps_over_4st": 0,
        }
    jumps = np.empty(0)
    count = 0
    peak_time = None
    if len(values) >= 6:
        # A step itself can invalidate two overlapping pitch frames. Permit
        # that 20 ms hole, but never compare across a longer unvoiced gap.
        idx = np.lib.stride_tricks.sliding_window_view(np.flatnonzero(voiced), 6)
        adjacent = idx[idx[:, -1] - idx[:, 0] <= 7]
        if len(adjacent):
            candidates = f0[adjacent]
            jumps = np.abs(
                12
                * np.log2(
                    np.median(candidates[:, :3], axis=1)
                    / np.median(candidates[:, 3:], axis=1)
                )
            )
            # Several analysis windows can cover one transition.
            positions = adjacent[jumps > 4.0, 3]
            if len(positions):
                # Approximate transition midpoint, including analysis-window center.
                center = adjacent[jumps.argmax(), 2:4]
                peak_time = int(20 + 5 * center.sum())
            count = int(bool(len(positions))) + int(
                np.count_nonzero(np.diff(positions) > 6)
            )
    q10, median, q90 = np.percentile(values, [10, 50, 90])
    return {
        "voiced_s": round(len(values) * 0.01, 2),
        "median_hz": rounded(median),
        "range_st": rounded(12 * np.log2(q90 / q10)),
        "p95_step_st": rounded(np.percentile(jumps, 95)) if len(jumps) else None,
        "max_step_st": rounded(jumps.max()) if len(jumps) else None,
        "largest_step_at_ms": peak_time,
        "steps_over_4st": count,
    }


def unit(x):
    norm = np.linalg.norm(x, axis=-1, keepdims=True)
    if not np.isfinite(norm).all() or (norm < 1.0e-8).any():
        raise ValueError("invalid acoustic representation")
    return x / norm


def mel_bank():
    def mel(f):
        return 1127 * np.log1p(f / 700.0)

    axis = mel(np.linspace(0.0, 8000.0, 257))
    centers = np.linspace(mel(20.0), mel(8000.0), 82)
    triangles = 1.0 - np.abs(axis[:, None] - centers[None, 1:-1]) / (
        centers[1] - centers[0]
    )
    return np.maximum(0.0, triangles).astype(np.float32)


BANK = mel_bank()


def fbank(x):
    """Log Mel filterbank before per-part centering, matching shira.voice_measure."""
    if len(x) < 400:
        return np.empty((0, 80), np.float32)
    y = np.lib.stride_tricks.sliding_window_view(x, 400)[::HOP] * 32768.0
    y = y.astype(np.float32, copy=False)
    y -= y.mean(axis=1, keepdims=True)
    y -= 0.97 * np.concatenate((y[:, :1], y[:, :-1]), axis=1)
    y *= np.hamming(400).astype(np.float32)
    power = np.abs(fft.rfft(y, 512, workers=1)) ** 2
    return np.log(np.maximum(power @ BANK, np.float32(1.192093e-7)))


class Timbre:
    """CAM++ analysis only. The model and reference are local files."""

    def __init__(self, model):
        self.judge = session(model, 1)
        self.name = self.judge.get_inputs()[0].name

    def embed(self, features):
        z = features - features.mean(0, keepdims=True)
        vector = self.judge.run(None, {self.name: z[None]})[0][0]
        return unit(vector)

    def representations(self, x):
        level, threshold = levels(x)
        mel = fbank(x)
        active = mel[level[1 : len(mel) + 1] > threshold]
        if len(active) < PART:
            raise ValueError("insufficient foreground")
        return np.stack((self.embed(mel), self.embed(active)))

    def compare(self, x, foreground, reference):
        mel = fbank(x)
        active = mel[foreground[1 : len(mel) + 1]]
        n = len(active) // PART
        result = {
            "reference_cos": None,
            "active_reference_cos": None,
            "edge_cos": None,
            "half_cos": None,
            "parts": n,
            "adjacent_min_cos": None,
            "adjacent_median_cos": None,
        }
        if not n:
            return result
        result["reference_cos"] = rounded(self.embed(mel) @ reference[0])
        result["active_reference_cos"] = rounded(self.embed(active) @ reference[1])
        if n >= 2:
            # No overlap. Compare equal amounts of foreground, independently
            # centered. The adjacent-parts minimum depends on the number of parts.
            first, last = self.embed(active[:PART]), self.embed(active[-PART:])
            result["edge_cos"] = rounded(first @ last)
            chunks = np.stack([self.embed(p) for p in np.array_split(active, n)])
            score = np.sum(chunks[:-1] * chunks[1:], axis=1)
            result["adjacent_min_cos"] = rounded(score.min())
            result["adjacent_median_cos"] = rounded(np.median(score))
            if n == 2:
                result["half_cos"] = result["adjacent_min_cos"]
            else:
                left, right = np.array_split(active, 2)
                result["half_cos"] = rounded(self.embed(left) @ self.embed(right))
        return result


def analyze(x, judge, reference):
    level, threshold = levels(x)
    return {
        "seconds": round(len(x) / SR, 3),
        "pause": pauses(level, threshold),
        "pitch": pitch_summary(pitch_track(x, threshold)),
        "timbre": judge.compare(x, level > threshold, reference),
    }


def energetic_cut(x, lo, hi):
    """An active interior boundary for reproducible negative controls."""
    level, _ = levels(x)
    indices = np.arange(round(len(level) * lo), round(len(level) * hi))
    if not len(indices) or indices.min() < 1:
        raise ValueError("sample too short for control")
    flank = np.minimum(level[indices - 1], level[indices])
    return int(indices[flank.argmax()]) * HOP


def controls(x):
    """Two separate corruptions of exactly the same clean recording, in RAM."""
    mid = energetic_cut(x, 0.4, 0.6)
    early = energetic_cut(x, 0.15, 0.35)
    warped = np.concatenate((x[:mid], signal.resample_poly(x[mid:], *SPEED_RATIO)))
    broken = np.concatenate(
        (
            x[:early],
            np.zeros(6 * HOP, np.float32),
            x[early:mid],
            np.zeros(90 * HOP, np.float32),
            x[mid:],
        )
    )
    return warped, broken


def reference_data(archive, prompt_ids):
    """Disjoint synthetic calibration and validation sets, excluding source prompts."""
    valid = []
    groups = [[], [], []]
    with zipfile.ZipFile(archive) as pack:
        for row in json.loads(pack.read("manifest.json")):
            key = row["id"]
            if key in prompt_ids:
                continue
            if row["split"] != "valid" and not key.startswith("studio-"):
                continue
            if not 0 < row["seconds"] < 20:
                raise ValueError("bad reference duration")
            x, sr = sf.read(io.BytesIO(pack.read(key + ".flac")), dtype="float32")
            if sr != SR or x.ndim != 1 or len(x) != round(row["seconds"] * SR):
                raise ValueError("incorrect reference format")
            level, threshold = levels(x)
            if (level[1:-1] > threshold).sum() < 2 * PART:
                continue
            if row["split"] == "valid":
                valid.append(x)
            elif row["split"] == "train":
                groups[row["style"]].append(x)
    if len(valid) < 3 or min(map(len, groups)) < 8:
        raise ValueError("insufficient clean calibration material")
    # Uniform coverage of source order in each style, selected before scoring.
    calibration = [
        clips[idx]
        for clips in groups
        for idx in np.linspace(0, len(clips) - 1, 8).round().astype(int)
    ]
    return valid, calibration


# Planned comparisons only. Lower cosine or higher step/gap triggers review.
MEASURES = {
    "reference_cos": ("timbre", "reference_cos", "low"),
    "active_reference_cos": ("timbre", "active_reference_cos", "low"),
    "edge_cos": ("timbre", "edge_cos", "low"),
    "half_cos": ("timbre", "half_cos", "low"),
    "adjacent_min_cos": ("timbre", "adjacent_min_cos", "low"),
    "f0_p95_st": ("pitch", "p95_step_st", "high"),
    "f0_max_st": ("pitch", "max_step_st", "high"),
    "longest_ms": ("pause", "longest_ms", "high"),
    "gap_fraction": ("pause", "gap_fraction", "high"),
    "abrupt_dropouts": ("pause", "abrupt_dropouts", "high"),
}


def distribution(rows):
    result = {}
    for name, (section, field, _) in MEASURES.items():
        values = [r[section][field] for r in rows if r[section][field] is not None]
        if not values:
            raise ValueError("empty reference statistic")
        q = np.percentile(values, [5, 50, 95])
        result[name] = {k: rounded(v) for k, v in zip(("p05", "p50", "p95"), q)}
    return result


def flags(row, calibration):
    interesting = []
    for name, (section, field, direction) in MEASURES.items():
        value = row[section][field]
        if value is None:
            continue
        q = calibration[name]
        if (direction == "low" and value < q["p05"]) or (
            direction == "high" and value > q["p95"]
        ):
            interesting.append(name)
    return interesting


def summarize(rows, calibration):
    checks = [flags(row, calibration) for row in rows]
    return {
        "n": len(rows),
        "quantiles": distribution(rows),
        "outside_clean_tail": {
            key: sum(key in row for row in checks) for key in MEASURES
        },
    }


def calibrate(judge, archive, prompts):
    valid, clean = reference_data(archive, prompts)
    vectors = np.stack([judge.representations(x) for x in valid])
    centroid = unit(vectors.sum(0))
    calibration = distribution([analyze(x, judge, centroid) for x in clean])
    heldout, warped, broken = [], [], []
    for x, v in zip(valid, vectors):
        # Even perturbed copies may not use their own embedding as reference.
        ref = unit(vectors.sum(0) - v)
        altered, paused = controls(x)
        heldout.append(analyze(x, judge, ref))
        warped.append(analyze(altered, judge, ref))
        broken.append(analyze(paused, judge, ref))
    stats = {
        "clean_calibration": {
            "n": len(clean),
            "per_style": 8,
            "quantiles": calibration,
        },
        "heldout_clean": summarize(heldout, calibration),
        "tail_resampled_3_to_2_duration": summarize(warped, calibration),
        "inserted_60_and_900ms_silence": summarize(broken, calibration),
    }
    return centroid, stats


def sound(path):
    with sf.SoundFile(path) as f:
        if not 0 < len(f) <= f.samplerate * 240:
            raise ValueError("invalid sample length")
        return mono(f.read(dtype="float32"), f.samplerate)


def paired_takes(judge, originals):
    """Two different scripts generated with the same prompt in the local trial."""
    pairs = {}
    for name, left in originals.items():
        prefix = name.removesuffix("-0.wav")
        right = originals.get(prefix + "-1.wav")
        if prefix == name or right is None:
            continue
        try:
            a, b = judge.representations(left), judge.representations(right)
        except ValueError:
            continue
        pairs[prefix] = {
            "full_cos": rounded(a[0] @ b[0]),
            "active_cos": rounded(a[1] @ b[1]),
        }
    return pairs


def run(model, archive, moss, live, legacy_live, report):
    tests = sorted(moss.glob("studio-*-*-*.wav"))
    historic = sorted(legacy_live.glob("0*.wav"))
    examples = sorted(live.glob("*.wav"))
    if not tests or not (historic or examples):
        raise FileNotFoundError("expected local studio and live WAV files")
    judge = Timbre(model)
    prompts = {p.stem.rsplit("-", 1)[0] for p in tests}
    centroid, stats = calibrate(judge, archive, prompts)
    baseline = stats["clean_calibration"]["quantiles"]
    print("clean calibration", baseline, flush=True)
    print(
        "paired controls",
        {k: v.get("outside_clean_tail") for k, v in stats.items()},
        flush=True,
    )
    comparison = {}
    originals = {}
    for group, files in (
        ("studio", tests),
        ("legacy_live", historic),
        ("live", examples),
    ):
        rows = {}
        for path in files:
            x = sound(path)
            match = next(
                (
                    name
                    for name, sample in originals.items()
                    if np.array_equal(sample, x)
                ),
                None,
            )
            row = analyze(x, judge, centroid)
            if group == "studio":
                originals[path.name] = x
            elif match:
                row["same_pcm_as"] = match
            montage = group == "legacy_live" and path.name[:2] in (
                "01",
                "02",
                "03",
                "04",
                "05",
            )
            if group == "live" and "montage" in path.stem.casefold():
                montage = True
            row["scope"] = "montage" if montage else "single_take"
            if not montage:
                if row["pause"]["zero_runs_200ms"] >= 2:
                    row["scope"] = "possible_montage"
                row["review"] = flags(row, baseline)
            rows[path.name] = row
            print(
                path.name,
                row["timbre"]["half_cos"],
                row["pause"]["longest_ms"],
                row["pitch"]["max_step_st"],
                row.get("review", "montage"),
                flush=True,
            )
        comparison[group] = rows
    results = {
        "method": {
            "sample_rate_hz": SR,
            "onnx_cpu_threads": 1,
            "references": "Synthetic voice2 valid utterances. Centroid excludes the paired utterance for clean and perturbed validation. Source prompt IDs excluded.",
            "calibration": "24 disjoint training clips, equally represented styles. Lower 5th percentile for cosine, upper 95th percentile for jumps and pauses. Review flags are descriptive.",
            "pauses": "10 ms RMS bins below max(-65 dBFS, p90 - 30 dB) for at least 120 ms. Outer silence excluded. Includes_long_zero_ms marks gaps containing 200+ ms below -100 dBFS. Abrupt cuts require 20 to 190 ms below -100 dBFS with strong flanks.",
            "pitch": "75 to 500 Hz normalized autocorrelation. Adjacent medians of three frames with <=20 ms total missing, in semitones. Events within 60 ms merge. Approximate time of the largest step only when above 4 semitones. No comparison across a pause.",
            "similarity": "Normalized CAM++ cosine, full and foreground-only, vs corresponding centroids. Within file compare foreground Mel frames, fixed 1.10 s edges, two halves and adjacent non-overlapping parts of >=1.10 s. Paired takes compare two scripts with one prompt.",
            "controls": "Paired changes only in memory. Resample the tail to 1.5 times duration, changing pitch and formants. Separately insert 60 and 900 ms digital gaps.",
            "scope": "The first five legacy files are known montages. Two or more inner digital silences of at least 200 ms mark other files as possible montages. Their diagnostics require listening context.",
            "limits": "Acoustic diagnostics only. No claim about perceptual naturalness, identity or intelligibility. Expressive pitch and octave-tracking errors can trigger flags. F0 step tails alone have low sensitivity to the speed perturbation. Minima depend on clip duration. Intentional montages and nonverbal gestures are not comparable to single takes.",
        },
        "calibration": stats,
        "paired_takes": paired_takes(judge, originals),
        **comparison,
    }
    report.parent.mkdir(exist_ok=True, parents=True)
    report.write_text(
        json.dumps(results, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf8",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=Path("data/raw/camp.onnx"))
    parser.add_argument(
        "--archive", type=Path, default=Path("data/raw/voice2/voice.zip")
    )
    parser.add_argument("--moss", type=Path, default=Path("/workspace/scratch/moss"))
    parser.add_argument("--live", type=Path, default=Path("/workspace/Shiro-live"))
    parser.add_argument(
        "--legacy-live", type=Path, default=Path("/workspace/Shira-live")
    )
    parser.add_argument("--report", type=Path, default=Path("reports/continuity.json"))
    run(**vars(parser.parse_args()))
