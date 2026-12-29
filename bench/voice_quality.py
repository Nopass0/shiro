"""Independent, local diagnostics of 24 kHz speech. No MOS or speaker scoring.

Input and analysis tracks remain in memory. The CLI saves numeric summaries
only. Use --suite for the project's paired controls and synthetic defects.
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy import fft, ndimage, signal

SR = 24000
HOP = 240
WIN = 1200
NFFT = 2048
LO, HI = SR // 500, SR // 75
STEP = 10
FREQ = fft.rfftfreq(NFFT, 1 / SR)
WINDOW = signal.windows.hann(WIN, sym=False).astype(np.float32)
EPS = 1e-14


def _db(power):
    return 10 * np.log10(np.maximum(power, EPS))


def _q(a, p=50):
    z = np.asarray(a)
    return round(float(np.percentile(z, p)), 3) if z.size else None


def _pct(num, den):
    return round(100 * float(num) / float(den), 3) if den else None


def _runs(mask):
    return np.flatnonzero(np.diff(np.r_[False, mask, False])).reshape(-1, 2)


def _mono(samples, sr):
    x = np.asarray(samples, dtype=np.float32)
    if x.ndim == 2:
        x = x.mean(axis=1)
    if (
        x.ndim != 1
        or not len(x)
        or not np.isfinite(x).all()
        or not 1000 <= sr <= 384000
    ):
        raise ValueError("expected nonempty finite mono or interleaved audio")
    if sr != SR:
        d = math.gcd(sr, SR)
        x = signal.resample_poly(x, SR // d, sr // d)
    return np.ascontiguousarray(x, np.float32)


def read(path):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(path)
    if path.suffix.lower() in {".mp4", ".m4a", ".mkv", ".mov", ".webm"}:
        out = subprocess.run(
            [
                "ffmpeg",
                "-nostdin",
                "-v",
                "error",
                "-threads",
                "1",
                "-filter_threads",
                "1",
                "-protocol_whitelist",
                "file,pipe",
                "-i",
                str(path.resolve()),
                "-map",
                "0:a:0",
                "-vn",
                "-sn",
                "-dn",
                "-ac",
                "1",
                "-ar",
                str(SR),
                "-f",
                "f32le",
                "pipe:1",
            ],
            capture_output=True,
            check=True,
        )
        return _mono(np.frombuffer(out.stdout, dtype="<f4").copy(), SR)
    return _mono(*sf.read(path, dtype="float32"))


def _spectrum(frames):
    a = fft.rfft(frames * WINDOW, n=NFFT, workers=1)
    return (a.real * a.real + a.imag * a.imag) * (2 / (NFFT * np.sum(WINDOW**2)))


def _nsdf(frames):
    """Lag-normalized correlation on the overlap, no circular padding."""
    n = frames.shape[1]
    length = fft.next_fast_len(n + HI + 3, real=True)
    a = fft.rfft(frames, n=length, workers=1)
    corr = fft.irfft(a.real * a.real + a.imag * a.imag, n=length, workers=1)[
        :, : HI + 3
    ]
    energy = np.cumsum(np.pad(frames**2, ((0, 0), (1, 0))), axis=1, dtype=np.float64)
    lag = np.arange(corr.shape[1])
    denom = energy[:, n - lag] + energy[:, n : n + 1] - energy[:, lag]
    return np.clip(2 * corr / np.maximum(denom, EPS), -1, 1)


def _peak(c, k):
    row = np.arange(len(k))
    a, b, d = (c[row, k + i] for i in (-1, 0, 1))
    frac = np.clip(0.5 * (a - d) / np.minimum(a - 2 * b + d, -1e-12), -0.5, 0.5)
    return k + frac, np.clip(b - 0.25 * (a - d) * frac, -1, 1)


def _pitch(low, wide):
    """Earliest near-optimal positive peak, then parabolic interpolation."""
    c = _nsdf(low)
    v = c[:, LO : HI + 1]
    peak = (v >= c[:, LO - 1 : HI]) & (v > c[:, LO + 1 : HI + 2])
    best = np.where(peak, v, 0).max(1)
    good = peak & (v >= np.maximum(0.35, 0.9 * best[:, None]))
    k = LO + good.argmax(1)
    period, rho = _peak(c, k)
    rho = np.where(good.any(1), rho, 0)
    # Broadband correlation is deliberately not used for pitch selection.
    # Otherwise a noisy vowel can disappear from the HNR measurement.
    raw = _nsdf(wide)
    i = np.arange(len(k))
    k2 = k + np.stack([raw[i, k + j] for j in (-1, 0, 1)], 1).argmax(1) - 1
    _, broad = _peak(raw, k2)
    f = SR / period
    return f, rho, np.where(rho >= 0.35, broad, 0)


def _band(lo, hi):
    return (FREQ >= lo) & (FREQ < hi)


def _sum(p, lo, hi):
    return p[:, _band(lo, hi)].sum(axis=1)


def _interharmonic(p, f0, lo, hi):
    """Energy in the spaces between harmonics divided by their local peaks."""
    bins = _band(lo, hi)
    r = FREQ[bins] / f0[:, None]
    d = np.abs(r - np.rint(r))
    band = p[:, bins]
    on = (band * (d < 0.20)).sum(1)
    off = (band * (d >= 0.30)).sum(1)
    return _db(np.maximum(off, EPS) / np.maximum(on, EPS))


def _cepstrum(p):
    """Smoothed power cepstrum above a fitted quefrency trend. Not clinical CPPS."""
    logp = np.log(np.maximum(p, p.max(1, keepdims=True) * 1e-9 + EPS))
    c = fft.irfft(logp, n=NFFT, workers=1)[:, LO : HI + 1]
    cep = _db(ndimage.gaussian_filter1d(c * c, 2.4, axis=1))
    lag = np.arange(c.shape[1]) - (c.shape[1] - 1) * 0.5
    line = (cep @ lag)[:, None] * lag[None] / (lag @ lag) + cep.mean(1, keepdims=True)
    return np.max(cep - line, axis=1)


def _spurs(p, ref, f, rho):
    # A narrow local maximum must stay near one frequency for at least
    # 80% of a 250 ms window. A single bright fricative is insufficient.
    center = ndimage.maximum_filter1d(p, 5, axis=1, mode="nearest")
    shoulder = (
        ndimage.uniform_filter1d(p, 35, axis=1) * 35
        - ndimage.uniform_filter1d(p, 9, axis=1) * 9
    ) / 26
    peak = (
        (p == center) & (p > np.maximum(shoulder, EPS) * 25) & (p > ref * 10 ** (-5.3))
    )
    peak &= _band(700, 11200)[None]
    # A long steady vowel also has persistent spectral lines. Do not call
    # its harmonics independent whistles. A coincident true tone can hide.
    i, j = np.nonzero(peak)
    relative = FREQ[j] / f[i]
    harmonic = (rho[i] >= 0.65) & (np.abs(relative - np.rint(relative)) < 0.09)
    peak[i[harmonic], j[harmonic]] = False
    return ndimage.maximum_filter1d(peak.astype(np.uint8), 3, axis=1).astype(bool)


def _stationary(mask):
    if len(mask) < 25:
        return {"stationary_hz": None, "stationary_ms": 0}
    sums = np.cumsum(np.pad(mask, ((1, 0), (0, 0))), axis=0, dtype=np.int32)
    held = sums[25:] - sums[:-25]
    # Report the longest support at one frequency, not a path hopping bins.
    strongest, where = 0, None
    for j in np.flatnonzero(held.max(0) >= 20):
        for start, end in _runs(held[:, j] >= 20):
            hits = int(mask[start : end + 24, j].sum())
            if hits > strongest:
                strongest = hits
                where = round(float(FREQ[j]), 1)
    return {"stationary_hz": where, "stationary_ms": strongest * STEP}


def _hum(x, ref):
    """Persistent narrow LF peaks. A stable musical note can also trigger this."""
    n = SR // 2
    best = 0
    hz = None
    if len(x) >= SR:
        frames = np.lib.stride_tricks.sliding_window_view(x, n)[:: SR // 10]
        window = signal.windows.hann(n, sym=False).astype("f4")
        spectra = []
        for i in range(0, len(frames), 64):
            amp = fft.rfft(frames[i : i + 64] * window, workers=1)[:, 1:361]
            spectra.append(np.square(abs(amp)) * (2 / (n * np.sum(window**2))))
        p = np.vstack(spectra)
        bg = (
            ndimage.uniform_filter1d(p, 21, axis=1) * 21
            - ndimage.uniform_filter1d(p, 5, axis=1) * 5
        ) / 16
        tone = (
            (p > np.maximum(EPS, bg) * 63)
            & (p > ref * 1e-5)
            & (p == ndimage.maximum_filter1d(p, 5, axis=1))
        )
        tone[:, :16] = False
        for j in np.flatnonzero(tone.sum(0) >= 6):
            for a, b in _runs(tone[:, j]):
                if b - a >= 6 and b - a > best:
                    best = int(b - a)
                    hz = int((j + 1) * 2)
    return {"steady_low_hz": hz, "steady_low_ms": 400 + 100 * best if best else 0}


def _level(x, hop=HOP):
    return np.mean(np.square(x[: len(x) // hop * hop].reshape(-1, hop)), axis=1)


def _pauses(x, ref):
    p = _level(x)
    floor = min(float(np.percentile(p, 10)) * 5, ref * 0.01)
    active = p > max(1e-8, ref * 10 ** (-3.2), floor)
    # Ignore a lone short transient at the beginning/end. Keep isolated
    # sounds inside the speech interval for pause and hard-cut accounting.
    sustained = (np.convolve(active.astype(int), np.ones(5), "same") >= 3) & active
    pos = np.flatnonzero(sustained if sustained.any() else active)
    start, end = (int(pos[0]), int(pos[-1] + 1)) if len(pos) else (len(p), len(p))
    gaps = []
    sudden = []
    for a, b in _runs(~active):
        if a <= start or b >= end:
            continue
        if b - a >= 8:
            gaps.append([int(a) * STEP, int(b) * STEP])
        if 1 <= b - a <= 7 and min(p[a - 1], p[b]) > ref * 0.03:
            sudden.append(int(a) * STEP)
    lengths = [b - a for a, b in gaps]
    return {
        "active_s": round(float(active.sum()) * 0.01, 2),
        "leading_ms": start * STEP,
        "trailing_ms": (len(p) - end) * STEP,
        "internal_pauses_ms": gaps,
        "longest_pause_ms": max(lengths, default=0),
        "pause_pct": _pct(sum(lengths), (end - start) * STEP),
        "short_dips_ms": sudden,
        "short_dip_count": len(sudden),
        "low_level_p10_db": _q(_db(p[start:end] / ref), 10) if ref > EPS else None,
    }


def _clicks(x, ref):
    """Transient peaks in the second difference above local shoulders."""
    a = np.diff(x.astype("f8"), n=2) ** 2
    local = (
        ndimage.uniform_filter1d(a, 241) * 241 - ndimage.uniform_filter1d(a, 15) * 15
    )
    hit = (a > np.maximum(local / 226, EPS) * 400) & (a > max(ref * 0.8, 1e-10))
    peaks = np.flatnonzero(hit)
    if not len(peaks):
        return []
    first = peaks[np.r_[True, np.diff(peaks) > HOP]]
    return [round(float(j + 1) / 24, 1) for j in first]


def _frames(x):
    return np.lib.stride_tricks.sliding_window_view(x, WIN)[::HOP]


def _tracks(x, ref):
    central = signal.sosfiltfilt(
        signal.butter(3, [65, 1850], fs=SR, btype="bandpass", output="sos"), x
    ).astype("f4")
    raw = signal.sosfiltfilt(
        signal.butter(2, 60, fs=SR, btype="highpass", output="sos"), x
    ).astype("f4")
    low, wide = _frames(central), _frames(raw)
    pieces = []
    spurs = []
    for start in range(0, len(low), 256):
        sl = slice(start, start + 256)
        p = _spectrum(wide[sl])
        f, rho, broad = _pitch(low[sl], wide[sl])
        total = _sum(p, 70, 11600) + EPS
        body = _sum(p, 90, 1800)
        high = _sum(p, 4000, 10000) + EPS
        hf_bins = p[:, _band(4000, 10000)]
        flat = _db(hf_bins + 1e-24).mean(1) - _db(hf_bins.mean(1) + EPS)
        speech_band = p[:, _band(120, 9000)]
        whiteness = _db(speech_band).mean(1) - _db(speech_band.mean(1) + EPS)
        spurs.append(_spurs(p, ref, f, rho))
        pieces.append(
            np.stack(
                [
                    f,
                    rho,
                    broad,
                    total,
                    body,
                    _interharmonic(p, f, 400, 3600),
                    _interharmonic(p, f, 3600, 7800),
                    _db(high / total),
                    flat,
                    _db(_sum(p, 8000, 11600) / total),
                    _db(_sum(p, 2000, 4000) / total),
                    _cepstrum(p),
                    whiteness,
                ],
                axis=1,
            )
        )
    return np.vstack(pieces).T, _stationary(np.vstack(spurs))


def _pitch_stats(f, rho, broad, core, loud):
    stable = core & (rho >= 0.65)
    hnr = _db(np.clip(broad, 1e-5, 0.999999) / np.maximum(1 - broad, 1e-6))
    triplets = np.flatnonzero(stable[:-2] & stable[1:-1] & stable[2:]) + 1
    semitones = 12 * np.log2(f)
    steps = np.abs(np.diff(semitones))[stable[:-1] & stable[1:]]
    wiggle = 100 * np.abs(
        semitones[triplets] - 0.5 * (semitones[triplets - 1] + semitones[triplets + 1])
    )
    # A gap in periodicity only counts when energy persists and comparable
    # voiced regions occur immediately on both sides.
    holes = []
    for a, b in _runs(~stable):
        if (
            a < 2
            or b + 2 > len(stable)
            or b - a > 8
            or not (core[a:b].all() or loud[a:b].all() and np.median(rho[a:b]) < 0.45)
            or not stable[a - 2 : a].all()
            or not stable[b : b + 2].all()
            or abs(semitones[b] - semitones[a - 1]) > 3
        ):
            continue
        holes.append([int(a) * STEP + 25, int(b) * STEP + 25])
    values = semitones[stable]
    weak = [
        [int(i) * STEP + 25, int(j) * STEP + 25]
        for i, j in _runs(core & ~stable)
        if j - i >= 4
    ]
    return {
        "core_s": round(0.01 * float(core.sum()), 3),
        "weak_core_pct": _pct((core & ~stable).sum(), core.sum()),
        "hnr_p10_db": _q(hnr[core], 10),
        "hnr_db": _q(hnr[core]),
        "f0_hz": _q(f[stable]),
        "span_st": round(float(np.diff(np.percentile(values, [10, 90]))[0]), 3)
        if len(values)
        else None,
        "step_p95_st": _q(steps, 95),
        "wobble_p90_cents": _q(wiggle, 90),
        "large_steps": int((steps > 3).sum()),
        "breaks_ms": holes,
        "break_count": len(holes),
        "weak_runs_ms": weak,
    }


def measure(samples, sr=SR):
    """Score one channel-mixed clip. Concentrate on loud sonorant regions."""
    x = _mono(samples, sr)
    if len(x) < WIN:
        raise ValueError("need at least 50 milliseconds")
    ref = max(float(np.percentile(_level(x), 90)), EPS)
    tracks, tones = _tracks(x, ref)
    f, rho, broad, total, body, comb, comb_hi, high, flat, air, upper, cep, white = (
        tracks
    )
    # The core mask is deliberately independent of periodicity. No ASR or
    # ground-truth phone labels are used. Sonorants include more than vowels.
    core = (body > max(ref * 0.05, 1e-8)) & (body > total * 0.5)
    stable = core & (rho >= 0.65)
    loud = total > max(ref * 0.05, 1e-8)
    clicks = _clicks(x, ref)
    bursts = [
        [int(a) * STEP + 25, int(b) * STEP + 25]
        for a, b in _runs(loud & (rho < 0.65) & (white > -5))
        if b - a >= 2
    ]
    return {
        "seconds": round(len(x) / SR, 4),
        "peak_dbfs": _q(_db(np.max(np.abs(x)) ** 2)),
        "p90_dbfs": _q(_db(ref)),
        "clipped_pct": _pct(np.count_nonzero(np.abs(x) >= 0.9999), len(x)),
        "clicks_ms": clicks[:20],
        "clicks": len(clicks),
        "broadband_bursts_ms": bursts,
        "broadband_burst_count": len(bursts),
        **_pauses(x, ref),
        **_pitch_stats(f, rho, broad, core, loud),
        "interharmonic_db": _q(comb[stable]),
        "interharmonic_hi_db": _q(comb_hi[stable]),
        "vowel_hf_db": _q(high[core]),
        "vowel_hf_floor_db": _q((flat + high)[core]),
        "vowel_2_4k_db": _q(upper[core]),
        "vowel_8_12k_db": _q(air[core]),
        "cepstral_peak_db": _q(cep[core]),
        "sibilant_hf_p90_db": _q(high[loud], 90),
        **_hum(x, ref),
        **tones,
    }


def vocos_copy(
    x, source=Path("data/raw/f5/vocos.pt"), graph=Path("runs/mel/vocos.onnx")
):
    """The student's original log mel analysis, followed by the shipped Vocos."""
    import torch

    from scripts.vocos_export import weights
    from shira.vocos import Vocoder

    torch.set_num_threads(1)
    data = weights(source)
    win = torch.from_numpy(data["feature_extractor.mel_spec.spectrogram.window"])
    fb = torch.from_numpy(data["feature_extractor.mel_spec.mel_scale.fb"])
    del data
    taps = torch.stft(
        torch.from_numpy(x), 1024, hop_length=256, window=win, return_complex=True
    )
    mel = (taps.abs().T @ fb).clamp(min=1e-5).log().numpy()
    voc = Vocoder(graph, threads=1)
    return np.concatenate(list(voc.stream(mel, first=512, batch=512)))


def controls(x, seed=73):
    """Synthetic tests applied only to an in-memory calibration excerpt."""
    rms = float(np.sqrt(np.mean(x**2)))
    t = np.arange(len(x)) / SR
    rng = np.random.default_rng(seed)
    yield "original", x
    yield "noise_20db", x + rng.standard_normal(len(x)) * rms * 0.1
    yield "whistle_3900", x + rms * 0.12 * np.sin(2 * np.pi * 3900 * t)
    yield "hum_100", x + rms * 0.15 * np.sin(2 * np.pi * 100 * t)
    yield "rough_am_71hz", x * (1 + 0.85 * np.sin(2 * np.pi * 71 * t))
    yield (
        "lowpass_2500",
        signal.sosfiltfilt(signal.butter(6, 2500, fs=SR, output="sos"), x),
    )
    limit = max(EPS, min(1.6 * rms, 0.8 * float(abs(x).max())))
    yield "clipped", np.clip(x / limit, -1, 1)
    ticks = x.copy()
    ticks[np.arange(SR // 4, len(x), SR)] = 0.8
    yield "impulses", ticks
    # Excise short holes in the loudest 90 ms of successive seconds.
    y = x.copy()
    z = x.copy()
    for start in range(0, len(x) - SR + 1, SR):
        p = _level(x[start : start + SR])
        middle = int(np.argmax(np.convolve(p, np.ones(9), "valid"))) + 4
        index = start + middle * HOP
        y[index - HOP : index + 2 * HOP] = 0
        piece = slice(index - 2 * HOP, index + 3 * HOP)
        z[piece] = rng.normal(size=5 * HOP) * np.sqrt(np.mean(z[piece] ** 2))
    yield "drop_30ms", y
    yield "replace_50ms", z


def _summary(rows):
    keys = (
        "hnr_db",
        "hnr_p10_db",
        "weak_core_pct",
        "cepstral_peak_db",
        "f0_hz",
        "span_st",
        "step_p95_st",
        "wobble_p90_cents",
        "interharmonic_db",
        "interharmonic_hi_db",
        "vowel_hf_db",
        "vowel_hf_floor_db",
        "vowel_2_4k_db",
        "vowel_8_12k_db",
        "sibilant_hf_p90_db",
        "pause_pct",
        "low_level_p10_db",
        "clipped_pct",
        "clicks",
        "broadband_burst_count",
        "stationary_ms",
        "steady_low_ms",
        "break_count",
        "short_dip_count",
    )
    return {k: _q([r[k] for r in rows if r[k] is not None]) for k in keys}


def calibration(x, y):
    """Paired disjoint six-second windows; controlled effects on four windows."""
    n = 6 * SR
    pairs = min(len(x), len(y)) // n
    original, copy = [], []
    pitch_original, pitch_copy = [], []
    tests = {}
    indices = set(np.linspace(0, pairs - 1, min(pairs, 4), dtype=int))
    for i in range(pairs):
        a = x[i * n : (i + 1) * n]
        b = y[i * n : (i + 1) * n]
        original.append(measure(a))
        copy.append(measure(b))
        pitch_original.append(_f0_bands(a))
        pitch_copy.append(_f0_bands(b))
        if i in indices:
            for kind, b in controls(a, seed=73 + i):
                tests.setdefault(kind, []).append(measure(b))

    def paired(values):
        data = np.asarray(values)
        return {
            "p10": _q(data, 10),
            "median": _q(data),
            "p90": _q(data, 90),
            "n": len(data),
            "higher": int(np.count_nonzero(data > 0)),
        }

    return {
        "windows": pairs,
        "length_s": 6,
        "sound": _summary(original),
        "vocos": _summary(copy),
        "high_pitch": {
            "sound": high_pitch(pitch_original),
            "vocos": high_pitch(pitch_copy),
        },
        "paired_vocos_minus_sound": {
            k: paired(
                [
                    b[k] - a[k]
                    for a, b in zip(original, copy, strict=True)
                    if b[k] is not None and a[k] is not None
                ]
            )
            for k in _summary(original)
        },
        "controls_windows": sorted(map(int, indices)),
        "controls": {k: _summary(v) for k, v in tests.items()},
    }


def _vowels(x, phrase, durations, quality):
    """Use central pitch frames of vowels from a local forced alignment."""
    score = round(float(quality), 4)
    if quality < 0.72:
        return {"fit": score, "accepted": False}
    ref = max(float(np.percentile(_level(x), 90)), EPS)
    f, rho, broad, total, body, comb, _, high, flat, air, upper, *_ = _tracks(x, ref)[0]
    center = np.arange(len(rho)) * HOP + WIN // 2
    edges = np.cumsum(np.r_[0, durations], dtype=np.int64) * 256
    vowels = []
    lost = []
    rejected = 0
    loud = (body > ref * 0.01) & (body > total * 0.35)
    for i, c in enumerate(phrase):
        if c not in "аеёиоуыэюя" or durations[i] < 6:
            continue
        left, right = edges[i], edges[i + 1]
        margin = min(SR // 50, (right - left) // 4)
        frames = np.flatnonzero((center >= left + margin) & (center < right - margin))
        # Blank symbols or nearby consonants sometimes occupy the nominal
        # vowel. Require independent low-band support, not a strong F0.
        supported = frames[loud[frames]]
        if len(supported) < 3 or len(supported) < 0.5 * len(frames):
            rejected += 1
            continue
        vowels.append(supported)
        ok = (rho[frames] >= 0.65) & (total[frames] > ref * 0.003)
        if any(b - a >= 2 and a and b < len(frames) for a, b in _runs(~ok)):
            lost.append(int((left + right) / (2 * 24)))
    if not vowels:
        return {"fit": score, "accepted": False}
    idx = np.concatenate(vowels)
    periodic = (rho[idx] >= 0.65) & (total[idx] > ref * 0.003)
    hnr = _db(np.clip(broad[idx], 1e-5, 0.999999) / np.maximum(1 - broad[idx], 1e-6))
    return {
        "fit": score,
        "accepted": True,
        "vowels": len(vowels),
        "omitted_low_energy": rejected,
        "frames": len(idx),
        "weak_pct": _pct(np.count_nonzero(~periodic), len(idx)),
        "hnr_db": _q(hnr),
        "hnr_p10_db": _q(hnr, 10),
        "f0_hz": _q(f[idx][periodic]),
        "interharmonic_db": _q(comb[idx][periodic]),
        "hf_floor_db": _q((high + flat)[idx]),
        "vowel_2_4k_db": _q(upper[idx]),
        "vowel_8_12k_db": _q(air[idx]),
        "internal_loss_ms": lost,
    }


def aligned(
    clips,
    model=Path("data/raw/tts"),
    accent=Path(".local/models/accent.bin"),
    *,
    engine=None,
    front=None,
):
    """Add label-guided diagnostics for authored prompts only."""
    import torch

    from shira.mel_align import Aligner
    from shira.pronounce import Pronouncer

    torch.set_num_threads(1)
    aligner = Aligner(path=model, device="cpu") if engine is None else engine
    front = Pronouncer(accent) if front is None else front
    items = sorted(clips, key=lambda k: len(clips[k][1]))
    results = {}
    for offset in range(0, len(items), 8):
        names = items[offset : offset + 8]
        prompts = [front.stress(clips[k][0]) for k in names]
        waves = [clips[k][1] for k in names]
        lengths = [round(len(x) / 256) for x in waves]
        timings = aligner.align_batch(prompts, waves, lengths)
        for k, text, x, d, s in zip(
            names, prompts, waves, timings, aligner.scores, strict=True
        ):
            results[k] = _vowels(x, text, d, s)
    return results


def _envelope(x):
    # Five-millisecond log levels, with a floor relative to the talker.
    v = _level(x, SR // 200)
    if not len(v):
        return v
    return _db(np.maximum(v, np.percentile(v, 90) * 1e-4))


def envelope_match(recording, reference):
    """Compare relative speech timing, never subtract unsynchronized waveforms."""
    x, y = _envelope(recording).astype("f8"), _envelope(reference).astype("f8")
    sums = np.cumsum(np.r_[0.0, x])
    squares = np.cumsum(np.r_[0.0, x * x])
    best = None
    if not len(x) or not len(y) or np.std(x) < 1e-6 or np.std(y) < 1e-6:
        return None
    for k in range(900, 1131):
        r = k / 1000
        z = np.interp(np.arange(0, len(y), 1 / r), np.arange(len(y)), y)
        n = len(z)
        if n > len(x):
            continue
        z -= z.mean()
        norm = np.maximum(
            squares[n:] - squares[:-n] - (sums[n:] - sums[:-n]) ** 2 / n, 0
        )
        numerator = signal.correlate(x, z, mode="valid", method="fft")
        corr = np.divide(
            numerator,
            np.sqrt(norm * (z @ z)),
            out=np.full_like(numerator, -np.inf),
            where=norm > n * 1e-8,
        )
        j = int(np.argmax(corr))
        if np.isfinite(corr[j]) and (best is None or best[0] < corr[j]):
            best = (float(np.clip(corr[j], -1, 1)), j, r)
    if best is None:
        return None
    peak, j, r = best
    return {
        "start_ms": j * 5,
        "duration_ratio": r,
        "envelope_correlation": round(peak, 4),
    }


def _capture(x, ref):
    raw = measure(x)
    pauses = raw["internal_pauses_ms"]
    if not pauses:
        raise ValueError("expected two utterances in the UI calibration recording")
    gap = max(pauses, key=lambda p: p[1] - p[0])
    split = (gap[0] + gap[1]) * 12
    result = {"full": raw, "split_ms": split // 24, "utterances": []}
    clips = []
    for a, b in [(0, split), (split, len(x))]:
        clip = x[a:b]
        fit = envelope_match(clip, ref)
        if fit:
            fit["start_ms"] += a // 24
        part = _pauses(clip, float(np.percentile(_level(clip), 90)))
        left = a + max(0, part["leading_ms"] - 90) * 24
        right = b - max(0, part["trailing_ms"] - 90) * 24
        y = x[left:right]
        clips.append(y)
        result["utterances"].append(
            {"bounds_ms": [left // 24, right // 24], "fit": fit, "metrics": measure(y)}
        )
    return result, clips


def _f0_bands(x):
    """Control for F0 by comparing only sonorant frames within fixed bins."""
    ref = max(float(np.percentile(_level(x), 90)), EPS)
    f, rho, broad, total, body, comb, _, high, flat, *_ = _tracks(x, ref)[0]
    core = (body > max(ref * 0.05, 1e-8)) & (body > total * 0.5) & (rho >= 0.65)
    hnr = _db(np.clip(broad, 1e-5, 0.999999) / np.maximum(1 - broad, 1e-6))
    # Compare only slowly moving notes as a sensitivity analysis. Adjacent
    # pitch estimates must be usable even if they fall outside a bin.
    step = np.abs(np.diff(12 * np.log2(f)))
    close = (rho[:-1] >= 0.65) & (rho[1:] >= 0.65) & (step < 0.4)
    slow = np.r_[False, close] & np.r_[close, False]

    def summary(mask):
        return {
            "frames": int(mask.sum()),
            "hnr_db": _q(hnr[mask]),
            "interharmonic_db": _q(comb[mask]),
            "floor_db": _q((high + flat)[mask]),
        }

    out = {}
    for lo, hi in [(180, 240), (240, 300), (300, 360)]:
        ok = core & (f >= lo) & (f < hi)
        if ok.sum() >= 10:
            band = out[f"{lo}-{hi}"] = summary(ok)
            if (ok & slow).sum() >= 10:
                band["slow"] = summary(ok & slow)
    return out


def high_pitch(profiles, *, include_slow=True):
    """Upper vs middle F0 from the same clip. Only paired observations count."""
    low, high = "240-300", "300-360"
    keep = [p for p in profiles if low in p and high in p]
    out = {"total": len(profiles), "paired": len(keep)}
    for key in ("hnr_db", "interharmonic_db", "floor_db"):
        left = np.asarray([p[low][key] for p in keep])
        right = np.asarray([p[high][key] for p in keep])
        out[key] = {
            low: _q(left),
            high: _q(right),
            "median_change": _q(right - left),
            "higher": int(np.count_nonzero(right > left)),
            "lower": int(np.count_nonzero(right < left)),
        }
    if include_slow:
        out["slow"] = high_pitch(
            [
                {k: band["slow"] for k, band in p.items() if "slow" in band}
                for p in profiles
            ],
            include_slow=False,
        )
    return out


REFERENCE = Path("/workspace/scratch/voice/pick04.wav")
UI = Path("/workspace/Shiro-live/72-voice-ui.mp4")
UI_PROMPT = (
    "Давай я сначала расскажу, как это работает, а потом мы вместе всё проверим."
)


def suite(reference=REFERENCE, video=UI, align=False):
    """Local project fixtures only. Duplicate teacher outputs are counted once."""
    sound = read(reference)
    copy = vocos_copy(sound)
    result = {
        "sample_rate": SR,
        "reference": {"sound": measure(sound), "vocos": measure(copy)},
        "calibration": calibration(sound, copy),
    }
    samples = {}
    groups = {}
    clips = {}
    bands = {}

    def add(group, p, name=None, text=None, comparison=False):
        name = name or p.stem
        x = read(p)
        samples[name] = measure(x)
        groups.setdefault(group, []).append(name)
        if text:
            clips[name] = (text, x)
        if comparison or group in {
            "adv46",
            "f5",
            "oldplayful",
            "h5playful",
            "hmplayful",
            "r15playful",
            "r46playful",
        }:
            bands[name] = _f0_bands(x)
        return x

    root = Path("runs/adv46")
    rows = json.loads((root / "summary.json").read_text(encoding="utf8"))["rows"]
    for entry in rows:
        i = int(entry["i"])
        add("adv46", root / f"sample{i}.wav", f"adv46/{i}", entry["text"])
    same = next(row["text"] for row in rows if row["i"] == 12)
    for folder in ("f5", "f5-b", "f5-c"):
        for p in sorted(Path("runs", folder).glob("n[0-9]*.wav")):
            add("f5", p, f"{folder}/{p.stem}", same if folder == "f5-c" else None)
    # control.wav is one repeated reference, not a new generated sample.
    add("control", Path("runs/f5/control.wav"), "f5/control")
    for p in sorted(Path("runs/teacher72").glob("n[0-9]*.wav")):
        add("teacher72", p, "teacher72/" + p.stem, UI_PROMPT, True)
    old = None
    for group in (
        "oldplayful",
        "a2playful",
        "actplayful",
        "axplayful",
        "a2curious",
        "axcurious",
        "axjoy",
        "perfplayful",
        "h5playful",
        "hmplayful",
        "rrplayful",
        "r15playful",
        "r46playful",
    ):
        for p in sorted(Path("runs/audio").glob(group + "[0-9]*.wav")):
            same_phrase = p.stem in {
                "oldplayful0",
                "a2playful0",
                "actplayful0",
                "axplayful0",
                "h5playful0",
                "rrplayful0",
                "hmplayful0",
                "r15playful0",
                "r46playful0",
            }
            x = add(
                group,
                p,
                text=UI_PROMPT if same_phrase else None,
                comparison=same_phrase,
            )
            if p.stem == "oldplayful0":
                old = x
    if old is None:
        raise FileNotFoundError("need the paired oldplayful0 recording")
    capture, parts = _capture(read(video), old)
    for i, x in enumerate(parts, 1):
        clips[f"ui{i}"] = (UI_PROMPT, x)
        bands[f"ui{i}"] = _f0_bands(x)
    result.update(
        groups={
            k: {"count": len(v), "medians": _summary([samples[name] for name in v])}
            for k, v in groups.items()
        },
        samples=samples,
        video=capture,
        matched_pitch=bands,
        high_pitch={
            group: high_pitch([bands[name] for name in names])
            for group, names in groups.items()
            if len(names) > 1 and all(name in bands for name in names)
        },
    )
    if align:
        result["aligned_vowels"] = aligned(clips)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", nargs="*", type=Path, help="local speech recordings")
    parser.add_argument(
        "--report", type=Path, help="write numeric summaries to a new JSON file"
    )
    parser.add_argument(
        "--suite", action="store_true", help="run paired project controls"
    )
    parser.add_argument(
        "--align", action="store_true", help="add VITS-aligned vowels to --suite"
    )
    parser.add_argument(
        "--prompt-stdin",
        action="store_true",
        help="read one shared Russian prompt from stdin to align positional files",
    )
    parser.add_argument("--reference", type=Path, default=REFERENCE)
    parser.add_argument("--video", type=Path, default=UI)
    args = parser.parse_args()
    if args.align and not args.suite:
        parser.error("--align requires the authored prompts in --suite")
    if not args.suite and not args.files:
        parser.error("provide local speech files or --suite")
    if args.prompt_stdin and not args.files:
        parser.error("--prompt-stdin requires local audio files")
    if args.report and (args.report.exists() or args.report.is_symlink()):
        raise FileExistsError("choose a new report file")
    report = (
        suite(args.reference, args.video, args.align)
        if args.suite
        else {"sample_rate": SR}
    )
    if args.files:
        if args.prompt_stdin:
            text = sys.stdin.read().strip()
            if not text:
                parser.error("expected a shared Russian prompt on stdin")
            clips = {str(i): (text, read(path)) for i, path in enumerate(args.files)}
            report["recordings"] = [measure(x) for _, x in clips.values()]
            report["prompt_vowels"] = aligned(clips)
        else:
            report["recordings"] = [measure(read(path)) for path in args.files]
        report["medians"] = _summary(report["recordings"])
    payload = json.dumps(report, indent=2, allow_nan=False)
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        with args.report.open("x", encoding="utf-8") as dst:
            dst.write(payload + "\n")
    else:
        print(payload)


if __name__ == "__main__":
    main()
