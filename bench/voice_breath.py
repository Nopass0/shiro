"""Compare mel spectra and speech timing on new Russian punctuation pairs.

The optional scratch cache contains generated teacher mel arrays only.
The project report contains no waveforms, transcripts or speaker vectors.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy import ndimage, signal

from bench.voice_harmonics import (
    Harmonics,
    MelBank,
    air_regions,
    preserve_air,
    quiet_gaps,
)
from bench.voice_quality import _db, _level, _q, _tracks

REFERENCE = Path("/workspace/scratch/voice")
WEIGHTS = Path("data/raw/f5")
MODEL = Path("runs/pod/harm4/step4600.safetensors")
ACCENT = Path(".local/models/accent.bin")
# Each adjacent pair has the same words and an identical random seed.
PROMPTS = (
    "За окном шуршит листва.",
    "За окном шуршит листва?",
    "Подожди, я накину шарф.",
    "Подожди! Я накину шарф.",
    "А я думала, здесь уже утро.",
    "А я думала. Здесь уже утро?",
    "Мила увидела радугу.",
    "Мила увидела радугу!",
)
STEPS = 12
GUIDE = 1.8
RATE = 1.04


def seed(index):
    return 9173 + index // 2


def teacher_input():
    from scripts.acoustic_extend import clip
    from shira.pronounce import Pronouncer

    pcm, text = clip(REFERENCE, "pick04", 3)
    front = Pronouncer(ACCENT)
    x = signal.resample_poly(pcm.mean(axis=1), 1, 2)
    return x, front.stress(text), [front.stress(t) for t in PROMPTS]


def mel_path(root, index, text):
    settings = (text, seed(index), STEPS, GUIDE, RATE)
    tag = hashlib.sha256(repr(settings).encode()).hexdigest()[:12]
    return root / f"teacher-{index:02d}-{tag}.npy"


def generate(cache, limit=None, *, match=False):
    import torch

    from shira.russian_flow import Russian, verify

    torch.set_num_threads(1)
    verify(WEIGHTS)
    if match:
        length = {
            c.index: len(c.mel)
            for c in examples(
                cache, Project(), limit=limit, sound=False, include_teacher=False
            )
            if c.group == "neutral"
        }
        cache = cache / "matched"
    cache.mkdir(parents=True, exist_ok=True)
    x, ref, texts = teacher_input()
    net = Russian(WEIGHTS, dtype=torch.bfloat16, device="cpu")
    cond = net.reference(x)
    print("Ready", len(cond), len(ref), flush=True)
    for i, text in enumerate(texts[:limit]):
        file = mel_path(cache, i, text)
        if file.is_file():
            continue
        start = time.perf_counter()
        frames = (
            length[i]
            if match
            else max(40, int((len(cond) - 1) * len(text) / len(ref) / RATE))
        )
        mel = net.batch(cond, ref, [text], frames, STEPS, GUIDE, [seed(i)])[0].numpy()
        if not np.isfinite(mel).all():
            raise ValueError("nonfinite teacher result")
        with file.open("xb") as f:
            np.save(f, mel, allow_pickle=False)
        print("Generated", i, frames, round(time.perf_counter() - start, 2), flush=True)


SR = 24000
HOP = 256
LOG = 20 / np.log(10.0)
EPS = 1e-12


@dataclass
class Clip:
    group: str
    index: int
    text: str
    mel: np.ndarray
    audio: np.ndarray
    timing: np.ndarray | None = None
    fit: float = 0.0


class Mel(MelBank):
    def spectral(self, x, f0):
        p = self.power(x)
        power = p.sum(1)
        db = _db(p)
        rough = np.abs(x[1:-1] - 0.5 * (x[2:] + x[:-2])) * LOG
        within = np.abs(x[:, 1:-1] - 0.5 * (x[:, :-2] + x[:, 2:])) * LOG
        # Match each resolvable filter to a predicted harmonic or valley.
        freq = self.center[None, :]
        cycles = freq / f0[:, None]
        d = np.abs(cycles - np.rint(cycles))
        valid = self.body[None] & (self.width * (SR / 1024) < f0[:, None] * 0.5)
        on, off = (d < 0.20) & valid, (d >= 0.30) & valid
        log_amp = x - np.log(self.width)
        fine = (log_amp - ndimage.gaussian_filter1d(log_amp, 2.1, axis=1)) * LOG
        contrast = (fine * on).sum(1) / np.maximum(on.sum(1), 1)
        contrast -= (fine * off).sum(1) / np.maximum(off.sum(1), 1)
        return {
            "presence": _db(p[:, self.presence].sum(1) / np.maximum(power, EPS)),
            "air": _db(p[:, self.air].sum(1) / np.maximum(power, EPS)),
            "hf": _db(p[:, self.hf].sum(1) / np.maximum(power, EPS)),
            "floor": db[:, self.hf].mean(1) + _db(self.hf.sum()) - _db(power),
            "contrast": contrast,
            "rough": np.pad(rough[:, self.body].mean(1), 1, mode="edge"),
            "texture": within[:, self.body[1:-1]].mean(1),
            "level": _db(power),
        }


class Project:
    def __init__(self):
        import torch

        from scripts.vocos_export import weights
        from shira.vocos import Vocoder

        torch.set_num_threads(1)
        data = weights(WEIGHTS / "vocos.pt")
        fb = data["feature_extractor.mel_spec.mel_scale.fb"]
        self.bank = Mel(fb)
        self.fb = torch.from_numpy(fb)
        self.window = torch.from_numpy(
            data["feature_extractor.mel_spec.spectrogram.window"]
        )
        self.voc = Vocoder(Path("runs/mel/vocos.onnx"), threads=1)

    def analyze(self, x):
        import torch

        taps = torch.stft(
            torch.from_numpy(x),
            1024,
            hop_length=256,
            window=self.window,
            return_complex=True,
        )
        return (taps.abs().T @ self.fb).clamp(min=1e-5).log().numpy()

    def render(self, mel):
        return self.voc.render(np.ascontiguousarray(mel, dtype=np.float32))


def examples(
    cache, project, limit=None, sound=True, include_teacher=True, matched=False
):
    from scripts.acoustic_extend import clip
    from shira.mel import Synth
    from shira.mel_sampler import interpretation
    from shira.pronounce import Pronouncer

    _, _, texts = teacher_input()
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
    clips = []
    if sound:
        front = Pronouncer(ACCENT)
        metadata = json.loads((REFERENCE / "pick04.json").read_text(encoding="utf8"))
        for index in range(len(metadata)):
            pcm, text = clip(REFERENCE, "pick04", index)
            wave = signal.resample_poly(pcm.mean(1), 1, 2)
            mel = project.analyze(wave)
            stressed = front.stress(text)
            clips.append(Clip("sound", index, stressed, mel, wave))
            clips.append(Clip("sound_copy", index, stressed, mel, project.render(mel)))
    for i, text in enumerate(texts[:limit]):
        sources = ["teacher"] if include_teacher else []
        if matched:
            sources.append("matched")
        matched_frames = None
        for group in sources:
            path = mel_path(cache if group == "teacher" else cache / "matched", i, text)
            mel = np.load(path, allow_pickle=False)
            if (
                mel.dtype != np.float32
                or mel.ndim != 2
                or mel.shape[1] != 100
                or not np.isfinite(mel).all()
            ):
                raise ValueError("expected a finite teacher mel")
            clips.append(Clip(group, i, text, mel, project.render(mel)))
            if group == "matched":
                matched_frames = len(mel)
        for style in ["neutral", "playful"]:
            ctrl = interpretation("neutral", 0, None, style)[1]
            net.settings.update(controls=ctrl, acting_gain=1.0)
            mel = net.sentence(
                text, style, np.random.default_rng(seed(i)), lambda: False
            )
            if (
                style == "neutral"
                and matched_frames is not None
                and len(mel) != matched_frames
            ):
                raise ValueError(
                    "teacher duration differs from the requested student duration"
                )
            clips.append(Clip(style, i, text, mel, project.render(mel)))
    return clips


def align(clips):
    from shira.mel_align import Aligner

    aligner = Aligner(path=Path("data/raw/tts"), device="cpu")
    ordered = sorted(clips, key=lambda c: len(c.audio))
    for i in range(0, len(ordered), 8):
        batch = ordered[i : i + 8]
        times = aligner.align_batch(
            [c.text for c in batch],
            [c.audio for c in batch],
            [round(len(c.audio) / HOP) for c in batch],
        )
        for c, d, fit in zip(batch, times, aligner.scores, strict=True):
            c.timing = d
            c.fit = float(fit)


def masks(text, durations, n):
    """Central vowel frames, unvoiced fricatives and internal phrase boundaries."""
    vowel, fricative, boundary = np.zeros((3, n), bool)
    splits = []
    start = 0
    for i, (char, count) in enumerate(zip(text, durations, strict=True)):
        stop = start + int(count)
        if char in "аеёиоуыэюя" and count >= 5:
            margin = min(2, int(count) // 4)
            vowel[start + margin : stop - margin] = True
        elif char in "сшщчхфц" and count:
            fricative[start:stop] = True
        elif char in ",.!?" and any(t.isalpha() for t in text[i + 1 :]):
            boundary[max(0, start - 6) : min(n, stop + 6)] = True
            splits.append((start + stop) // 2)
        start = stop
    return vowel, fricative, boundary, splits


def analyze(c, project, support=None):
    x, m = c.audio, c.mel
    ref = max(float(np.percentile(_level(x), 90)), EPS)
    tracks = _tracks(x, ref)[0]
    idx = np.clip(
        np.rint((np.arange(len(m)) * HOP - 600) / 240).astype(int),
        0,
        tracks.shape[1] - 1,
    )
    f, rho, r, total, body, comb, _, high, flat, air, presence, cep, white = tracks[
        :, idx
    ]
    hnr = _db(np.clip(r, 1e-5, 0.999999) / np.maximum(1 - r, 1e-6))
    stable = rho >= 0.65
    core = (body > ref * 0.05) & (body > total * 0.5)
    level = _db(total / ref)
    vowel, fricative, boundary, splits = masks(c.text, c.timing, len(m))
    mark = c.fit >= 0.72
    vowel &= (body > ref * 0.01) & (body > total * 0.35) & mark
    fricative &= (total > ref * 0.001) & ~stable & mark
    if support is not None:
        # Keep the same time locations on a controlled mel intervention.
        if support:
            core, vowel, fricative = support
        else:
            support.extend((core, vowel, fricative))
    # Candidate breath noise is a low-level nonperiodic region near an internal
    # punctuation mark. It is neither a breath label nor an instruction to add one.
    breath = (level < -13) & (level > -38) & ~stable & (high > -27) & (white > -16)
    breath &= boundary & ~fricative & mark
    gap = (level < -20) & boundary & mark
    voice = np.flatnonzero(core & stable)
    centers = np.flatnonzero(vowel & stable)
    raw = project.bank.spectral(m, f)
    reconstructed = project.analyze(x)
    n = min(len(m), len(reconstructed))
    delta = reconstructed[:n] - m[:n]
    delta -= np.median(delta, axis=1, keepdims=True)
    projection = np.mean(abs(delta[:, project.bank.body]), axis=1) * LOG
    dd = abs(np.diff(m[:, project.bank.body], axis=0)).mean(1) * LOG
    ok = core[:-1] & core[1:]
    pair = np.arange(len(dd)) % 2 == 0
    a, b = _q(dd[ok & pair]), _q(dd[ok & ~pair])
    contour = np.log2(f[voice]) * 12
    stats = {
        "index": c.index,
        "seconds": round(len(x) / SR, 3),
        "fit": round(c.fit, 4),
        "core_hnr": _q(hnr[core]),
        "core_off": _q(comb[core & stable]),
        "core_weak_pct": round(100 * float(np.mean(~stable[core])), 3)
        if core.any()
        else None,
        "core_f0": _q(f[core & stable]),
        "core_air": _q(air[core]),
        "core_2_4": _q(presence[core]),
        "core_floor": _q((high + flat)[core]),
        "core_cep": _q(cep[core]),
        "vowel_n": int(vowel.sum()),
        "fricative_n": int(fricative.sum()),
        "vowel_weak_pct": round(100 * float(np.mean(~stable[vowel])), 3)
        if vowel.any()
        else None,
        "vowel_hnr": _q(hnr[vowel]),
        "vowel_off": _q(comb[centers]),
        "vowel_f0": _q(f[centers]),
        "vowel_2_4": _q(presence[vowel]),
        "vowel_air": _q(air[vowel]),
        "vowel_floor": _q((high + flat)[vowel]),
        "vowel_cep": _q(cep[vowel]),
        "fricative_hf": _q(high[fricative]),
        "fricative_air": _q(air[fricative]),
        "core_projection": _q(projection[core[:n]]),
        "across_pair_db": round(b - a, 3) if a is not None and b is not None else None,
        "boundary_ms": round(float(boundary.sum()) * HOP / SR * 1000, 1)
        if mark and splits
        else None,
        "gap_ms": round(float(gap.sum()) * HOP / SR * 1000, 1)
        if mark and splits
        else None,
        "breath_like_ms": round(float(breath.sum()) * HOP / SR * 1000, 1)
        if mark and splits
        else None,
        "breath_level": _q(level[breath]),
        "end_st": _q(contour[-6:] - np.median(contour)) if len(voice) > 15 else None,
    }
    for key, y in raw.items():
        stats["raw_core_" + key] = _q(y[core & stable if key == "contrast" else core])
        stats["raw_vowel_" + key] = _q(y[centers if key == "contrast" else vowel])
        if key in {"hf", "air", "level"}:
            stats["raw_fricative_" + key] = _q(y[fricative])
    return stats


def medians(rows):
    if not rows:
        return {}
    return {
        k: _q([r[k] for r in rows if r[k] is not None]) for k in rows[0] if k != "index"
    }


def mask_audit(c, filt):
    _, _, _, _, g, f, confidence, _, _ = filt.prepare(c.mel)
    ref = max(float(np.percentile(_level(c.audio), 90)), EPS)
    tracks = _tracks(c.audio, ref)[0]
    pos = np.clip(
        np.rint((np.arange(len(g)) * HOP - 600) / 240).astype(int),
        0,
        tracks.shape[1] - 1,
    )
    f0, rho, _, total, body, _, _, high, *_ = tracks[:, pos]
    stable = rho >= 0.65
    core = (body > ref * 0.05) & (body > total * 0.5)
    vowel, sibilant, boundary, _ = masks(c.text, c.timing, len(g))
    level = _db(total / ref)
    vowel &= (body > ref * 0.01) & (body > total * 0.35)
    active = g > 0.25
    compare = core & stable & active
    error = abs(12 * np.log2(f / f0))
    return {
        "index": c.index,
        "active_pct": _q([100 * np.mean(active)]),
        "core_gain": _q(g[core]),
        "voiced_detection": _q([np.mean(active[stable & core]) * 100])
        if (stable & core).any()
        else None,
        "f0_within_one_st": _q([np.mean(error[compare] < 1) * 100])
        if compare.any()
        else None,
        "strong_sibilant_max": _q(
            g[sibilant & ~stable & (total > ref * 0.001) & (high > -7)], 100
        )
        if c.fit >= 0.72
        else None,
        "quiet_max": _q(g[level < -20], 100),
        "boundary_max": _q(g[boundary & (level < -13) & ~stable], 100)
        if c.fit >= 0.72
        else None,
        "vowel_gain": _q(g[vowel]) if c.fit >= 0.72 else None,
        "confidence": _q(confidence[core]),
    }


def standard(output, variants=False, parity=False):
    """Repeat the known neutral and playful protocols with one mel intervention."""
    from bench.voice_noise import Judge, _both, _listen, aggregate, compare_trials
    from shira.mel import Synth, segment
    from shira.mel_sampler import interpretation
    from shira.pronounce import Pronouncer
    from shira.ru_front import RussianFront

    if output.exists():
        raise FileExistsError(output)
    voice = Synth(
        "runs/mel",
        model=MODEL,
        threads=1,
        accent=ACCENT,
        steps=4,
        temperature=0.72,
        rate=1.09,
        schedule=1,
    )
    judge = Judge()
    filt = Harmonics()
    if parity:
        from bench.voice_parity import calibration, remove

        bias = calibration().mean(0)
    result = {}
    digest = hashlib.sha256(MODEL.read_bytes()).hexdigest()
    for dataset, texts in (("both", _both()), ("playful", _listen())):
        play = dataset == "playful"
        style = "playful" if play else "neutral"
        voice.front = RussianFront(ACCENT) if play else Pronouncer(ACCENT)
        ctrl = interpretation("neutral", 0, None, style)[1] if play else None
        voice.settings.update(controls=ctrl, acting_gain=1.0)
        runs = {"base": [], "corrected": []}
        if variants:
            runs.update(air=[], selective=[])
        if parity:
            runs = {"base": [], "parity": []}
        for i, text in enumerate(texts):
            value = voice.front.stress(text)
            start = (
                int.from_bytes(
                    hashlib.blake2b(
                        (style + "/" + value).encode(), digest_size=8
                    ).digest(),
                    "big",
                )
                if play
                else 920 + i
            )
            rng = np.random.default_rng(start)
            chunks = [
                voice.sentence(s, style, rng, lambda: False)
                for s in ([value] if play else segment(value))
            ]
            for name, rows in runs.items():
                parts = []
                for raw in chunks:
                    if name == "base":
                        mel = raw
                    elif name == "parity":
                        mel = remove(raw, bias)
                    elif name == "air":
                        mel = filt.apply(raw, amount=0)
                    else:
                        mel = filt.apply(raw, selective=name == "selective")
                    if play:
                        pcm = np.clip(voice.voc.render(mel) * 1.58, -1, 32767 / 32768)
                        parts.append(np.floor(pcm * 32768).astype("f4") / 32768)
                    else:
                        parts.extend(voice.voc.stream(mel))
                rows.append(judge.score(i, text, np.concatenate(parts)))
        experiments = [
            {"dataset": dataset, "sha256": digest, "rows": rows, "variant": name}
            for name, rows in runs.items()
        ]
        result[dataset] = {n: aggregate(a) for n, a in runs.items()}
        result[dataset]["paired_delta"] = compare_trials(*experiments[:2])
        for trial in experiments[2:]:
            result[dataset][trial["variant"] + "_paired_delta"] = compare_trials(
                experiments[0], trial
            )
        print(dataset, *(result[dataset][n]["errors"] for n in runs), flush=True)
    with output.open("x", encoding="utf-8") as f:
        json.dump({"sha256": digest, "results": result}, f, indent=2, allow_nan=False)
        f.write("\n")


def differences(left, right, fields):
    out = {}
    for key in fields:
        change = []
        for a, b in zip(left, right, strict=True):
            if a["index"] != b["index"]:
                raise ValueError("mismatched probes")
            if a[key] is not None and b[key] is not None:
                change.append(b[key] - a[key])
        out[key] = [
            _q(change),
            sum(x > 0 for x in change),
            sum(x < 0 for x in change),
            len(change),
        ]
    return out


FIELDS = (
    "core_hnr",
    "core_off",
    "core_f0",
    "core_air",
    "core_floor",
    "core_2_4",
    "core_projection",
    "core_weak_pct",
    "vowel_hnr",
    "vowel_off",
    "vowel_weak_pct",
    "fricative_hf",
    "fricative_air",
    "raw_core_contrast",
    "raw_core_rough",
    "raw_core_texture",
    "raw_core_floor",
    "breath_like_ms",
    "gap_ms",
)


def recognition(rows):
    return {
        "errors": sum(r["errors"] for r in rows),
        "words": sum(r["words"] for r in rows),
        "timbre": _q([r["timbre"] for r in rows if r["timbre"] is not None]),
        "timbre_count": sum(r["timbre"] is not None for r in rows),
    }


def profile(filt, m):
    result = {}
    for n in (32, 192, 600):
        x = np.resize(m, (n, 100)).copy()
        y = filt.apply(x)
        chunks = []
        for i in range(0, n, 32):
            base = max(i - 1, 0)
            part = filt.apply(x[base : i + 33])
            chunks.append(part[i - base : i - base + 32])
        err = float(np.max(abs(y - np.vstack(chunks))))
        times = []
        for _ in range(40):
            start = time.process_time_ns()
            filt.apply(x)
            times.append((time.process_time_ns() - start) / 1e6)
        result[str(n)] = {
            "cpu_ms": _q(times),
            "cpu_p95_ms": _q(times, 95),
            "chunk_max_abs": err,
        }
    return result


def pause_levels(c, project, filt):
    _, db, support = air_regions(c.mel, filt)
    spans = list(quiet_gaps(db))
    if not spans:
        return []
    if c.group in {"neutral", "playful"}:
        changed, gain = preserve_air(c.mel, filt)
        post = project.render(changed) if gain.any() else c.audio
    else:
        post, gain = c.audio, np.zeros(len(db))

    def levels(x):
        pad = np.pad(x, (128, 128))
        # Ten-millisecond neighborhoods centered on the mel analysis positions.
        power = (pad[: len(db) * 256].reshape(-1, 256) ** 2).mean(1)
        return _db(power / np.maximum(np.percentile(power, 90), EPS))

    before = levels(c.audio)
    after = levels(post)
    rows = []
    for i, j in spans:
        frames = np.arange(i + 2, j - 2)
        existing = frames[support[frames]]
        affected = frames[gain[frames] > 0]
        rows.append(
            {
                "index": c.index,
                "duration_ms": round((j - i) * HOP / SR * 1000, 1),
                "mel_level_db": _q(db[frames]),
                "mel_p90_db": _q(db[frames], 90),
                "pcm_level_db": _q(before[frames]),
                "pcm_p90_db": _q(before[frames], 90),
                "existing_frames": len(existing),
                "raised_frames": len(affected),
                "gain_db": _q(gain[affected], 100),
                "existing_over_minus38": int(np.count_nonzero(before[existing] > -38)),
                "after_over_minus38": int(np.count_nonzero(after[existing] > -38)),
                "affected_pcm_change_db": _q(after[affected] - before[affected]),
                "affected_pcm_before_db": _q(before[affected]),
                "affected_pcm_after_db": _q(after[affected]),
            }
        )
    return rows


def study(cache, score=True, matched=False, variants=False):
    proj = Project()
    filt = Harmonics()
    records = examples(cache, proj, matched=matched)
    compare_selective = variants
    align([c for c in records if c.group != "sound_copy"])
    print("Aligned", len(records), flush=True)
    samples = {}
    audit = {}
    pauses = {}
    check = {}
    orig = {}
    if score:
        from bench.voice_noise import Judge

        judge = Judge()
    for c in records:
        support = []
        if c.group == "sound":
            orig[c.index] = c, support
        if c.group == "sound_copy":
            source, support = orig[c.index]
            c.fit, c.timing = source.fit, source.timing
        row = analyze(c, proj, support)
        pauses.setdefault(c.group, []).extend(pause_levels(c, proj, filt))
        samples.setdefault(c.group, []).append(row)
        if c.group in {"neutral", "playful", "teacher", "matched"}:
            audit.setdefault(c.group, []).append(mask_audit(c, filt))
            if score:
                check.setdefault(c.group, []).append(
                    judge.score(c.index, PROMPTS[c.index], c.audio)
                )
        if c.group in {"neutral", "playful"}:
            variants = [("focus", 0.18, 0), ("air", 0, 2.5), ("corrected", 0.18, 2.5)]
            if compare_selective:
                variants.append(("selective", 0.18, 2.5))
        elif c.group in {"teacher", "matched"}:
            variants = [("blur", -0.22, 0)]
        else:
            variants = []
        for suffix, amount, treble in variants:
            m = filt.apply(c.mel, amount, treble, selective=suffix == "selective")
            name = c.group + "_" + suffix
            z = Clip(name, c.index, c.text, m, proj.render(m), c.timing, c.fit)
            samples.setdefault(name, []).append(analyze(z, proj, support))
            if (
                suffix == "corrected"
                or compare_selective
                and suffix in {"selective", "air"}
            ) and score:
                check.setdefault(name, []).append(
                    judge.score(c.index, PROMPTS[c.index], z.audio)
                )
        if c.group == "playful":
            print("Compared punctuation probe", c.index, flush=True)
    results = {}
    for name, rows in samples.items():
        result = {
            "count": len(rows),
            "aligned": sum(r["fit"] >= 0.72 for r in rows),
            "medians": medians(rows),
        }
        if name in check:
            result["recognition"] = recognition(check[name])
            result["recognition_after_pilot"] = recognition(check[name][2:])
        if name in pauses:
            gaps = pauses[name]
            result["pauses"] = {
                "gaps": len(gaps),
                "medians": medians(gaps),
                "changed": sum(row["raised_frames"] > 0 for row in gaps),
                "existing": sum(row["existing_frames"] for row in gaps),
                "raised": sum(row["raised_frames"] for row in gaps),
                "above_minus38_before": sum(
                    row["existing_over_minus38"] for row in gaps
                ),
                "above_minus38_after": sum(row["after_over_minus38"] for row in gaps),
            }
        if name in audit:
            result["mask"] = medians(audit[name])
            result["mask_worst"] = {
                k: _q([r[k] for r in audit[name] if r[k] is not None], 100)
                for k in ("strong_sibilant_max", "quiet_max", "boundary_max")
            }
        if name.startswith("sound"):
            result["anchor"] = rows[3]
            result["p10_p90"] = {
                k: [_q([r[k] for r in rows if r[k] is not None], p) for p in [10, 90]]
                for k in rows[0]
                if k != "index"
            }
        else:
            result["after_pilot"] = medians(rows[2:])
            result["per_pair"] = [
                {
                    "seconds": [a["seconds"], b["seconds"]],
                    "end_st": [a["end_st"], b["end_st"]],
                    "gap_ms": [a["gap_ms"], b["gap_ms"]],
                    "breath_like_ms": [a["breath_like_ms"], b["breath_like_ms"]],
                }
                for a, b in zip(rows[::2], rows[1::2], strict=True)
            ]
        if "_" in name:
            baseline = samples[name.split("_")[0]]
            result["paired"] = differences(baseline, rows, FIELDS)
            if not name.startswith("sound"):
                result["paired_after_pilot"] = differences(
                    baseline[2:], rows[2:], FIELDS
                )
        if name in ("neutral", "playful"):
            result["minus_teacher"] = differences(samples["teacher"], rows, FIELDS)
            if matched:
                result["minus_matched"] = differences(samples["matched"], rows, FIELDS)
            if name == "playful":
                result["minus_neutral"] = differences(samples["neutral"], rows, FIELDS)
        results[name] = result
    return {
        "meta": {
            "new_probes": len(PROMPTS),
            "pilot": [0, 1],
            "paired_order": ["median_change", "higher", "lower", "valid_pairs"],
            "teacher_steps": STEPS,
            "teacher_guide": GUIDE,
            "teacher_speed": RATE,
            "teacher_precision": "CPU BF16",
            "student": "harm4 step4600",
            "student_steps": 4,
            "temperature": 0.72,
            "student_rate": 1.09,
            "model_sha256": hashlib.sha256(MODEL.read_bytes()).hexdigest(),
            "vocos_sha256": hashlib.sha256(
                Path("runs/mel/vocos.onnx").read_bytes()
            ).hexdigest(),
            "mel_center_max_err_hz": float(
                np.max(abs(filt.bank.center - proj.bank.center))
            ),
            "mel_width_max_err": float(np.max(abs(filt.bank.width - proj.bank.width))),
        },
        "profiles": profile(filt, records[-1].mel),
        "results": results,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--cache", type=Path, help="temporary folder for generated teacher mel arrays"
    )
    p.add_argument(
        "--generate",
        action="store_true",
        help="generate missing teacher mel arrays locally",
    )
    p.add_argument(
        "--standard",
        action="store_true",
        help="run the earlier EVAL+PROBE and playful comparison",
    )
    p.add_argument("--skip-asr", action="store_true")
    p.add_argument(
        "--parity",
        action="store_true",
        help="evaluate the alternating bias correction with --standard",
    )
    p.add_argument(
        "--matched",
        action="store_true",
        help="also use F5 at the neutral student's exact frame counts",
    )
    p.add_argument(
        "--variants",
        action="store_true",
        help="include selective and air-only variants",
    )
    p.add_argument("--report", type=Path)
    a = p.parse_args()
    if a.parity and (not a.standard or a.variants):
        p.error("--parity needs --standard without --variants")
    if a.report and (a.report.exists() or a.report.is_symlink()):
        raise FileExistsError("choose a new report path")
    if a.standard:
        if not a.report or a.generate or a.skip_asr or a.matched:
            p.error("--standard needs --report and runs independently")
        standard(a.report, variants=a.variants, parity=a.parity)
        return
    if a.cache is None or not (a.generate or a.report):
        p.error("provide --cache and at least one of --generate or --report")
    if a.generate:
        generate(a.cache)
        if a.matched:
            generate(a.cache, match=True)
    if a.report:
        data = study(
            a.cache, score=not a.skip_asr, matched=a.matched, variants=a.variants
        )
        with a.report.open("x", encoding="utf-8") as f:
            json.dump(data, f, indent=2, allow_nan=False)
            f.write("\n")


if __name__ == "__main__":
    main()
