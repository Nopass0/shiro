"""Paired student ablations on EVAL + PROBE and the six local listening probes.

All audio and CAM++ representations stay in RAM. Reports have numeric metrics
only. This script does not change training, runtime files or checkpoints.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly

from bench.voice_quality import measure
from shira.mel import Synth, segment

MODELS = {
    "h5": Path("runs/pod/harm1/step500.safetensors"),
    "hm": Path("runs/pod/harm1/step2600.safetensors"),
    "r15": Path("runs/pod/harm3/step1500.safetensors"),
    "r46": Path("runs/pod/harm3/step4600.safetensors"),
    "adv1": Path("runs/pod/adv1/step4600.safetensors"),
    "h4": Path("runs/pod/harm4/step4600.safetensors"),
    "s34": Path("runs/pod/single/step3400.safetensors"),
}
# Time correlation, neighbouring-band correlation, temperature, Euler steps.
VARIANTS = {
    "base": (0, 0, 0.72, 3),
    "temp46": (0, 0, 0.46, 3),
    "temp90": (0, 0, 0.90, 3),
    "steps4": (0, 0, 0.72, 4),
    "steps6": (0, 0, 0.72, 6),
    "time60": (0.60, 0, 0.72, 3),
    "time_neg40": (-0.40, 0, 0.72, 3),
    "freq45": (0, 0.45, 0.72, 3),
    "freq_neg35": (0, -0.35, 0.72, 3),
    "joint": (0.45, 0.30, 0.72, 3),
}
FIELDS = (
    "hnr_db",
    "hnr_p10_db",
    "weak_core_pct",
    "interharmonic_db",
    "cepstral_peak_db",
    "vowel_hf_floor_db",
    "vowel_2_4k_db",
    "vowel_8_12k_db",
    "sibilant_hf_p90_db",
    "f0_hz",
    "span_st",
    "wobble_p90_cents",
    "pause_pct",
    "short_dip_count",
    "clipped_pct",
)


def correlated(x, time_rho=0.0, freq_rho=0.0):
    """Unit-variance stationary AR(1) on *frames*, then on the mel axis."""
    x = np.asarray(x)
    if x.dtype != np.float32 or x.ndim != 3 or x.shape[2] != 200 or not x.size:
        raise ValueError("expected float32 paired mel frames")
    if not (-1 < time_rho < 1 and -1 < freq_rho < 1):
        raise ValueError("correlations must lie strictly inside (-1, 1)")
    if time_rho == freq_rho == 0:
        return x
    y = np.ascontiguousarray(x).copy().reshape(len(x), -1, 100)
    for axis, rho in ((1, time_rho), (2, freq_rho)):
        if rho:
            a = np.moveaxis(y, axis, 0)
            # The first row is already a draw from the stationary marginal.
            a[1:] *= np.float32((1 - rho**2) ** 0.5)
            scale = np.float32(rho)
            for i in range(1, len(a)):
                a[i] += scale * a[i - 1]
    return y.reshape(x.shape)


class Noise:
    def __init__(self, seed, rt, rf):
        self.rng = np.random.default_rng(seed)
        self.rt = rt
        self.rf = rf

    def standard_normal(self, size, dtype):
        return correlated(self.rng.standard_normal(size, dtype=dtype), self.rt, self.rf)


class Judge:
    """Same local T-One and CAM++ references and metrics as bench.nano."""

    def __init__(self, asr=Path(".local/models")):
        from bench.voice_continuity import Timbre, reference_data, unit
        from shira.hearing import Listener

        self.listener = Listener(asr, 1, with_events=False)
        self.camp = Timbre(Path("data/raw/camp.onnx"))
        ref, _ = reference_data(Path("data/raw/voice2/voice.zip"), ())
        vecs = np.stack([self.camp.representations(x) for x in ref])
        self.centroid = np.stack([unit(v) for v in vecs.mean(0)])

    def score(self, idx, text, pcm):
        from bench.hearing import edit
        from shira.language import clean

        if not np.isfinite(pcm).all():
            raise ValueError("invalid synthesized waveform")
        a = measure(pcm)
        x = resample_poly(pcm, 2, 3)
        hyp = self.listener.transcribe(np.rint(np.clip(x, -1, 1) * 32767).astype("<i2"))
        tokens = clean(text).split()
        errors = edit(tokens, clean(hyp).split())
        reference, within = timbre(x, self.camp, self.centroid)
        return {
            "index": idx,
            "errors": errors,
            "words": len(tokens),
            "timbre": reference,
            "within": within,
            **{k: a[k] for k in FIELDS},
        }


def timbre(x, camp, centroid):
    """Only the two cosine values consumed by bench.nano.score. No other windows."""
    from bench.voice_continuity import PART, fbank, levels, rounded

    level, threshold = levels(x)
    mel = fbank(x)
    active = mel[level[1 : len(mel) + 1] > threshold]
    n = len(active) // PART
    if not n:
        return None, None
    reference = rounded(camp.embed(mel) @ centroid[0])
    if n < 2:
        return reference, None
    a, b = map(camp.embed, np.array_split(active, 2))
    return reference, rounded(np.sum(a * b) if n == 2 else a @ b)


def _listen():
    return [
        "Давай я сначала расскажу, как это работает, а потом мы вместе всё проверим.",
        "Подожди, а если эти две поменять местами? О, так гораздо лучше!",
        "Слушай, я тут, кажется, кое-что нашла!",
        "Ну пожалуйста, дай мне ещё одну попытку!",
        "Вот теперь я вижу, где ошиблась. Смотри, этот кусочек сюда вообще не подходит.",
        "Привет, я Широ. А тебя как зовут?",
    ]


def _both():
    from bench.nano import EVAL
    from scripts.flow_dataset import PROBE

    return EVAL + PROBE


def _render(synth, text, idx, variant, playful=False, *, neutral6=False):
    from shira.mel_sampler import interpretation

    t, f, temp, steps = VARIANTS[variant]
    style = "playful" if playful else "neutral"
    listen = playful or neutral6
    ctrl = interpretation("neutral", 0, None, style)[1] if listen else None
    synth.settings.update(controls=ctrl, temperature=temp, steps=steps, acting_gain=1.0)
    value = synth.front.stress(text)
    seed = (
        int.from_bytes(
            hashlib.blake2b((style + "/" + value).encode(), digest_size=8).digest(),
            "big",
        )
        if listen
        else 920 + idx
    )
    rng = Noise(seed, t, f)
    if listen:
        mel = synth.sentence(value, style, rng, lambda: False)
        # Match sf.write(..., PCM_16) from runs/listen.py.
        clipped = np.clip(synth.voc.render(mel) * 1.58, -1, 32767 / 32768)
        return np.floor(clipped * 32768).astype("f4") / 32768
    parts = []
    for s in segment(value):
        mel = synth.sentence(s, style, rng, lambda: False)
        parts.extend(synth.voc.stream(mel))
    return np.concatenate(parts)


def aggregate(rows):
    errors = sum(r["errors"] for r in rows)
    words = sum(r["words"] for r in rows)
    out = {
        "phrases": len(rows),
        "errors": errors,
        "words": words,
        "wer": round(errors / words, 5),
    }
    for key in ("timbre", "within", *FIELDS):
        values = [r[key] for r in rows if r[key] is not None]
        out[key] = round(float(np.median(values)), 5) if values else None
    out["clipped_clips"] = sum(int(r["clipped_pct"] > 0) for r in rows)
    return out


def vowel_summary(rows):
    """Medians per accepted prompt. Keep rejected counts visible."""
    valid = [r for r in rows if r["accepted"]]
    out = {
        "phrases": len(rows),
        "accepted": len(valid),
        "frames": sum(r["frames"] for r in valid),
        "vowels": sum(r["vowels"] for r in valid),
        "omitted_low_energy": sum(r["omitted_low_energy"] for r in valid),
        "losses": sum(len(r["internal_loss_ms"]) for r in valid),
    }
    for key in (
        "fit",
        "hnr_db",
        "hnr_p10_db",
        "f0_hz",
        "weak_pct",
        "interharmonic_db",
        "hf_floor_db",
        "vowel_2_4k_db",
        "vowel_8_12k_db",
    ):
        values = [r[key] for r in valid if r[key] is not None]
        out[key] = round(float(np.median(values)), 5) if values else None
    return out


def review_points(rows, vowels):
    """Index useful listening probes without saving text or utterances."""
    out = []
    for row, vowel in zip(rows, vowels, strict=True):
        upper = row["sibilant_hf_p90_db"]
        if not vowel["accepted"]:
            out.append({"index": row["index"], "fit": vowel["fit"], "accepted": False})
        elif (
            vowel["internal_loss_ms"]
            or vowel["weak_pct"] >= 10
            or (upper is not None and upper > -8)
        ):
            out.append(
                {
                    "index": row["index"],
                    "fit": vowel["fit"],
                    "weak_pct": vowel["weak_pct"],
                    "hnr_p10_db": vowel["hnr_p10_db"],
                    "internal_loss_ms": vowel["internal_loss_ms"],
                    "sibilant_hf_p90_db": upper,
                }
            )
    return out


def run(models, variants, datasets, report, checkpoint=None, align=False):
    from shira.pronounce import Pronouncer
    from shira.ru_front import RussianFront

    started = time.perf_counter()
    judge = Judge()
    if align:
        import torch

        from bench.voice_quality import aligned
        from shira.mel_align import Aligner

        torch.set_num_threads(1)
        engine = Aligner(path=Path("data/raw/tts"), device="cpu")
    sets = {}
    if "both" in datasets:
        sets["both"] = _both()
    if "playful" in datasets:
        sets["playful"] = _listen()
    if "neutral6" in datasets:
        sets["neutral6"] = _listen()
    front = Path(".local/models/accent.bin")
    report.mkdir(parents=True, exist_ok=True)
    for name in models:
        source = checkpoint if name == "candidate" else MODELS[name]
        digest = hashlib.sha256(source.read_bytes()).hexdigest()
        net = Synth(
            "runs/mel",
            model=source,
            threads=1,
            accent=front,
            steps=3,
            temperature=0.72,
            rate=1.09,
            gain=1,
            schedule=1,
        )
        for key, texts in sets.items():
            playful = key == "playful"
            net.front = RussianFront(front) if key != "both" else Pronouncer(front)
            for variant in variants:
                out = report / f"{name}-{key}-{variant}.json"
                if out.exists():
                    raise FileExistsError(out)
                start = time.perf_counter()
                rows, clips = [], {}
                for i, text in enumerate(texts):
                    pcm = _render(
                        net, text, i, variant, playful, neutral6=key == "neutral6"
                    )
                    rows.append(judge.score(i, text, pcm))
                    if align:
                        clips[i] = text, pcm
                summary = aggregate(rows)
                t, f, temp, steps = VARIANTS[variant]
                data = {
                    "model": name,
                    "sha256": digest,
                    "dataset": key,
                    "variant": variant,
                    "time": t,
                    "frequency": f,
                    "temperature": temp,
                    "steps": steps,
                    "summary": summary,
                    "rows": rows,
                }
                if align:
                    scores = aligned(clips, engine=engine, front=net.front)
                    data["vowels"] = [scores[i] for i in range(len(rows))]
                    clips.clear()
                with out.open("x", encoding="utf8") as stream:
                    json.dump(data, stream, allow_nan=False)
                print(
                    name,
                    key,
                    variant,
                    summary["errors"],
                    summary["words"],
                    summary["timbre"],
                    summary["hnr_db"],
                    summary["interharmonic_db"],
                    summary["vowel_hf_floor_db"],
                    round(time.perf_counter() - start, 1),
                    round(time.perf_counter() - started, 1),
                    flush=True,
                )


def compare_trials(baseline, trial):
    """Positive counts mean a larger value, not necessarily an improvement."""
    if (
        baseline["sha256"] != trial["sha256"]
        or baseline["dataset"] != trial["dataset"]
        or baseline["variant"] != "base"
    ):
        raise ValueError("unpaired voice trials")
    left, right = baseline["rows"], trial["rows"]
    for a, b in zip(left, right, strict=True):
        if a["words"] != b["words"] or a["index"] != b["index"]:
            raise ValueError("mismatched test prompts")
    return _deltas(
        left,
        right,
        (
            "errors",
            "timbre",
            "within",
            "hnr_db",
            "hnr_p10_db",
            "interharmonic_db",
            "vowel_hf_floor_db",
            "vowel_2_4k_db",
            "vowel_8_12k_db",
            "sibilant_hf_p90_db",
            "weak_core_pct",
        ),
    )


def _deltas(left, right, fields):
    result = {}
    for key in fields:
        diff = [
            b[key] - a[key]
            for a, b in zip(left, right, strict=True)
            if a.get("accepted", True)
            and b.get("accepted", True)
            and a[key] is not None
            and b[key] is not None
        ]
        result[key] = [
            round(float(np.median(diff)), 5) if diff else None,
            sum(x > 0 for x in diff),
            sum(x < 0 for x in diff),
            len(diff),
        ]
    return result


def _paired_bounds(left, right):
    """Descriptive paired 5th–95th percentile bounds, sampling whole prompts."""
    n = len(left)
    if n < 2:
        return {}
    index = np.random.default_rng(921).integers(n, size=(4096, n))
    words = np.array([r["words"] for r in left])
    errors = np.array(
        [b["errors"] - a["errors"] for a, b in zip(left, right, strict=True)]
    )

    def bounds(x):
        return [round(float(v), 5) for v in np.percentile(x, [5, 95])]

    out = {"wer_pp": bounds(100 * errors[index].sum(1) / words[index].sum(1))}
    for key in ("timbre", "hnr_db", "interharmonic_db", "sibilant_hf_p90_db"):
        if any(r[key] is None for rows in (left, right) for r in rows):
            continue
        change = np.array([b[key] - a[key] for a, b in zip(left, right, strict=True)])
        out[key] = bounds(np.median(change[index], axis=1))
    return out


def moments(t, f):
    """Audit marginal variance, adjacent correlations, and frame-pair seams."""
    noise = (
        Noise(920, t, f)
        .standard_normal((20, 256, 200), np.float32)
        .reshape(20, -1, 100)
    )

    def correlation(x, y):
        x = x - x.mean(dtype=np.float64)
        y = y - y.mean(dtype=np.float64)
        return round(
            float(np.mean(x * y) / np.sqrt(np.mean(x * x) * np.mean(y * y))), 5
        )

    return {
        "mean": round(float(noise.mean()), 5),
        "std": round(float(noise.std()), 5),
        "time_lag1": correlation(noise[:, 1:], noise[:, :-1]),
        "frequency_lag1": correlation(noise[:, :, 1:], noise[:, :, :-1]),
        "across_pair": correlation(noise[:, 2::2], noise[:, 1:-1:2]),
        "through_diagonal": correlation(noise[:, 1:, 1:], noise[:, :-1, :-1]),
        "across_frequency_wrap": correlation(noise[:, 1:, 0], noise[:, :-1, -1]),
    }


def summarize(folder):
    """Aggregate only named experiments, keeping no waveforms or transcripts."""
    out = {
        "experiment": "T-One corpus WER, CAM++ reference/within cosines, 24 kHz signal diagnostics.",
        "both": "bench.mel EVAL + PROBE. Neutral, gain=1, seed=920+i, rate=1.09, schedule=1.",
        "playful": "Six local runs/listen.py prompts. Playful controls and deterministic per-prompt seeds. Acting gain=1, PCM gain=1.58.",
        "neutral6": "Same six local prompts, controls and per-prompt seeds for neutral delivery. Acting gain=1, PCM gain=1.58.",
        "parameters_order": ["rho_time", "rho_mel", "temperature", "steps"],
        "parameters": VARIANTS,
        "paired_delta_order": ["median_change", "increased", "decreased", "n_compared"],
        "review": "Zero-based examples with a skipped alignment, an internal vowel break, at least 10% weak centered frames or a 4-10 kHz upper decile above -8 dB. Listening pointers only.",
        "bootstrap": "Paired whole prompts, seed 921, 4096 draws. Percentiles 5 and 95 of WER change in percentage points or median per-prompt difference. Exploratory only.",
        "weights": {},
        "results": {},
    }
    for model in (*MODELS, "candidate"):
        for dataset in ("both", "playful", "neutral6"):
            rows = {}
            baseline = None
            for variant, config in VARIANTS.items():
                path = Path(folder) / f"{model}-{dataset}-{variant}.json"
                if not path.is_file():
                    continue
                trial = json.loads(path.read_text(encoding="utf-8"))
                if (
                    trial["model"] != model
                    or trial["variant"] != variant
                    or trial["dataset"] != dataset
                    or trial["summary"] != aggregate(trial["rows"])
                    or config
                    != tuple(
                        trial[k] for k in ("time", "frequency", "temperature", "steps")
                    )
                ):
                    raise ValueError("inconsistent voice trial")
                if out["weights"].setdefault(model, trial["sha256"]) != trial["sha256"]:
                    raise ValueError("mixed source checkpoints")
                row = {"metrics": trial["summary"]}
                if "vowels" in trial:
                    if len(trial["vowels"]) != len(trial["rows"]):
                        raise ValueError("mismatched vowel alignment results")
                    row["aligned_vowels"] = vowel_summary(trial["vowels"])
                    row["review"] = review_points(trial["rows"], trial["vowels"])
                if variant == "base":
                    baseline = trial
                elif baseline:
                    row["paired_delta"] = compare_trials(baseline, trial)
                    row["paired_bootstrap90"] = _paired_bounds(
                        baseline["rows"], trial["rows"]
                    )
                    if "vowels" in trial and "vowels" in baseline:
                        row["vowel_delta"] = _deltas(
                            baseline["vowels"],
                            trial["vowels"],
                            (
                                "hnr_db",
                                "hnr_p10_db",
                                "weak_pct",
                                "interharmonic_db",
                                "hf_floor_db",
                                "vowel_2_4k_db",
                                "vowel_8_12k_db",
                            ),
                        )
                rows[variant] = row
            if rows:
                out["results"].setdefault(model, {})[dataset] = rows
    if not out["results"]:
        raise ValueError("no voice trials found")
    out["noise_check"] = {
        k: moments(t, f)
        for k, (t, f, _, _) in VARIANTS.items()
        if t or f or k == "base"
    }
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sources = p.add_mutually_exclusive_group()
    sources.add_argument(
        "--models", nargs="+", choices=list(MODELS), default=["h5", "hm", "r15", "adv1"]
    )
    sources.add_argument(
        "--checkpoint",
        type=Path,
        help="evaluate one local compatible .safetensors checkpoint under the name candidate",
    )
    p.add_argument(
        "--datasets",
        nargs="+",
        choices=["both", "playful", "neutral6"],
        default=["both", "playful"],
    )
    p.add_argument(
        "--variants", nargs="+", choices=list(VARIANTS), default=list(VARIANTS)
    )
    p.add_argument(
        "--align", action="store_true", help="measure vowel centers with local VITS"
    )
    p.add_argument(
        "--report",
        type=Path,
        required=True,
        help="new numeric trial files in this folder",
    )
    p.add_argument(
        "--summarize", type=Path, help="summarize existing trials into a new JSON file"
    )
    args = vars(p.parse_args())
    dest = args.pop("summarize")
    if dest:
        result = summarize(args["report"])
        with dest.open("x", encoding="utf8") as f:
            json.dump(result, f, ensure_ascii=False, indent=2, allow_nan=False)
            f.write("\n")
    else:
        if (path := args["checkpoint"]) is not None:
            if path.suffix != ".safetensors" or not path.is_file():
                p.error("expected a local .safetensors checkpoint")
            args["models"] = ["candidate"]
        run(**args)


if __name__ == "__main__":
    main()
