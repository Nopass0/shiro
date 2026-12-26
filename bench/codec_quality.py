"""Compare the mono codec to the unmodified MOSS decoder and SciPy FIR in memory."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import onnxruntime as ort
from scipy import signal

from shira.codec import FRAME_SAMPLES, MODEL, SOURCE, Codec

FULL = "moss_audio_tokenizer_decode_full.onnx"


def _session(path):
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = opts.inter_op_num_threads = 1
    opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
    return ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])


class Reference:
    """Unmodified stereo step model, one state per utterance, separate FIR."""

    def __init__(self, folder):
        self.session = _session(Path(folder) / SOURCE)
        self.initial = {
            k.name: np.full(
                k.shape,
                -1 if "positions" in k.name else 0,
                np.float32 if k.type == "tensor(float)" else np.int32,
            )
            for k in self.session.get_inputs()[2:]
        }

    def __call__(self, codes):
        state = self.initial
        parts = []
        for start in range(0, len(codes), 8):
            rows = codes[start : start + 8]
            pcm, length, *carry = self.session.run(
                None,
                dict(
                    audio_codes=rows[None],
                    audio_code_lengths=np.array([len(rows)], np.int32),
                    **state,
                ),
            )
            state = dict(zip(state, carry, strict=True))
            parts.append(pcm[0, :, : length[0]])
        stereo = np.concatenate(parts, axis=1)
        return signal.resample_poly(stereo.mean(axis=0), 1, 3)


def _energy(x):
    return float(np.square(x, dtype=np.float64).sum())


def _snr(power, error):
    return 10 * math.log10(max(power, 1e-30) / max(error, 1e-30))


def measurements(reference, parts):
    y = np.concatenate(parts)
    if y.shape != reference.shape or not np.isfinite(y).all() or y.dtype != np.float32:
        raise ValueError("Wrong output length, format or non-finite sample")
    error = abs(reference - y)
    seams = np.cumsum([len(part) for part in parts[:-1]])
    nearby = [float(error[max(0, i - 20) : i + 20].max()) for i in seams]
    energy, squared_error = _energy(reference), _energy(error)
    return {
        "samples": len(y),
        "snr_db": _snr(energy, squared_error),
        "signal_energy": energy,
        "squared_error": squared_error,
        "max_abs": float(error.max()),
        "seams": len(seams),
        "max_abs_near_seams": max(nearby, default=0),
    }


def summarize(rows):
    samples = sum(r["samples"] for r in rows)
    power = sum(r["signal_energy"] for r in rows)
    error = sum(r["squared_error"] for r in rows)
    return {
        "utterances": len(rows),
        "samples": samples,
        "frames": samples // FRAME_SAMPLES,
        "aggregate_snr_db": round(_snr(power, error), 4),
        "minimum_snr_db": round(min(r["snr_db"] for r in rows), 4),
        "rms_error": math.sqrt(error / samples),
        "max_abs": max(r["max_abs"] for r in rows),
        "seams": sum(r["seams"] for r in rows),
        "max_abs_near_seams": max(r["max_abs_near_seams"] for r in rows),
    }


def _read_codes(path, count):
    with np.load(path, allow_pickle=False) as data:
        keys = sorted(
            (k for k in data if k.startswith("a") and k[1:].isdigit()),
            key=lambda k: int(k[1:]),
        )
        return [np.ascontiguousarray(data[key], dtype=np.int32) for key in keys[:count]]


def evaluate(folder, model, tokens, count=120, full_checks=4):
    codes = _read_codes(tokens, count)
    if not codes:
        raise ValueError("No code sequences to test")
    engine = Codec(model=model)
    if not engine.optimized:
        raise ValueError("Expected the optimized mono graph")
    source = Reference(folder)
    rows, extra = [], []
    full = _session(folder / FULL) if full_checks else None
    for index, sequence in enumerate(codes):
        ref = source(sequence)
        chunks = list(engine.frames(sequence, first=1, batch=4))
        rows.append(measurements(ref, chunks))
        if index < full_checks:
            pcm, length = full.run(
                None,
                {
                    "audio_codes": sequence[None],
                    "audio_code_lengths": np.array([len(sequence)], np.int32),
                },
            )
            whole = signal.resample_poly(pcm[0, :, : length[0]].mean(0), 1, 3)
            extra.append(measurements(whole, chunks))
            if index + 1 == full_checks:
                full = None
        if (index + 1) % 20 == 0:
            print(f"Compared {index + 1}/{len(codes)}", flush=True)
    report = {
        "runtime_version": ort.__version__,
        "reference": "original stereo step in groups of 8, channel mean, scipy.signal.resample_poly(1,3)",
        "first": 1,
        "batch": 4,
        "seam_radius_samples": 20,
        "corpus": summarize(rows),
    }
    if extra:
        report["against_full"] = summarize(extra)
    # Exceed all sliding windows several times, using the same complete sequence
    # for both paths so the FIR sees identical padding at the two boundaries.
    long_codes = np.concatenate(codes)[:275]
    long_ref = source(long_codes)
    report["long_sequence"] = {
        f"first_1_batch_{batch}": summarize(
            [
                measurements(
                    long_ref, list(engine.frames(long_codes, first=1, batch=batch))
                )
            ]
        )
        for batch in (1, 4, 8)
    }
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=Path("data/raw/moss"))
    parser.add_argument("--model", type=Path, default=Path("runs/codec") / MODEL)
    parser.add_argument(
        "--tokens", type=Path, default=Path("data/raw/voice2/tokens.npz")
    )
    parser.add_argument("--count", type=int, default=120)
    parser.add_argument("--full-checks", type=int, default=4)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    report = evaluate(
        args.folder, args.model, args.tokens, args.count, args.full_checks
    )
    text = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)
    print(text)
    if args.out:
        args.out.parent.mkdir(exist_ok=True, parents=True)
        args.out.write_text(text + "\n", encoding="utf-8")
    checks = [report["corpus"], *report["long_sequence"].values()]
    if "against_full" in report:
        checks.append(report["against_full"])
    if any(row["minimum_snr_db"] < 90 or row["max_abs"] > 2e-5 for row in checks):
        raise SystemExit("Codec regression against original decoder")


if __name__ == "__main__":
    main()
