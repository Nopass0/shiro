"""Offline, single-thread FastNano evaluation. PCM and recognition stay in RAM."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np

from bench.hearing import edit
from bench.nano import UNSEEN, score
from bench.voice_continuity import Timbre, analyze, reference_data, unit
from shira.fast_nano import FastNano
from shira.hearing import Listener
from shira.language import clean
from shira.nano_cache import SharedGlobal
from shira.speech import session

PROMPTS = [
    "Сыграем в шахматы? Можно обдумать несколько ходов вперёд.",
    "Мне интересно найти правило по нескольким примерам.",
    "Давай сделаем паузу? Несколько попыток подряд не удались.",
    "Мы не закончили задачу. Вернёмся к ней или оставим на потом?",
    *UNSEEN,
]
STYLES = ("neutral", "bright", "calm")
BATCHES = ((1, 3), (1, 1, 2, 3), (2, 2), (2, 3), (3, 3))


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def ablation(source, seed, n=128):
    """Isolate Local trim and data type costs. Outputs are never written."""
    import onnx
    import onnxruntime as ort

    from scripts.nano_accel import convert

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = opts.inter_op_num_threads = 1
    models, sizes = {}, {}
    for unsigned in (False, True):
        for trim in (False, True):
            name = ("u8" if unsigned else "s8") + ("_kv" if trim else "_qkv")
            graph = convert(onnx.load(source), unsigned=unsigned, trim=trim)
            payload = graph.SerializeToString()
            sizes[name] = len(payload)
            models[name] = ort.InferenceSession(
                payload, opts, providers=["CPUExecutionProvider"]
            )
            del payload, graph

    rng = np.random.default_rng(seed)
    sequence = list(models)
    costs = {name: [] for name in models}
    same = 0
    for i in range(-8, n):
        inputs = {
            "hidden": rng.standard_normal((1, 768), np.float32),
            "seen": rng.random((16, 1, 1024)) < 0.075,
            "random": rng.random(17, dtype=np.float32),
            "settings": np.asarray([0.8, 0.95, 1.2], np.float32),
        }
        # Rotate pair positions to even out first-call and cache effects.
        outputs = {}
        for name in sequence:
            t = time.thread_time_ns()
            more, codes = models[name].run(None, inputs)
            elapsed = (time.thread_time_ns() - t) * 1.0e-6
            outputs[name] = (more.item(), codes.tobytes())
            if i >= 0:
                costs[name].append(elapsed)
        sequence = sequence[1:] + sequence[:1]
        for kind in ("s8", "u8"):
            if outputs[kind + "_kv"] != outputs[kind + "_qkv"]:
                raise ValueError("trimming the unused query changed the output")
        if i >= 0 and outputs["s8_kv"] == outputs["u8_kv"]:
            same += 1
    metrics = {
        name: {
            "median_ms": round(float(np.median(times)), 4),
            "p90_ms": round(float(np.percentile(times, 90)), 4),
            "bytes": sizes[name],
        }
        for name, times in costs.items()
    }
    return {
        "n": n,
        "warmup": 8,
        "trim_exact": True,
        "matched_across_formats": same,
        "metrics": metrics,
    }


class _Meter:
    def __init__(self, fun):
        self.fun = fun
        self.steps = []

    def run(self, *args):
        t = time.thread_time_ns()
        result = self.fun(*args)
        self.steps.append((time.thread_time_ns() - t) * 1.0e-6)
        return result


def _voice(models, global_model, local_model):
    voice = FastNano(models, threads=1, local_threads=1)
    if global_model:
        SharedGlobal(global_model, threads=1, capacity=1024).attach(voice)
    if local_model:
        voice.l = session(local_model, 1)
    return voice


def render(models, global_model, local_model, limit, seed):
    """Yield one finished synthetic utterance in memory. No waveform logging."""
    voice = _voice(models, global_model, local_model)
    prefix = []
    for style in STYLES:
        start = time.thread_time_ns()
        voice.prepare(style)
        prefix.append((time.thread_time_ns() - start) * 1.0e-6)
    glob = _Meter(voice._step)
    local = _Meter(voice.l.run)
    voice._step = glob.run
    voice.l = local
    for i, prompt in enumerate(PROMPTS[:limit]):
        glob.steps.clear()
        local.steps.clear()
        samples = []
        first_ms = None
        started = time.perf_counter()
        cpu = time.thread_time_ns()
        for chunk in voice.frames(prompt, style=STYLES[i % 3], seed=seed + i):
            if first_ms is None:
                first_ms = (time.perf_counter() - started) * 1.0e3
            samples.append(chunk)
        elapsed = (time.perf_counter() - started) * 1.0e3
        cpu_ms = (time.thread_time_ns() - cpu) * 1.0e-6
        pcm = np.concatenate(samples) if samples else np.empty(0, np.float32)
        if not np.isfinite(pcm).all():
            raise ValueError("nonfinite audio")
        duration = len(pcm) / 16
        timing = {
            "i": i,
            "seconds": duration / 1000,
            "steps": len(local.steps),
            "first_ms": round(first_ms if first_ms is not None else elapsed, 3),
            "rtf": round(elapsed / duration, 6) if duration else None,
            "cpu_rtf": round(cpu_ms / duration, 6) if duration else None,
            "prefix_ms": round(prefix[i % 3], 3),
            "local_ms": round(float(np.median(local.steps)), 4)
            if local.steps
            else None,
            "global_ms": round(float(np.median(glob.steps[1:])), 4)
            if len(glob.steps) > 1
            else None,
            "local_fraction": round(sum(local.steps) / max(cpu_ms, 1.0e-9), 4),
        }
        yield timing, pcm


def startup_delay(cost_ms, duration_ms):
    """Extra delay beyond the first ready block for gapless ideal playback."""
    if not len(cost_ms) or len(cost_ms) != len(duration_ms):
        raise ValueError("expected matching non-empty block costs and durations")
    for values in (cost_ms, duration_ms):
        a = np.asarray(values, dtype=float)
        if a.ndim != 1 or not np.isfinite(a).all() or (a < 0).any():
            raise ValueError("negative or non-finite queue timing")
    remaining = np.cumsum(cost_ms[1:]) - np.cumsum(duration_ms[:-1])
    return float(np.max(remaining, initial=0.0))


def _schedule(codec, codes, step_ms, schedule):
    """Replay measured code-generation times with real chunked decoding."""
    if not len(codes) or len(step_ms) != len(codes) + 1:
        raise ValueError("expected at least one frame and its final stop step")
    if not schedule or any(type(n) is not int or n < 1 for n in schedule):
        raise ValueError("expected a sequence of positive batch sizes")
    pos = 0
    stream = codec.stream()
    waves, costs = [], []
    while pos < len(codes):
        n = schedule[min(len(waves), len(schedule) - 1)]
        end = min(pos + n, len(codes))
        # At an exactly full last batch the caller sees EOS on its next request.
        flush_here = end == len(codes) and end - pos < n
        started = time.thread_time_ns()
        pcm = stream.push(codes[pos:end])
        elapsed = (time.thread_time_ns() - started) * 1.0e-6
        costs.append(
            sum(step_ms[pos:end]) + elapsed + (step_ms[-1] if flush_here else 0)
        )
        waves.append(pcm)
        pos = end
    started = time.thread_time_ns()
    waves.append(stream.finish())
    costs.append(
        (time.thread_time_ns() - started) * 1.0e-6 + (0 if flush_here else step_ms[-1])
    )
    duration = [len(x) / 16 for x in waves]
    return np.concatenate(waves), {
        "first_ms": round(costs[0], 3),
        "extra_buffer_ms": round(startup_delay(costs, duration), 3),
        "extra_buffer_ms_at_1_5x_cost": round(
            startup_delay(np.asarray(costs) * 1.5, duration), 3
        ),
        "cpu_rtf": round(sum(costs) / sum(duration), 5),
    }


def tails(models, global_model, local_model, limit, seed):
    """Estimate queue starvation without recording, playback or timing sleeps."""
    voice = _voice(models, global_model, local_model)
    rows = []
    for i, prompt in enumerate(PROMPTS[:limit]):
        style = STYLES[i % 3]
        voice.prepare(style)
        source = voice.generate(prompt, style=style, seed=seed + i)
        codes, step_ms = [], []
        while True:
            t = time.thread_time_ns()
            row = next(source, None)
            step_ms.append((time.thread_time_ns() - t) * 1.0e-6)
            if row is None:
                break
            codes.append(row)
        if not codes:
            raise ValueError("empty sequence")
        # Rotate order so the first decoder invocation is not always attributed
        # to one schedule. All five schedules receive exactly the same symbols.
        k = i % len(BATCHES)
        trials = {
            s: _schedule(voice.codec, codes, step_ms, s)
            for s in BATCHES[k:] + BATCHES[:k]
        }
        pcm = trials[BATCHES[0]][0].astype(np.float64)
        for schedule, (other, stats) in trials.items():
            if len(other) != len(codes) * 1280:
                raise ValueError("incomplete tail")
            signal = float(pcm @ pcm)
            if not (signal > 0 and np.isfinite(signal) and np.isfinite(other).all()):
                raise ValueError("empty or non-finite streaming output")
            snr = 10 * np.log10(
                signal / max(1.0e-20, float(np.square(pcm - other).sum()))
            )
            rows.append(
                {
                    "i": i,
                    "batch": list(schedule),
                    "exact": np.array_equal(pcm, other),
                    "snr_db": round(float(snr), 3),
                    **stats,
                }
            )
    summary = []
    for schedule in BATCHES:
        items = [r for r in rows if r["batch"] == list(schedule)]
        group = {"batch": list(schedule), "n": len(items)}
        for key in (
            "first_ms",
            "extra_buffer_ms",
            "extra_buffer_ms_at_1_5x_cost",
            "cpu_rtf",
        ):
            values = [r[key] for r in items]
            group[key] = round(float(np.median(values)), 4)
            group[key + "_max"] = max(values)
        group["snr_min_db"] = min(r["snr_db"] for r in items)
        group["exact"] = sum(r["exact"] for r in items)
        group["overruns"] = sum(r["extra_buffer_ms"] > 0 for r in items)
        summary.append(group)
    return {"metrics": summary, "rows": rows}


def judges():
    listener = Listener(Path(".local/models"), 1, with_events=False)
    judge = Timbre(Path("data/raw/camp.onnx"))
    ref, _ = reference_data(Path("data/raw/voice2/voice.zip"), ())
    center = unit(np.stack([judge.representations(x) for x in ref]).mean(0))
    return listener, judge, center


def assess(stream, metrics):
    listener, judge, center = metrics
    rows = []
    for r, pcm in stream:
        row = r.copy()
        ref = clean(PROMPTS[row["i"]]).split()
        row.update(gap=0, hard_cuts=0, words=len(ref), errors=len(ref))
        if len(pcm) > 3200:
            hyp = listener.transcribe(
                np.rint(np.clip(pcm, -1, 1) * 32767).astype("<i2")
            )
            quality = analyze(pcm, judge, center)
            p = quality["pause"]
            row.update(
                errors=edit(ref, clean(hyp).split()),
                timbre=quality["timbre"]["reference_cos"],
                within=quality["timbre"]["half_cos"],
                pitch=quality["pitch"]["median_hz"],
                span=quality["pitch"]["range_st"],
                p95step=quality["pitch"]["p95_step_st"],
                gap=p["longest_ms"] or 0,
                hard_cuts=p["abrupt_dropouts"] + p["zero_runs_200ms"],
            )
        rows.append(row)
    indices = score(rows)
    for key in ("local_ms", "global_ms", "local_fraction", "cpu_rtf", "prefix_ms"):
        v = [r[key] for r in rows if r[key] is not None]
        indices[key] = round(float(np.median(v)), 5) if v else None
    return {"metrics": indices, "rows": rows}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--models", type=Path, default=Path("runs/fast"))
    p.add_argument("--global-model", type=Path)
    p.add_argument("--local-model", type=Path)
    p.add_argument("--limit", type=int, default=12, choices=range(1, len(PROMPTS) + 1))
    p.add_argument("--seed", type=int, default=34)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument(
        "--tails",
        action="store_true",
        help="compare real decode blocks on one shared code trajectory",
    )
    mode.add_argument(
        "--ablation",
        action="store_true",
        help="test signed and unsigned Local with and without unused query",
    )
    p.add_argument("--report", type=Path)
    args = p.parse_args()
    local = args.local_model or args.models / "local.onnx"
    hashes = {"local": digest(local)}
    if args.ablation:
        result = ablation(local, args.seed)
    else:
        hashes["global"] = digest(args.global_model or args.models / "global.onnx")
        params = (
            args.models,
            args.global_model,
            args.local_model,
            args.limit,
            args.seed,
        )
        result = tails(*params) if args.tails else assess(render(*params), judges())
    result["seed"] = args.seed
    result["sha256"] = hashes
    if args.report:
        with args.report.open("x", encoding="utf-8") as f:
            json.dump(result, f, indent=2, allow_nan=False)
            f.write("\n")
    print(json.dumps(result["metrics"], allow_nan=False))


if __name__ == "__main__":
    main()
