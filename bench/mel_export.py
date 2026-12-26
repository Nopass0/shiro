"""Paired CPU speech checks. Uses local models, never writes or plays audio."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from time import perf_counter, process_time

import numpy as np
import onnxruntime as ort

from shira.mel import SPEECH, Synth, durations, letters, segment
from shira.mel_stream import StreamingSynth

SETTINGS = {"steps": 6, "temperature": 0.63, "rate": 1.09}
CASES = [
    (
        "Я, кажется, поняла, в чём дело. Видишь вот этот кусочек? Его надо чуть-чуть повернуть.",
        "neutral",
    ),
    ("Мне кажется, для начала неплохо.", "neutral"),
    ("Как меня слышно?", "curious"),
    ("Не спеши. Попробуем ещё раз, вместе.", "calm"),
    ("Осталось всего две детали, и картинка готова!", "joy"),
    ("Теперь внимательно посмотри на нижний ряд.", "serious"),
    ("Я Широ. Сегодня сыграем в шахматы?", "playful"),
    (
        "Мы закончили первый этап проверки, и теперь можно собирать оставшиеся детали.",
        "focused",
    ),
]


def _score(a, b):
    if a.shape != b.shape or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("different output lengths or non-finite output")
    z = a.astype(np.float64) - b
    power = np.square(a.astype(np.float64)).mean()
    snr = 10 * np.log10(max(power, 1e-24) / max(np.square(z).mean(), 1e-24))
    return {"peak": round(float(np.abs(z).max()), 9), "snr_db": round(float(snr), 2)}


def _inputs(synth, text, style):
    ids, hints = letters(synth.front.stress(text))
    return ids[None], hints[None], np.asarray(SPEECH[style], np.float32)[None]


def _stage_check(ref, net):
    import torch

    results = {}
    for case, text in enumerate(("я", "я здесь.", CASES[0][0])):
        data = _inputs(net, text, "serious")
        ids, hints, style = data
        x, d = ref.net.encode(
            *map(torch.from_numpy, data), torch.ones((1, ids.size, 1))
        )
        ox, od = net.enc.run(None, {"ids": ids, "hints": hints, "style": style})
        assert np.array_equal(
            durations(d.numpy(), hints[0], net.settings["rate"]),
            durations(od, hints[0], net.settings["rate"]),
        )
        rng = np.random.default_rng(313 + case)
        pairs = (1, 38, 281)[case]
        rows = rng.integers(ids.size, size=(1, 2 * pairs), dtype=np.int64)
        phase = rng.standard_normal((1, 2 * pairs, 8), dtype=np.float32)
        cond, prior = ref.net.condition(
            x,
            torch.from_numpy(rows),
            torch.from_numpy(phase),
            torch.ones(1, pairs * 2, 1),
        )
        c, p = net.prior.run(
            None, {"features": x.numpy(), "indices": rows, "phase": phase}
        )
        state = rng.standard_normal(prior.shape, dtype=np.float32)
        t = np.array([[[[0.0, 0.37, 0.83][case]]]], np.float32)
        v = ref.net.predict(
            cond, torch.from_numpy(state), torch.from_numpy(t), torch.ones(1, pairs, 1)
        )
        ov = net.flow.run(None, {"context": cond.numpy(), "state": state, "time": t})[0]
        for name, a, b in (
            ("text", x, ox),
            ("timing", d, od),
            ("prior", prior, p),
            ("context", cond, c),
            ("velocity", v, ov),
        ):
            results.setdefault(name, []).append(_score(a.numpy(), b)["peak"])
    return {name: max(values) for name, values in results.items()}


def _timing_check(ref, net):
    import torch

    count = match = tot = equal = 0
    for line in Path("data/voice_phrases.tsv").read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        raw = line.split("\t")[-1]
        for text in segment(net.front.stress(raw)):
            ids, hints = letters(text)
            args = {
                "ids": ids[None],
                "hints": hints[None],
                "style": np.zeros((1, 4), np.float32),
            }
            _, d = ref.net.encode(
                *map(torch.from_numpy, args.values()), torch.ones(1, len(ids), 1)
            )
            _, od = net.enc.run(None, args)
            a, b = [durations(z, hints, net.settings["rate"]) for z in (d.numpy(), od)]
            count += 1
            match += int(np.array_equal(a, b))
            tot += len(a)
            equal += int((a == b).sum())
    return {
        "phrases": count,
        "identical": match,
        "letters": tot,
        "letter_durations_identical": equal,
    }


def _pcm(net, text, style, seed, mode):
    if mode == "torch" or mode == "onnx":
        return Synth.stream(net, text, style, seed)
    net.lookahead = net.radius if mode == "exact" else int(mode)
    return net.stream(text, style, seed)


def _quality(ref, net):
    rows = []
    for i, (text, style) in enumerate(CASES):
        seed = 21 + i
        parts = list(_pcm(net, text, style, seed, "onnx"))
        y = np.concatenate(parts)
        joins = np.cumsum(list(map(len, parts)))[:-1]
        row = {"case": i, "style": style, "samples": len(y)}
        if ref:
            (s,) = segment(net.front.stress(text))
            orig = ref.sentence(s, style, np.random.default_rng(seed), lambda: False)
            mel = net.sentence(s, style, np.random.default_rng(seed), lambda: False)
            row["mel_vs_torch"] = _score(orig, mel)
            raw = np.concatenate(list(ref.voc.stream(orig)))
            row["pcm_vs_torch"] = _score(raw, y)
        for mode in ("exact", "16", "10"):
            out = np.concatenate(list(_pcm(net, text, style, seed, mode)))
            result = _score(y, out)
            jump = np.diff(y)[joins - 1] - np.diff(out)[joins - 1]
            result["max_join_error"] = round(float(np.abs(jump).max(initial=0)), 9)
            row[mode] = result
        rows.append(row)
    net.lookahead = net.radius
    return rows


def _render(net, mode):
    t = perf_counter()
    cpu = process_time()
    stream = _pcm(net, *CASES[0], 21, mode)
    a = next(stream)
    first = perf_counter()
    firstcpu = process_time()
    b = next(stream)
    second = perf_counter()
    total = len(a) + len(b) + sum(map(len, stream))
    end = perf_counter()
    return {
        "pcm_s": round(total / 24000, 4),
        "first_ms": (first - t) * 1000,
        "second_gap_ms": (second - first) * 1000,
        "total_ms": (end - t) * 1000,
        "cpu_first_ms": (firstcpu - cpu) * 1000,
        "cpu_total_ms": (process_time() - cpu) * 1000,
    }


def buffers(net, repeats=3):
    """Minimum queued audio before each new block, assuming immediate playback."""
    if repeats <= 0:
        raise ValueError("expected a positive repeat count")
    saved = net.first, net.batch, net.lookahead
    net.lookahead = net.radius
    result = {}
    try:
        ref = np.concatenate(list(Synth.stream(net, *CASES[0], seed=21)))
        for first, batch in ((24, 128), (64, 64), (72, 128)):
            net.first, net.batch = first, batch
            trials = []
            for _ in range(repeats):
                blocks, ready = [], []
                t = perf_counter()
                for block in net.stream(*CASES[0], seed=21):
                    ready.append((perf_counter() - t) * 1000)
                    blocks.append(block)
                played = np.asarray(ready[1:]) - ready[0]
                queued = np.cumsum(list(map(len, blocks)))[:-1] * 1000 / net.sample_rate
                trials.append(
                    (ready[0], ready[1] - ready[0], min(queued - played), ready[-1])
                )
            keys = ("first_ms", "gap_ms", "min_buffer_ms", "total_ms")
            stats = dict(
                zip(keys, np.round(np.median(trials, axis=0), 2).tolist(), strict=True)
            )
            stats["min_buffer_all_ms"] = round(float(min(t[2] for t in trials)), 2)
            stats["quality"] = _score(ref, np.concatenate(blocks))
            result[f"{first}/{batch}"] = stats
    finally:
        net.first, net.batch, net.lookahead = saved
    return result


def benchmark(
    root,
    accent,
    model=None,
    threads=1,
    repeats=5,
    quality=True,
    *,
    steps=6,
    temperature=0.63,
    rate=1.09,
):
    import platform

    config = {"steps": steps, "temperature": temperature, "rate": rate}
    settings = {**config, "threads": threads, "accent": accent}
    t = perf_counter()
    net = StreamingSynth(root, **settings)
    load_ms = (perf_counter() - t) * 1000
    net.prepare()
    m = net.flow.get_modelmeta().custom_metadata_map
    result = {
        "runtime": sys.platform,
        "python": platform.python_version(),
        "numpy": np.__version__,
        "ort": ort.__version__,
        "threads": threads,
        "settings": config,
        "model": m,
        "load_ms": round(load_ms, 1),
        "graphs": {
            name: {
                "size": p.stat().st_size,
                "sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
            }
            for name in ("text", "prior", "flow", "vocos")
            if (p := root / (name + ".onnx")).is_file()
        },
    }
    ref = None
    if model is not None:
        if hashlib.sha256(model.read_bytes()).hexdigest() != m["source_sha256"]:
            raise ValueError("reference model differs from exported checkpoint")
        import torch

        result["torch"] = torch.__version__
        ref = Synth(root, model=model, **settings)
        ref.prepare()
        if quality:
            result["max_absolute_stage_error"] = _stage_check(ref, net)
            result["timings"] = _timing_check(ref, net)
    if quality:
        result["quality"] = _quality(ref, net)
    modes = (["torch"] if ref else []) + ["onnx", "exact", "16", "10"]
    perf = {name: [] for name in modes}
    if repeats:
        for r in range(repeats + 1):
            for mode in modes[r % len(modes) :] + modes[: r % len(modes)]:
                value = _render(ref if mode == "torch" else net, mode)
                if r:
                    perf[mode].append(value)
        result["repeats"] = repeats
        result["warm_median"] = {
            mode: {
                k: round(float(np.median([s[k] for s in series])), 3) for k in series[0]
            }
            for mode, series in perf.items()
        }
        result["first_samples_ms"] = {
            mode: [round(s["first_ms"], 2) for s in series]
            for mode, series in perf.items()
        }
    result["torch_imported"] = "torch" in sys.modules
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("runs/mel2"))
    p.add_argument("--model", type=Path, help="optional PyTorch comparison")
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--accent", type=Path, default=Path(".local/models/accent.bin"))
    p.add_argument("--repeats", type=int, default=5)
    p.add_argument("--steps", type=int, default=SETTINGS["steps"])
    p.add_argument("--temperature", type=float, default=SETTINGS["temperature"])
    p.add_argument("--rate", type=float, default=SETTINGS["rate"])
    p.add_argument("--speed-only", action="store_true")
    p.add_argument("--buffers", action="store_true", help="test playback headroom only")
    p.add_argument("--report", type=Path)
    args = p.parse_args()
    settings = {"steps": args.steps, "temperature": args.temperature, "rate": args.rate}
    if args.buffers:
        net = StreamingSynth(
            args.root, threads=args.threads, accent=args.accent, **settings
        )
        net.prepare()
        report = buffers(net, args.repeats)
    else:
        report = benchmark(
            args.root,
            args.accent,
            args.model,
            args.threads,
            args.repeats,
            not args.speed_only,
            **settings,
        )
    payload = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        with args.report.open("x", encoding="utf-8") as f:
            f.write(payload + "\n")
    else:
        print(payload)


if __name__ == "__main__":
    main()
