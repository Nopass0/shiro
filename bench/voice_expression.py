"""Learn a small automatic prosody profile from approved, aligned cl15 takes.

Compares direct and generated speech with the same durations and vocoder.
Profiles contain distributional pitch corrections only, no source recording.
Uses one CPU thread. Reads the local speech partition without network access.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from bench.voice_clock import BASE, ROOT, digest, direct_takes
from bench.voice_continuity import levels, mono, pitch_track
from bench.voice_dialogue import args_for, render
from shira.mel import delivery_code
from shira.mel_dialogue import Dialogue
from shira.mel_expression import PITCH, PROGRESS, STYLES, VERSION, Expression, progress
from shira.mel_profile import VoiceProfile
from shira.mel_sampler import DesktopVoice, interpretation


def track(vocoder, mel, count):
    sig = mono(vocoder.render(mel), 24000)
    f = pitch_track(sig, levels(sig)[1])
    pos = np.clip(
        np.rint((2 * np.arange(count) + 1) * 256 / 240 - 2).astype(int), 0, len(f) - 1
    )
    return f[pos]


def mapped(records):
    """Transport equal quantiles in the coordinate used by the cl15 pitch head."""
    quantiles = np.linspace(0.015, 0.985, 81)
    a, b, predicted = np.quantile(records[:, :3], quantiles, axis=0).T
    return np.interp(PITCH, predicted, np.clip(a - b, -0.95, 0.55))


def fit(records):
    global_map = mapped(records)
    out = np.zeros((len(STYLES), len(PROGRESS), len(PITCH)), "f")
    for phase in range(len(PROGRESS)):
        take = records[np.clip((records[:, 4] * 3).astype(int), 0, 2) == phase]
        local = 0.68 * mapped(take) + 0.32 * global_map
        for k in range(len(STYLES)):
            group = take[take[:, 3] == k]
            alpha = len(group) / (len(group) + 180)
            curve = alpha * mapped(group) + (1 - alpha) * local if len(group) else local
            for _ in range(2):
                curve = np.convolve(
                    np.pad(curve, 1, mode="edge"), [0.22, 0.56, 0.22], "valid"
                )
            out[k, phase] = curve
    return out


def paired(record):
    """Distances in semitones on the same voiced frames in both renders."""
    out = {}
    factor = 12 / (4 * np.log(2.0))
    for j in np.unique(record[:, 5]):
        take = record[record[:, 5] == j]
        direct, base, adapted = take[:, (0, 1, 6)].T * factor
        q = np.linspace(0.05, 0.95, 30)
        target = np.quantile(direct, q)
        for key, v in (("before", base), ("after", adapted)):
            a = np.quantile(v, q)
            out.setdefault(key, []).append(
                [
                    np.mean(abs(target - a)),
                    abs(np.median(direct) - np.median(v)),
                    np.mean(abs(direct - v)),
                    abs(np.ptp(target) - np.ptp(a)),
                ]
            )
    result = {"rows": len(out["before"]), "frames": len(record)}
    for key, r in out.items():
        result[key] = dict(
            zip(
                ("quantiles_st", "median_st", "frame_st", "range_st"),
                np.mean(r, axis=0).round(5).tolist(),
                strict=True,
            )
        )
    return result


def run(args):
    import torch

    from shira.intonation import basis, hints

    torch.set_num_threads(1)
    table = basis("cpu")
    voice = DesktopVoice(args.base, threads=1, calibrated=False, connected=False)
    net = voice.synth
    source = voice.identity
    profile = VoiceProfile.load(args.models / "voice_profile.npz", source)
    dialogue = Dialogue.load(args.models / "voice_dialogue.npz", source)
    if not (profile and dialogue):
        raise ValueError("matching cl15 profiles required")
    groups = {"train": [], "dev": [], "test": []}
    for j, row in enumerate(direct_takes(args.source, args.reference)):
        key = "test" if row[0] == "valid" else "dev" if j % 8 == 3 else "train"
        groups[key].append((j, row))
    results = {}
    transport = None
    for part, rows in groups.items():
        dataset = []
        for step, (j, (_, style, text, ids, h, v, m)) in enumerate(rows):
            controls = profile.controls(
                style, interpretation("neutral", 0, None, style)[1]
            )
            controls[1] *= 0.78
            code = delivery_code(style, 0.60 if style == "playful" else 1.0)
            controls = np.concatenate([controls, code])[None]
            x, d = net.enc.run(
                None, {"ids": ids[None], "hints": h[None], "style": controls}
            )
            x, _ = dialogue.encode(text, controls, net.enc, x, d)
            plain = text.replace("+", "")
            c, a = net.prior.run(None, args_for(x, v))
            c, a = dialogue.adjust(plain, v, c, a)
            q = dialogue.estimate(c)
            raw = np.vstack([m, m[-1]]) if len(m) % 2 else m
            signal = (torch.from_numpy(raw).float()[None] + 2) / 2
            mask = torch.ones(*signal.shape[:2], 1)
            y = hints(signal, mask, table)[0].numpy()
            target = track(net.voc, m, len(q))
            base = track(net.voc, render(net, c, a, j + 731, len(m)), len(q))
            known = (
                (target > 145)
                & (target < 405)
                & (base > 145)
                & (base < 405)
                & (q[:, 1] > 0.12)
                & (y[:, 1] > 0.12)
            )
            if transport is not None:
                ca, aa = transport.adjust(plain, v, c, a, dialogue, style)
                gen = track(net.voc, render(net, ca, aa, j + 731, len(m)), len(q))
                known &= (gen > 145) & (gen < 405)
            else:
                gen = base
            if not np.any(known):
                raise ValueError("no comparable voiced frames")
            phase = progress(plain, v, len(q))
            n = known.sum()
            dataset.append(
                np.column_stack(
                    [
                        4 * np.log(target[known] / 245),
                        4 * np.log(base[known] / 245),
                        q[known, 0],
                        np.full(n, STYLES.index(style)),
                        phase[known],
                        np.full(n, j),
                        4 * np.log(gen[known] / 245),
                    ]
                )
            )
            if step % 16 == 0:
                print(part, step, len(rows), flush=True)
        record = np.concatenate(dataset)
        if part == "train":
            curves = fit(record)
            transport = Expression(source, curves)
            args.out.parent.mkdir(exist_ok=True, parents=True)
            np.savez(args.out, source=source, version=VERSION, curves=curves)
            results[part] = {
                "rows": len(rows),
                "frames": len(record),
                "distribution": {
                    key: int((record[:, 3] == k).sum()) for k, key in enumerate(STYLES)
                },
            }
        else:
            results[part] = paired(record)
    report = {
        "source": source,
        "digest": digest(args.out),
        "version": VERSION,
        "size": args.out.stat().st_size,
        "parameters": int(transport.curves.size),
        "reference": digest(args.reference),
        "profiles": {
            name: digest(args.models / f"voice_{name}.npz")
            for name in ("profile", "dialogue")
        },
        "method": "Paired, oracle durations. Same four-step generator, seed and Vocos. Equal weight per utterance. Co-voiced samples only. Direct, generated and adapted F0 in (145,405) Hz. Dev split used for selecting the method, test split untouched during fitting. This probe omits new boundary timing and intent mixing so that direct and synthetic clocks match.",
        **results,
    }
    args.report.parent.mkdir(exist_ok=True, parents=True)
    args.report.write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf8"
    )
    print(json.dumps(report, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=BASE)
    parser.add_argument("--source", type=Path, default=ROOT)
    parser.add_argument("--reference", type=Path, default=ROOT / "cl15/report.json")
    parser.add_argument("--models", type=Path, default=Path("models"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
