"""Compare level and sentence prosody in independent streamed Russian turns."""

from __future__ import annotations

import argparse
import hashlib
import json
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import numpy as np
import soundfile as sf

from bench import voice_turn as turn
from bench.voice_cadence import compare
from bench.voice_challenge import verified_count
from bench.voice_clock import ROOT, digest
from bench.voice_continuity import levels, mono, pauses, pitch_summary, pitch_track
from bench.voice_endings import signature
from bench.voice_groups import assess, category, interval
from bench.voice_links import save
from bench.voice_noise import Judge
from bench.voice_pacing import play
from bench.voice_turn_board import SIGNATURE, board
from bench.voice_turn_fit import HOP, near_silence
from shira import mel_links, mel_stream
from shira.mel_emphasis import SOURCE
from shira.mel_sampler import DesktopVoice

MODES = ("stock", "level", "turn")
PAIRS = (("stock", "level"), ("level", "turn"), ("stock", "turn"))


def eligible(cfg):
    return (
        cfg.get("tint") is not None
        and cfg.get("connected")
        and cfg.get("clusters") is not None
        and cfg["clusters"].source == SOURCE
        and not any(
            cfg.get(k)
            for k in (
                "explicit",
                "marked",
                "pacing",
                "final_clock",
                "cadence",
                "cue",
                "packet",
                "breaths",
            )
        )
    )


@contextmanager
def probe(voice, mode, marks):
    """The gain is a single scalar per call. It never follows words or buffers."""
    active = mode == "turn"
    gain = 1.0 if mode == "stock" else 10 ** (turn.GAIN_DB / 20)
    synth = voice.synth
    condition = synth._condition
    stretch = mel_stream.stretch
    letters = mel_stream.letters
    context = {}
    level = []
    offset = 0

    def note(t, *args):
        answer = letters(t, *args)
        context.update(plain=t.replace("+", ""), h=answer[1])
        return answer

    def span(d):
        t = context["plain"]
        cfg = synth.settings
        selected = tuple(turn.regions(t, following=cfg.get("following")))
        use = active and eligible(cfg) and bool(selected)
        if use:
            changed = turn.on_clock(t, d, selected, cfg["rate"])
            if changed is not d:
                synth._noise_order = mel_links.noise_order(d, changed)
                d[:] = changed
        context.update(d=d, selected=selected, use=use)
        return stretch(d)

    def traced(t, s, stop):
        nonlocal offset
        cfg = synth.settings
        if not level:
            level.append(cfg["gain"])
        cfg["gain"] = level[0] * gain
        answer = condition(t, s, stop)
        if answer is None:
            return answer
        n, c, z, *rest = answer
        d = context["d"]
        if context["use"]:
            if rest:
                raise ValueError("unexpected secondary timeline")
            n = int(d.sum())
            c, z = turn.adjust(
                voice.dialogue,
                context["plain"],
                context["h"],
                d,
                c,
                z,
                context["selected"],
            )
            answer = (n, c, z)
        if len(answer) == 3:
            edge = offset + np.r_[0, np.cumsum(d)]
            for r in context["selected"]:
                right = edge[r.right + 1 if r.final else r.right + 2]
                marks.append((float(edge[r.right]), float(right), r.final))
        offset += mel_stream.mel_pacing.frame_count(answer) - 1
        return answer

    with (
        patch.object(mel_stream, "letters", note),
        patch.object(mel_stream, "stretch", span),
        patch.object(synth, "_condition", traced),
    ):
        yield


def observations(y, marks):
    pcm = mono(y.astype("f") / 32768, 24000)
    e, threshold = levels(pcm)
    track = pitch_track(pcm, threshold)
    voiced = track[np.isfinite(track)]
    gaps = pauses(e, threshold)
    summary = pitch_summary(track)
    quiet = []
    for left, right, cross in marks:
        a = left * HOP
        b = right * HOP + (55 if cross else 0)
        quiet.append(near_silence(e, threshold, 0.5 * (a + b), a - 225, b + 225))
    return {
        "gaps": quiet,
        "longest": gaps["longest_ms"],
        "fraction": gaps["gap_fraction"],
        "rms90": float(np.percentile(e, 90)),
        "peak": float(20 * np.log10(max(np.max(np.abs(pcm)), 1e-8))),
        "high_pitch": float(100 * np.mean(voiced > 365)) if len(voiced) else None,
        "median_pitch": summary["median_hz"],
        "range": summary["range_st"],
        "jumps": summary["steps_over_4st"],
    }


def stats(a, b):
    pairs = {}
    for k in (
        "rms90",
        "peak",
        "high_pitch",
        "median_pitch",
        "range",
        "jumps",
        "longest",
        "fraction",
    ):
        body = np.array(
            [
                (x[k], y[k])
                for x, y in zip(a, b, strict=True)
                if x[k] is not None and y[k] is not None
            ]
        )
        if len(body):
            pairs[k] = interval(body[:, 0], body[:, 1])
    ga, gb = ([v for x in rows for v in x["gaps"]] for rows in (a, b))
    if len(ga) != len(gb):
        raise ValueError("unmatched boundaries")
    pairs["boundaries"] = len(ga)
    if ga:
        pairs["joined_ms"] = interval(ga, gb)
        pairs["median_ms"] = [float(np.median(x)) for x in (ga, gb)]
        pairs["below_180"] = [int(np.sum(np.asarray(x) < 180)) for x in (ga, gb)]
        pairs["above_650"] = [int(np.sum(np.asarray(x) > 650)) for x in (ga, gb)]
        pairs["within_370_533"] = [
            int(np.sum((np.asarray(x) >= 370) & (np.asarray(x) <= 533)))
            for x in (ga, gb)
        ]
    return pairs


def report(data):
    records = data["records"]
    prompts = list(board())
    checks = {}
    for l, r in PAIRS:
        leg = compare(records, l, r)
        rows = records[l], records[r]
        leg["timing"] = stats(*rows)
        leg["groups"] = {}
        for name in sorted({g for g, *_ in prompts}):
            arms = [
                [z[i] for i, (g, *_) in enumerate(prompts) if name == g] for z in rows
            ]
            group = category(*arms)
            group.update(stats(*arms))
            if l == "level" and name == "other" and group["changed"]:
                raise ValueError("control changed while gain matched")
            leg["groups"][name] = group
        checks[f"{l}_to_{r}"] = leg
    return {**data["header"], "checks": checks}


def run(a):
    prompts = list(board())
    if signature(prompts) != SIGNATURE:
        raise ValueError("modified audit board")
    checked = verified_count(
        [(style, t) for _, style, t, _ in prompts], ROOT, ROOT / "cl15/report.json"
    )
    voice = DesktopVoice(a.base, threads=1)
    if voice.identity != SOURCE or not voice.boundaries or not voice.tint:
        raise ValueError("missing active cl15")
    voice.fast_cpu = False
    list(voice.stream("Сегодня уже светло. Пойдём?"))
    judge = Judge(a.asr)
    a.work.mkdir(exist_ok=True, parents=True)
    header = {
        "signature": SIGNATURE,
        "source": SOURCE,
        "examples_checked": checked,
        "boundaries": digest(a.base / "voice_boundaries.npz"),
        "tint": digest(a.base / "voice_tint.npz"),
        "recognition": digest(a.asr / "tone.onnx"),
        "speaker_space": digest(Path("data/raw/camp.onnx")),
        "gain_db": turn.GAIN_DB,
        "modes": list(MODES),
        "views_ms": [0, 220],
        "columns": ["first", "second", "difference", "lower_95", "upper_95"],
        "scope": "Stock profile, identical voice with one overall level adjustment, then the same level with pause and contour changes. Word scores paired by utterance. Gap metrics paired by punctuation. Local one-thread cl15, no reference audio during synthesis.",
    }
    path = a.work / "scores.json"
    records = {k: [] for k in MODES}
    if a.resume:
        data = json.loads(path.read_text(encoding="utf8"))
        if data["header"] != header or any(
            len(rows) < a.resume for rows in data["records"].values()
        ):
            raise ValueError("checkpoint mismatch")
        records = {k: v[: a.resume] for k, v in data["records"].items()}
    data = {"header": header, "records": records}
    for i, (group, style, t, rate) in enumerate(prompts):
        if i < a.resume:
            continue
        cache = {}
        k = i % len(MODES)
        for mode in MODES[k:] + MODES[:k]:
            marks = []
            with probe(voice, mode, marks):
                y, info = play(voice, style, t, rate)
            if hashlib.sha256(y.tobytes()).hexdigest() != info["hash"]:
                raise ValueError("receipt mismatch")
            if info["hash"] not in cache:
                result = assess(judge, group, t, y)
                result.update(observations(y, marks), boundary=None)
                cache[info["hash"]] = result
                if a.audio and mode != "stock":
                    sf.write(
                        a.work / (info["hash"] + ".wav"), y, 24000, subtype="PCM_16"
                    )
            info.update(cache[info["hash"]])
            records[mode].append(info)
        if (i + 1) % 4 == 0:
            print("Scored", i + 1, group, flush=True)
            save(path, data)
    save(a.out, report(data))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", type=Path, default=Path(".local/models"))
    p.add_argument("--asr", type=Path, default=Path(".local/models"))
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--out", type=Path, default=Path("reports/voice_turn_eval.json"))
    p.add_argument("--audio", action="store_true")
    p.add_argument("--resume", type=int, default=0)
    run(p.parse_args())


if __name__ == "__main__":
    main()
