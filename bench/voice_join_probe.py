"""Measure continuity across Russian commas without changing the production voice.

The two treatments keep the complete denoising clock. Vocos may skip near-silent
frames in a predicted comma. B rereads the same characters without the comma to
estimate a second local context, C uses only the original encoder. Neither path
reads or concatenates pre-recorded speech.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import defaultdict
from contextlib import contextmanager, nullcontext
from pathlib import Path
from unittest.mock import patch

import numpy as np
from scipy.io.wavfile import write

from bench.voice_challenge import score, verified_count
from bench.voice_clock import ROOT
from bench.voice_continuity import mono
from bench.voice_flow_probe import voice
from bench.voice_links import save
from bench.voice_noise import Judge
from bench.voice_phrase_metrics import average, board, liveclock, portions
from bench.voice_prosody_eval import ROWS, deltas, means
from shira import mel_contact as mc
from shira import mel_stream as ms
from shira import mel_turn
from shira.mel import letters
from shira.mel_cadence import confidence
from shira.mel_emphasis import SOURCE
from shira.mel_links import F as SCALE
from shira.mel_links import curve, project
from shira.pronounce import SYMBOLS

MODES = {"A": (0.0, 0.0), "B": (0.34, 0.89), "C": (0.0, 0.86)}
CHARS = {v: k for k, v in SYMBOLS.items()}


def cuts(plain):
    """Exclude very short openers, encoded separately on the expressive path."""
    return [
        m.end() - 2
        for m in re.finditer("[а-яё]{2,}, (?=[а-яё])", plain)
        if m.end() >= 6
    ]


def auxiliary(raw, style, ids, features, amount):
    """Transfer local context but never replace punctuation duration or stress."""
    text = "".join(CHARS[int(i) % 40] for i in ids[0])
    marks = cuts(text)
    if not marks or amount == 0.0:
        return None
    keep = np.ones(len(text), bool)
    keep[marks] = False
    select = np.cumsum(keep, dtype="i") - 1
    spelling = "".join(
        ("+" if k >= 40 else "") + u
        for k, u in zip(ids[0, keep], np.array(list(text))[keep], strict=True)
    )
    other, hints = letters(spelling)
    if not np.array_equal(ids[0, keep], other):
        raise ValueError("stress changed during alternate reading")
    y, _ = raw(None, {"ids": other[None], "hints": hints[None], "style": style})
    grid = np.arange(len(text))
    w = np.zeros(len(text), "f")
    for j in marks:
        before = np.exp(-0.5 * ((grid - (j - 1)) / 3.5) ** 2)
        after = np.exp(-0.5 * ((grid - (j + 2)) / 3.8) ** 2)
        w = np.maximum(
            w, np.where(grid < j, before, np.where(grid > j + 1, after, 0.0))
        )
    w[~keep] = 0.0
    return (y[:, select] - features) * (amount * w.astype("f"))[None, :, None]


def contact(plain, spans, q, factor):
    """Estimate the pitch reset on two neighbouring groups of voiced frames."""
    v = confidence(q)
    f = curve(q[:, 0] * SCALE, v, 4)
    shift = np.zeros(len(q), "f")
    gain = np.zeros(len(q), "f")
    frame = np.arange(len(q))
    centre = np.r_[0, spans.cumsum()]
    at = frame * 2 + 0.5
    for i in cuts(plain):
        left, right = centre[i], centre[i + 2]
        a = np.flatnonzero((v > 0.48) & (at <= left + 3) & (at >= left - 24))[-7:]
        b = np.flatnonzero((v > 0.48) & (at >= right - 3) & (at <= right + 24))[:7]
        if len(a) < 3 or len(b) < 3:
            continue
        rise = np.median(f[b]) - np.median(f[a])
        border = 0.5 * (a[-1] + b[0])
        wl = np.exp(-0.5 * ((frame - a[-1] + 1.4) / 6.8) ** 2) * (frame <= border)
        wr = np.exp(-0.5 * ((frame - b[0] - 1.6) / 7.5) ** 2) * (frame > border)
        want = np.clip((rise - 0.40) * 0.85, -1.42, 3.56)
        shift += (0.58 * wl - 0.42 * wr) * want
        gain += 0.78 * wl + 0.15 * wr
    weight = np.clip((v - 0.17) * 1.5, 0.0, 1.0)
    return (curve(shift, v, 2) * weight * factor).astype("f"), (
        weight * gain * factor
    ).astype("f")


def prune(plain, spans, prior, rests):
    """At most nine frames per gap, keeping both sides of its quietest run."""
    idx = np.r_[0, spans.cumsum()]
    n = idx[-1]
    mel = prior.reshape(-1, 100)[:n]
    levels = 10.0 * np.log10(np.exp(np.clip(4.0 * mel, -42, 20)).sum(1))
    levels -= np.percentile(levels, 90)
    rows = np.ones(n, bool)
    for j in cuts(plain):
        a, b = idx[j : j + 3 : 2]
        count = int(b - a)
        if count < 10:
            continue
        want = min(9, max(0, round((count - 8.0) * 0.76)))
        silent = levels[a:b] < -34.0
        silent[0] = silent[-1] = False
        changes = np.diff(silent.astype("i"))
        left = np.flatnonzero(changes > 0) + 1
        if not len(left):
            continue
        right = np.flatnonzero(changes < 0) + 1
        k = np.argmax(right - left)
        u, v = int(left[k]), int(right[k])
        size = min(want, v - u - 2)
        if size < 3:
            continue
        first = a + u + (v - u - size) // 2
        rows[first : first + size] = False
    if rows.all():
        return None, rests
    select = np.flatnonzero(rows)
    adjusted = tuple(
        mel_turn.Rest(int(np.searchsorted(select, r.frame)), r.frames) for r in rests
    )
    return select, adjusted


@contextmanager
def treatment(v, encode, guide):
    """Instrumentation for the single-threaded benchmark only."""
    engine = v.synth
    state = {}
    run = engine.enc.run
    prior = engine.prior.run
    cond = engine._condition
    labels = ms.letters
    clock = ms.stretch

    def features(out, inputs, *args, **kwargs):
        x, d = run(out, inputs, *args, **kwargs)
        if "move" not in state and encode:
            state["move"] = auxiliary(run, inputs["style"], inputs["ids"], x, encode)
        return x, d

    def mel(out, inputs, *args, **kwargs):
        move = state.get("move")
        if move is not None and inputs.get("features", np.empty(0)).shape == move.shape:
            inputs = dict(inputs, features=inputs["features"] + move)
        return prior(out, inputs, *args, **kwargs)

    def letter(t, *args, **kwargs):
        state.setdefault("text", t.replace("+", ""))
        return labels(t, *args, **kwargs)

    def stretch(d, *args, **kwargs):
        state["d"] = d
        return clock(d, *args, **kwargs)

    def read(text, style, stop):
        state.clear()
        out = cond(text, style, stop)
        if out is None or "d" not in state or "text" not in state:
            return out
        n, c, p, *tail = out
        t, d = state["text"], state["d"]
        if len(t) != len(d) or n != d.sum():
            return out
        q = v.dialogue.estimate(c)
        if not tail:
            rows, engine._rests = prune(t, d, p, engine._rests)
            if rows is not None:
                tail = [None, None, rows]
        shift, power = contact(t, d, q, guide)
        shift = np.clip(shift, -1.62, 1.62)
        if np.any(shift):
            c, p = project(v.dialogue, q, shift, power, c, p, limit=1.09)
        return n, c, p, *tail

    with (
        patch.object(engine, "_condition", read),
        patch.object(ms, "letters", letter),
        patch.object(ms, "stretch", stretch),
        patch.object(mc, "stretch", stretch),
        patch.object(engine.enc, "run", features),
        patch.object(engine.prior, "run", mel),
    ):
        yield


def summary(records, verified, quality, timing):
    groups = {}
    for tag in MODES:
        rows = sorted([r for r in records if r["tag"] == tag], key=lambda r: r["key"])
        if [(r["key"], r["s"]) for r in rows] != sorted(
            (k, s) for k, s, _ in ROWS
        ) or sorted(e["key"] for e in quality[tag]) != [r["key"] for r in rows]:
            raise ValueError("incomplete spoken result")
        if len(timing[tag]) < len(ROWS):
            raise ValueError("missing acoustic timing")
        groups[tag] = rows
    if len(records) != len(ROWS) * len(MODES):
        raise ValueError("unexpected rows")
    return {
        "source": SOURCE,
        "prompts_sha256": hashlib.sha256(
            json.dumps(ROWS, ensure_ascii=False).encode()
        ).hexdigest(),
        "training_rows_examined": verified,
        "controls": MODES,
        "arms": {tag: means(rows) for tag, rows in groups.items()},
        "paired": {
            tag: deltas(groups["A"], rows) for tag, rows in groups.items() if tag != "A"
        },
        "stability": {
            tag: hashlib.sha256("".join(r["hash"] for r in rows).encode()).hexdigest()
            for tag, rows in groups.items()
        },
        "register": average(quality, timing),
    }


def run(args):
    n = verified_count(
        [(s, t) for _, s, t in ROWS], args.source, args.source / "cl15/report.json"
    )
    v = voice(args.base)
    judge = Judge(args.base)
    args.work.mkdir(parents=True, exist_ok=True)
    records = []
    quality = defaultdict(list)
    timing = defaultdict(list)
    for i, (key, style, text) in enumerate(ROWS):
        for tag, control in MODES.items():
            with treatment(v, *control) if tag != "A" else nullcontext():
                pcm, info, parts = liveclock(v, (key, style, text, 1.0, {}))
            if i < args.listen:
                write(args.work / f"{key}-{tag}.wav", 24000, pcm.astype("<i2"))
            x = pcm.astype("f") / 32768.0
            metrics = score(judge, text, x)
            quality[tag].append({"key": key, **portions(x)})
            for t, clock, a, b in parts:
                timing[tag].append(board(t, clock, mono(x[a:b], 24000)))
            records.append({"key": key, "s": style, "tag": tag, **info, **metrics})
        print(i + 1, key, flush=True)
    save(args.work / "details.json", records)
    save(args.work / "quality.json", quality)
    save(args.work / "timing.json", timing)
    return summary(records, n, quality, timing)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ROOT)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--listen", type=int, default=0)
    args = parser.parse_args()
    result = run(args)
    save(args.work / "audit.json", result)
    for tag, group in result["arms"].items():
        print(tag, group["errors"], group["means"]["timbre"])


if __name__ == "__main__":
    main()
