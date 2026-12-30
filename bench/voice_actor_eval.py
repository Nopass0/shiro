"""A/B/C check of the cl15 voice actor head, with shared public challenge text.

A uses the shipping path. B modifies the final encoder condition and adjusts
long inter-sentence rests. C adds bounded register correction and relative
contour resets on the same acoustic clock. Never write private reference PCM.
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

from bench.voice_actor import VERSION, Actor
from bench.voice_challenge import score, verified_count
from bench.voice_clock import ROOT, digest
from bench.voice_continuity import mono
from bench.voice_flow_probe import voice
from bench.voice_links import save
from bench.voice_noise import Judge
from bench.voice_phrase_metrics import average, board, liveclock, portions
from bench.voice_prosody_eval import ROWS, deltas, means
from shira import mel_stream as ms
from shira import mel_turn
from shira.mel_cadence import confidence
from shira.mel_emphasis import SOURCE
from shira.mel_links import F as SCALE
from shira.mel_links import curve, project, ramp
from shira.pronounce import SYMBOLS

MODES = {"A": (0.0, 0.0, False), "B": (0.85, 0.0, True), "C": (0.82, 1.56, True)}
CHARS = {v: k for k, v in SYMBOLS.items()}


def vary_rests(t, d, rests, s):
    left = 0
    out = []
    u = np.r_[0, d.cumsum()]
    for r in rests:
        j = int(np.searchsorted(u, r.frame) - 1)
        if t[j] == " ":
            j -= 1
        if t[j] not in ".!?":
            out.append(r)
            continue
        first = t[left:j]
        n = int(d[j : j + 2].sum())
        if len(first.split()) <= 2 and t[j] == "!":
            want = 22 + round(0.23 * (n - 12))
        elif s in ("calm", "serious"):
            want = 28 + round(0.30 * (n - 16))
        else:
            want = 26 + round(0.25 * (n - 16))
        want = max(n, want)
        take = min(want - n, r.frames)
        if take >= 3:
            out.append(mel_turn.Rest(r.frame, take))
        left = j + 2
    return tuple(out)


def restore(t, h, d, q, s, amount):
    v = confidence(q)
    x = q[:, 0] * SCALE
    f = curve(x, v, 4)
    centre = np.r_[0, d.cumsum()]
    step = 2 * np.arange(len(x)) + 0.5
    move = np.zeros(len(x), "f")
    power = np.zeros(len(x), "f")
    if len(v) < 7 or sum(v > 0.55) < 6:
        return move, power
    median = np.median(f[v > 0.55])
    bright = s in ("joy", "playful", "surprised", "curious")
    # At the following syllable reset pitch over 140-340 ms without
    # pulling unvoiced closures or inter-word gaps towards a stable note.
    for m in re.finditer("[!?,.](?= )", t):
        k = m.start()
        mark = m[0]
        left = step - centre[k]
        right = step - centre[k + 2]
        il = np.flatnonzero((v > 0.44) & (left <= 3) & (left >= -34))[-9:]
        ir = np.flatnonzero((v > 0.44) & (right >= -2) & (right <= 33))[:9]
        if len(il) < 3 or len(ir) < 3:
            continue
        a = il[-1]
        b = ir[0]
        reset = np.median(f[ir]) - np.median(f[il])
        noun = max(t.rfind(z, 0, k) for z in ".?!") + 1
        short = len(t[noun:k].split()) <= 2
        if mark == ",":
            target = 1.45 if bright else 1.12
        elif mark == "?":
            target = 1.65
        elif mark == "!" and short:
            target = 3.3
        else:
            target = 4.3 if bright else 3.78
        carry = np.clip((target - reset) * 0.72, -2.0, 3.30)
        if mark == ",":
            carry *= 0.85
        warm = 0.43 if mark != "," else 0.51
        tc = np.arange(len(v))
        proto = np.exp(-0.5 * ((tc - a + 1.25) / 5.8) ** 2) * (tc <= (a + b) * 0.5)
        follow = np.exp(-0.5 * ((tc - b - 1.5) / 8.4) ** 2) * (tc > (a + b) * 0.5)
        move += (-warm * proto + (1 - warm) * follow) * carry
        power += 0.34 * proto + 0.26 * follow
    for m in re.finditer("[а-яё]+", t):
        a, b = m.span()
        mark = t[b] if b < len(t) else "."
        active = np.flatnonzero(h[a:b, 1]) + a
        if not len(active):
            continue
        accents = np.flatnonzero(h[a:b, 2]) + a
        k = accents[-1] if len(accents) else active[-1]
        l, r = centre[a], centre[b]
        tail = (step - l >= -2) & (step - r <= 4)
        phone = (step - centre[k]) - 0.5 * d[k]
        # A question should complete a short raised last vowel.
        if mark == "?":
            lift = np.exp(-0.5 * ((phone - 1.1) / 8.5) ** 2)
            j = np.flatnonzero(tail & (v > 0.45))
            if len(j) > 3:
                depth = np.percentile(f[j], 20)
                target = np.clip((median - depth - 3.20) * 0.52, 0.0, 1.40)
                move += (0.55 + target) * lift
                power += 0.68 * lift + 0.44 * ramp((step - r + 17) / 11) * tail
            continue
        if len(active) < 2 or r - l < 17 or mark in ".!":
            continue
        u = np.flatnonzero(tail & (v > 0.48) & (step >= l) & (step <= r))
        if len(u) < 6:
            continue
        drop = np.median(f[u[:3]]) - np.median(f[u[-3:]])
        shift = np.clip((drop - 1.22) * 0.28, -0.33, 1.42)
        start = (u[0] - 0.5) * 2.0
        end = (u[-1] + 1.0) * 2.0
        alpha = ramp((step - start + 4.0) / (end - start + 8.0)) - 0.46
        blur = ramp((step - start + 12) / 12) * ramp((end - step + 10) / 10)
        move += shift * alpha * blur
    w = np.clip((v - 0.05) * 1.30, 0.0, 1.0)
    shift = np.clip(curve(move, v, 3) * amount, -1.87, 2.25)
    shift = np.clip(
        shift, np.minimum(-0.28, median - 7.6 - f), np.maximum(0.30, median + 7.6 - f)
    )
    return (shift * w).astype("f"), (power * w * amount).astype("f")


def steady(t, h, d, q, s, amount):
    # Pitch change guided by the same retained clock as the unaltered encoder.
    voice = confidence(q)
    weight = np.clip((voice - 0.02) * 1.31, 0.0, 1.0)
    f = curve(q[:, 0] * SCALE, voice, 4)
    approved = voice > 0.56
    if approved.sum() < 8:
        return np.zeros_like(f), np.zeros_like(f)
    _, centre, _ = np.percentile(f[approved], [15, 50, 85])
    actual = weight.cumsum()
    tail = weight.sum() - actual
    glow = s in ("joy", "playful", "curious", "surprised")
    demand = np.clip((approved.sum() - 8) / 16.0, 0.0, 1.0)
    ell = np.zeros_like(f)
    if amount >= 1.0:
        strength = amount - 1.0
        g = 0.48 + 0.52 * strength
        move, ell = restore(t, h, d, q, s, 0.83)
    else:
        g = 0.48
        move = np.zeros_like(f)
    body = t[-1] if t else "."
    base = np.clip(centre * 0.63, -1.5, 1.3)
    if s in ("calm", "serious", "focused", "sad"):
        base = min(base, -0.48 if s in ("serious", "sad") else 0.0)
    pos = (actual / weight.sum()).clip(0.0, 1.0)
    cap = min(16.0, weight.sum() * 0.21)
    for x, event in ((actual, "initial"), (tail, "final")):
        mask = approved & (x <= cap)
        if mask.sum() < 3:
            continue
        a = np.median(f[mask])
        change = 0.0
        if event == "initial":
            target = base + (0.98 if glow else 0.70)
            change = np.clip((target - a) * 0.76, -2.22, 0.58)
            if t.startswith(("ой", "ух", "ах", "ну", "ура", "привет")):
                change *= 0.46
        else:
            if body == "?":
                target = base - 0.36
            elif body == "!":
                target = base - 0.80
            else:
                target = base - 1.92
            change = np.clip((target - a) * 0.72, -0.64, 2.5)
            ell += 0.50 * (x <= cap) * weight
        influence = np.exp(-0.5 * (np.maximum(x - cap * 0.32, 0.0) / (cap * 0.96)) ** 2)
        move += change * influence * weight * g
    first = approved & (pos < 0.38)
    last = approved & (pos > 0.62)
    if first.sum() >= 3 and last.sum() >= 3:
        fall = np.median(f[first]) - np.median(f[last])
        need = np.clip((fall - 0.65) * 0.25, -0.44, 0.72)
        move += need * weight * (pos * 2.0 - 1.0)
    move = np.clip(move, -2.52, 2.54) * demand
    return move.astype("f"), ell.astype("f")


def adaptive(t, s):
    if s in ("annoyed", "sad"):
        return 0.0
    if s in ("joy", "playful", "surprised", "curious"):
        k = 0.93
    elif s in ("focused", "serious"):
        k = 0.36
    elif s == "calm":
        k = 0.70
    else:
        k = 0.72
    return float(np.clip((len(t) - 7) / 16.0, 0.0, 1.0)) * k


@contextmanager
def revised(v, profile, t, s, mix, reset, short):
    """Apply encoder and phrase adjustments only to the current benchmark item."""
    enc = v.synth.enc
    prior = v.synth.prior
    cond = v.synth._condition
    run = enc.run
    predict = prior.run
    let = ms.letters
    expand = ms.stretch
    amount = mix * adaptive(t, s)
    memo = {}

    def labels(text, *a, **kw):
        z = let(text, *a, **kw)
        memo.update(t=text.replace("+", ""), h=z[1])
        return z

    def width(d, *a, **kw):
        memo.update(d=d)
        return expand(d, *a, **kw)

    def text(out, inputs, *args, **kw):
        x, d = run(out, inputs, *args, **kw)
        if amount and "move" not in memo:
            plain = "".join(CHARS[int(i) % 40] for i in inputs["ids"][0])
            memo["move"] = profile.predict(
                plain, inputs["ids"], inputs["hints"], inputs["style"], x, run, amount
            )
        return x, d

    def frame(out, inputs, *args, **kw):
        if (
            "move" in memo
            and "features" in inputs
            and memo["move"].shape == inputs["features"].shape
        ):
            inputs = dict(inputs, features=inputs["features"] + memo["move"])
        return predict(out, inputs, *args, **kw)

    def call(text, style, stop):
        memo.clear()
        out = cond(text, style, stop)
        if out is None or "t" not in memo or "d" not in memo:
            return out
        n, c, p, *r = out
        u = memo["t"]
        h = memo["h"]
        d = memo["d"]
        if d.sum() != n or len(d) != len(u):
            return out
        if short and v.synth._rests:
            v.synth._rests = vary_rests(u, d, v.synth._rests, style)
        if reset:
            q = v.dialogue.estimate(c)
            move, power = steady(u, h, d, q, style, reset)
            c, p = project(v.dialogue, q, move, power, c, p, limit=1.22)
        return n, c, p, *r

    with (
        patch.object(v.synth, "_condition", call),
        patch.object(ms, "letters", labels),
        patch.object(ms, "stretch", width),
        patch.object(enc, "run", text),
        patch.object(prior, "run", frame),
    ):
        yield


def summary(records, profile, verified, quality, timing):
    expected = {(k, s, tag) for k, s, _ in ROWS for tag in MODES}
    if {(r["key"], r["s"], r["tag"]) for r in records} != expected or len(
        records
    ) != len(expected):
        raise ValueError("incomplete actor test")
    groups = {
        tag: sorted([r for r in records if r["tag"] == tag], key=lambda r: r["key"])
        for tag in MODES
    }
    for tag in MODES:
        if sorted(e["key"] for e in quality[tag]) != [e["key"] for e in groups[tag]]:
            raise ValueError("unmatched voiced intervals")
        if len(timing[tag]) < len(ROWS):
            raise ValueError("missing phrase timing")
    return {
        "version": VERSION,
        "source": SOURCE,
        "profile": digest(profile),
        "prompts_sha256": hashlib.sha256(
            json.dumps(ROWS, ensure_ascii=False).encode()
        ).hexdigest(),
        "checked_training_rows": verified,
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
    profile = Actor.load(args.profile, v.identity)
    if not profile:
        raise ValueError("missing cl15 actor profile")
    judge = Judge(args.base)
    args.work.mkdir(parents=True, exist_ok=True)
    records = []
    quality = defaultdict(list)
    timing = defaultdict(list)
    for i, (key, style, text) in enumerate(ROWS):
        for tag, control in MODES.items():
            setup = (
                revised(v, profile, text, style, *control)
                if tag != "A"
                else nullcontext()
            )
            with setup:
                pcm, info, parts = liveclock(v, (key, style, text, 1.0, {}))
            if i < args.listen:
                write(args.work / f"{key}-{tag}.wav", 24000, pcm.astype("<i2"))
            mono24 = pcm.astype("f") / 32768.0
            metrics = score(judge, text, mono24)
            quality[tag].append({"key": key, **portions(mono24)})
            for t, clock, a, b in parts:
                timing[tag].append(board(t, clock, mono(mono24[a:b], 24000)))
            records.append({"key": key, "s": style, "tag": tag, **info, **metrics})
        print(i + 1, key, flush=True)
    save(args.work / "details.json", records)
    save(args.work / "quality.json", quality)
    save(args.work / "timing.json", timing)
    return summary(records, args.profile, n, quality, timing)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ROOT)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--profile", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--listen", type=int, default=0)
    args = parser.parse_args()
    result = run(args)
    save(args.work / "audit.json", result)
    for tag, summary_row in result["arms"].items():
        print(tag, summary_row)


if __name__ == "__main__":
    main()
