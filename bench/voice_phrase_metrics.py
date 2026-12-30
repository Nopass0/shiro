"""Measure spoken register, natural pauses and local cadence on a grapheme clock.

The sample clock includes insertions made after the vocoder. The grapheme
clock cannot prove phone-level alignment or intelligibility. All durations
here describe intervals of the actual rendered signal.
"""

import re
from collections import defaultdict
from unittest.mock import patch

import numpy as np
from scipy.ndimage import gaussian_filter1d as smooth

from bench.voice_continuity import levels, pitch_track, runs
from bench.voice_quality import EPS, _db, _level, _mono, _tracks
from bench.voice_turn_fit import HOP, near_silence
from bench.voice_turn_live import render
from shira import mel_contact as mc
from shira import mel_stream as ms
from shira import mel_turn

VOW = "аеёиоуыэюя"
PART = {
    "и",
    "или",
    "а",
    "у",
    "к",
    "в",
    "для",
    "за",
    "над",
    "с",
    "во",
    "на",
    "о",
    "об",
    "по",
    "не",
    "от",
    "до",
    "из",
    "под",
    "про",
    "что",
    "но",
    "если",
    "же",
    "бы",
    "со",
    "при",
    "перед",
}


def pitch(x):
    e, t = levels(x)
    p = pitch_track(x, t)
    if len(p) == 0:
        return e, t, p, p
    good = (p > 112.0) & (p < 464.0)
    w = smooth(good * 1.0, 3.7)
    if not np.any(good):
        return e, t, np.zeros_like(w), np.zeros_like(w)
    u = 12 * np.log2(np.where(good, p, 245.0) / 245.0)
    u = smooth(u, 3.7) / np.maximum(0.12, w)
    return e, t, u, w


def board(t, clk, x):
    """Summarize an aligned mono 16 kHz waveform against a clock in ms."""
    if len(clk) != len(t) + 1 or np.any(np.diff(clk) < 0):
        raise ValueError("unaligned graphemes")
    if len(x) < 640:
        return {}
    e, thr, y, w = pitch(x)
    g = w > 0.36
    if not g.any():
        return {}
    q = defaultdict(list)

    def stats(k, v):
        if np.isscalar(v) and np.isfinite(v):
            q[k].append(float(v))

    centre = np.median(y[g])
    stats("f0", 245.0 * 2.0 ** (centre / 12.0))
    stats("range", np.diff(np.percentile(y[g], [10, 90]))[0])
    intervals = runs(e < thr)
    if len(intervals):
        j = np.array(
            [b - a for a, b in intervals if a > 0 and b < len(e) and b - a >= 4]
        )
        stats("total_gap", 100 * j.sum() / len(e))
        stats("max_gap", 10 * j.max(initial=0))
        stats("active_rate", 100 * sum(c in VOW for c in t) / max(10, len(e) - j.sum()))
    stats("rate", 100 * sum(c in VOW for c in t) / len(e))
    for span in [8, 17, 36, 68]:
        mask = g[span:] & g[:-span]
        step = (y[span:] - y[:-span])[mask]
        if len(step) > 6:
            stats("p50_" + str(span), np.median(abs(step)))
            stats("p90_" + str(span), np.percentile(abs(step), 90))
    z0 = 20 + 10 * np.arange(len(w))
    z1 = 5 + 10 * np.arange(len(e))
    entries = list(re.finditer("[а-яё]+", t))
    for i, m in enumerate(entries):
        a, b = m.span()
        curr = t[a:b]
        syll = sum(ch in VOW for ch in curr)
        if syll >= 2 and clk[b] - clk[a] >= 180:
            ix = (z0 >= clk[a]) & (z0 < clk[b]) & g
            if ix.sum() > 5:
                p = y[ix]
                stats("word_span", np.percentile(p, 90) - np.percentile(p, 10))
                stats("word_tilt", np.mean(p[-3:]) - np.mean(p[:3]))
                stats(
                    "word_bend",
                    np.percentile(p, 90) - 0.5 * (np.mean(p[-3:]) + np.mean(p[:3])),
                )
                stats("word_speed", 1000 * syll / (clk[b] - clk[a]))
        if i + 1 == len(entries):
            continue
        j, k = entries[i + 1].span()
        if j <= b:
            continue
        nxt = t[j:k]
        cls = (
            "period"
            if t[b] in ".!?"
            else "comma"
            if t[b] in ",;:"
            else "function"
            if curr in PART or nxt in PART
            else "join"
        )
        lo, hi = clk[b], clk[j]
        c = 0.5 * (lo + hi)
        pause = near_silence(e, thr, c, lo - 200, hi + 200)
        stats(cls + "_gap", pause)
        stats(cls + "_over120", 100.0 * (pause > 120))
        stats(cls + "_zero", 100.0 * (pause == 0))
        stats(cls + "_clock", hi - lo)
        a0 = (z1 >= max(clk[a], lo - 225)) & (z1 <= lo - 25)
        a1 = (z1 <= min(clk[k], hi + 225)) & (z1 >= hi + 25)
        ix = (z1 > lo - 40) & (z1 < hi + 40)
        if a0.sum() >= 3 and a1.sum() >= 3 and ix.sum() >= 2:
            dip = max(
                0.0,
                min(np.percentile(e[a0], 86), np.percentile(e[a1], 86))
                - np.percentile(e[ix], 20),
            )
            stats(cls + "_dip", min(48.0, dip))
            stats(cls + "_weak", 100.0 * (dip < 3.0))
        u = (z0 >= max(clk[a], lo - 234)) & (z0 <= lo + 5) & g
        r = (z0 <= min(clk[k], hi + 234)) & (z0 >= hi - 5) & g
        if u.sum() >= 3 and r.sum() >= 3:
            stats(cls + "_reset", np.median(y[r]) - np.median(y[u]))
            stats(cls + "_leap", abs(np.median(y[r]) - np.median(y[u])))
    return dict(q)


def combine(rows):
    return {
        k: np.concatenate([r[k] for r in rows if k in r])
        for k in sorted({k for r in rows for k in r})
    }


def liveclock(v, row):
    """Instrument the isolated, single-threaded benchmark. Yield sample boundaries."""
    memo = {}
    out = []
    time = 0
    let = ms.letters
    stretch = ms.stretch
    emit = v.synth._emit
    extend = mel_turn.extend

    def letters(t, *a):
        memo["text"] = t.replace("+", "")
        return let(t, *a)

    def timing(d, *a):
        memo["d"] = d
        return stretch(d, *a)

    def track(n, c, p, rng, stop, pause=None, intro=None, rows=None):
        nonlocal time
        d = memo["d"]
        clock = np.r_[0, d.cumsum()].astype(float)
        if d.sum() != n or len(memo["text"]) != len(d):
            raise ValueError("mismatch")
        if rows is not None:
            clock = np.searchsorted(rows, clock).astype(float)
        if intro is not None:
            cut = intro.cut
            advance = cut + intro.shift
            clock = np.interp(clock, [0, cut, n], [0, advance, n + intro.shift])
        memo["rests"] = []
        length = 0
        for block in emit(n, c, p, rng, stop, pause, intro, rows):
            length += len(block)
            yield block
        c0 = clock.copy()
        for where, size in memo["rests"]:
            clock += np.where(c0 >= where, size, 0.0)
            length += 256 * size
        out.append((memo["text"], clock * HOP, time, time + length))
        time += length

    def add(pcm, first, rests):
        y = extend(pcm, first, rests)
        if len(y) > len(pcm):
            for r in rests:
                if len(extend(pcm, first, (r,))) > len(pcm):
                    memo["rests"].append((r.frame, r.frames))
        return y

    with (
        patch.object(ms, "letters", letters),
        patch.object(ms, "stretch", timing),
        patch.object(mc, "stretch", timing),
        patch.object(v.synth, "_emit", track),
        patch.object(mel_turn, "extend", add),
    ):
        pcm, metrics = render(v, row)
    if time != len(pcm):
        raise ValueError("wrong total length")
    return pcm, metrics, out


def portions(samples):
    """Compare voiced halves and the first/last 300 ms of eligible 24 kHz voice."""
    x = _mono(samples, 24000)
    if len(x) < 1200:
        return {}
    ref = max(float(np.percentile(_level(x), 90)), EPS)
    (f, rho, broad, total, body, comb, _, high, _, air, _, _, white), _ = _tracks(
        x, ref
    )
    core = (body > max(ref * 0.05, 1.0e-8)) & (body > 0.5 * total)
    voiced = core & (rho >= 0.65)
    order = np.flatnonzero(voiced)
    active = np.flatnonzero(core)
    if len(order) < 18:
        return {}
    a, b = np.array_split(order, 2)
    z0, z1 = order[: min(len(order) // 3, 30)], order[-min(len(order) // 3, 30) :]

    def f0(k):
        return float(np.median(f[k]))

    deviation = 12 * np.log2(f0(b) / f0(a))
    edge = 12 * np.log2(f0(z1) / f0(z0))
    hnr = _db(np.clip(broad, 1e-5, 0.999999) / np.maximum(1 - broad, 1e-6))
    gain = _db(total)
    u = np.abs(np.diff(12 * np.log2(f)))[voiced[1:] & voiced[:-1]]
    p0, p1 = np.array_split(active, 2)
    key = {
        "start": f0(a),
        "end": f0(b),
        "diff": deviation,
        "abs": abs(deviation),
        "first": f0(z0),
        "last": f0(z1),
        "edge": edge,
        "absolute_edge": abs(edge),
        "lo": float(np.percentile(f[voiced], 10)),
        "hi": float(np.percentile(f[voiced], 90)),
        "f0": f0(order),
        "levelStart": float(np.median(gain[z0])),
        "levelEnd": float(np.median(gain[z1])),
        "within": float(np.std(12 * np.log2(f[order]))),
        "step": float(np.percentile(u, 95)) if len(u) else 0.0,
        "jump": int((u > 3.0).sum()),
        "hnrA": float(np.median(hnr[p0])),
        "hnrB": float(np.median(hnr[p1])),
        "weak": 100 * float(np.mean(rho[active] < 0.65)),
        "weakA": 100 * float(np.mean(rho[p0] < 0.65)),
        "weakB": 100 * float(np.mean(rho[p1] < 0.65)),
        "hnrA10": float(np.percentile(hnr[p0], 10)),
        "hnrB10": float(np.percentile(hnr[p1], 10)),
        "airA": float(np.median(air[p0])),
        "airB": float(np.median(air[p1])),
        "vowelA": float(np.median(high[p0])),
        "vowelB": float(np.median(high[p1])),
        "midA": float(np.median(comb[a])),
        "midB": float(np.median(comb[b])),
        "noise": float(np.median(white[active])),
        "strong": float(np.percentile(gain[active], 88)),
    }
    return key


def average(controls, timings):
    result = {}
    for tag, entries in controls.items():
        data = [e for e in entries if set(e) - {"key"}]
        if not data:
            raise ValueError("no stable voiced intervals")
        keys = sorted(set(data[0]) - {"key"})
        phrase = {k: round(float(np.mean([e[k] for e in data])), 5) for k in keys}
        joined = combine(timings[tag])
        beats = {k: [len(x), round(float(np.mean(x)), 4)] for k, x in joined.items()}
        result[tag] = {
            "voiced_utterances": len(data),
            "phrase": phrase,
            "timing_count_mean": beats,
        }
    return result
