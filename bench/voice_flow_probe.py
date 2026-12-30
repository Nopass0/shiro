"""Compare the single Sound source, its Vocos copy, timed cl15 and free speech.

Raw audio and text never leave the local run. Only public aggregate metrics
are saved, no speech, speaker embeddings, names or inferred transcription.
The paired diagnostics cover the fit and development partitions only.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly

from bench.voice_clock import ROOT, digest, entries
from bench.voice_continuity import Timbre, reference_data, unit
from bench.voice_dialogue import args_for, render
from bench.voice_links import save
from bench.voice_noise import timbre
from bench.voice_quality import measure
from bench.voice_turn_fit import DIRECT, ORIGINS
from bench.voice_turn_live import render as live
from shira import mel_lift, mel_questions
from shira import mel_stream as ms
from shira.mel import delivery_code, letters
from shira.mel_emphasis import SOURCE
from shira.mel_sampler import DesktopVoice, interpretation

SEED = 816162


def data(root, folder):
    """Verify training clocks, hide one whole take, split development by source id."""
    from scripts.acoustic_extend import clip
    from scripts.speech_shards import crop, restore

    lookup = {}
    for name in ORIGINS:
        for i in range(
            len(json.loads((folder / f"{name}.json").read_text(encoding="utf8")))
        ):
            key = hashlib.sha256(f"{name}:{i}".encode()).hexdigest()[:16]
            lookup[key] = (name, i)
    hashes = json.loads((root / "cl15/report.json").read_text())["shards"]
    if [k for k in hashes if k.startswith("direct/")] != [DIRECT]:
        raise ValueError("changed direct sources")
    seen = set()
    for j, (_, split, style, row) in enumerate(entries(root, {DIRECT: hashes[DIRECT]})):
        name, i = lookup[row["id"]]
        t = row["stress"]
        key = "".join(c for c in t if c.isalpha()).lower().replace("ё", "е")
        if key in seen:
            raise ValueError("direct duplicate")
        seen.add(key)
        if name == "pick04":
            split = "other"
        if split == "train" and int(row["id"][:5], 16) % 7 == 0:
            split = "dev"
        ids, h, d = letters(t, row["dur"])
        x, text = clip(folder, name, i)
        raw = resample_poly(x.mean(1), 1, 2).astype("f")
        z = raw * min(0.82 / np.abs(raw).max(), 0.097 / np.sqrt((raw**2).mean()))
        a, b = crop(z)
        if text != row["text"] or b - a != d.sum():
            raise ValueError("speech clock changed")
        cut = raw[256 * a : 256 * (b - 1)]
        yield j, split, style, t, ids, h, d, restore(row["mel"]), cut


def voice(base):
    v = DesktopVoice(base, threads=1, turn_pauses=True)
    v.fast_cpu = False
    if v.identity != SOURCE or not (v.tint and v.clusters and v.diction):
        raise ValueError("incomplete profiles")
    return v


def paired(v, style, t, ids, h, d):
    """Use the known clock and the common expressive path, without dialogue overrides."""
    u = t.replace("+", "")
    enc = v.synth.enc
    c = v.profile.controls(style, interpretation(style, 0, None)[1])
    c[1] *= 0.78
    st = np.r_[c, delivery_code(style, 0.60 if style == "playful" else 1.0)][None]
    x, y = enc.run(None, {"ids": ids[None], "hints": h[None], "style": st})
    x, y = v.dialogue.encode(t, st, enc, x, y)
    x, y = ms.connect(t, st, enc, x, y)
    x, y = ms.internal(t, st, enc, x, y)
    x = v.diction.encode(t, st, enc, x)
    x = v.word_release.encode(t, x)
    x = v.clusters.encode(t, x)
    cond, p = v.synth.prior.run(None, args_for(x, d))
    cond, p = v.dialogue.adjust(u, d, cond, p, connected=True)
    if "?" in u and style in mel_questions.MODES:
        cond, p = mel_questions.adjust(style, u, h, d, cond, p, v.dialogue)
        cond, p = mel_lift.adjust(style, u, h, d, cond, p, v.dialogue, v.tint)
    elif "?" not in u and u.endswith((".", "!")):
        cond, p = v.tint.adjust("steady", v.dialogue, u, h, d, cond, p)
    return cond, p


KEEP = [
    "seconds",
    "active_s",
    "core_s",
    "hnr_db",
    "hnr_p10_db",
    "f0_hz",
    "span_st",
    "step_p95_st",
    "wobble_p90_cents",
    "large_steps",
    "break_count",
    "weak_core_pct",
    "interharmonic_db",
    "interharmonic_hi_db",
    "vowel_hf_db",
    "vowel_hf_floor_db",
    "vowel_2_4k_db",
    "vowel_8_12k_db",
    "cepstral_peak_db",
    "sibilant_hf_p90_db",
    "longest_pause_ms",
    "leading_ms",
    "trailing_ms",
]


def assess(camp, centroid, x):
    a = measure(x)
    sim, spread = timbre(resample_poly(x, 2, 3), camp, centroid)
    item = {k: a[k] for k in KEEP}
    gaps = a["internal_pauses_ms"]
    item.update(
        cam=sim,
        within=spread,
        short=sum(1 for i, j in gaps if j - i < 200),
        long=sum(1 for i, j in gaps if j - i >= 200),
        frac_pause=sum(j - i for i, j in gaps) / a["seconds"] * 0.1,
    )
    return item


def statistics(rows):
    """Separate per-arm medians from paired shifts and their uncertainty."""
    if not rows:
        raise ValueError("no measurements")
    arms = ("raw", "copy", "timed", "live")
    rng = np.random.default_rng(SEED)
    summary = {}
    for key in rows[0]["scores"]["raw"]:
        m = np.array([[r["scores"][tag][key] for tag in arms] for r in rows], float)
        central = {}
        for i, tag in enumerate(arms):
            a = m[:, i]
            ok = np.isfinite(a)
            central[tag] = {
                "n": int(ok.sum()),
                "median": round(float(np.median(a[ok])), 5) if ok.any() else None,
            }
        shifts = {}
        for i, j in ((0, 1), (1, 2), (2, 3), (0, 3)):
            dif = m[:, j] - m[:, i]
            z = dif[np.isfinite(dif)]
            if len(z):
                boot = np.median(rng.choice(z, (2500, len(z))), axis=1)
                shifts[f"{arms[i]}_{arms[j]}"] = {
                    "pairs": len(z),
                    "median": round(float(np.median(z)), 5),
                    "ci95": np.percentile(boot, [2.5, 97.5]).round(5).tolist(),
                }
        summary[key] = {"arms": central, "shifts": shifts}
    return summary


def report(rows, root):
    if len({r["j"] for r in rows}) != len(rows) or any(
        r["g"] not in ("train", "dev") for r in rows
    ):
        raise ValueError("unexpected split or duplicate item")
    return {
        "version": 1,
        "source": SOURCE,
        "direct": digest(root / DIRECT),
        "seed": SEED,
        "arms": ["raw", "copy", "timed", "live"],
        "parts": dict(Counter(r["g"] for r in rows)),
        "style": dict(Counter(r["s"] for r in rows)),
        "stats": statistics(rows),
    }


def examples(base, root, origin):
    v = voice(base)
    camp = Timbre(Path("data/raw/camp.onnx"))
    ref, _ = reference_data(Path("data/raw/voice2/voice.zip"), ())
    vecs = np.stack([camp.representations(x) for x in ref])
    centroid = np.stack([unit(x) for x in vecs.mean(0)])
    for j, g, s, t, ids, h, d, real, raw in data(root, origin):
        if g not in ("train", "dev"):
            continue
        c, p = paired(v, s, t, ids, h, d)
        w = render(v.synth, c, p, SEED + j, int(d.sum()))
        y, _ = live(v, (j, s, t.replace("+", ""), 1.0, {}))
        signals = {
            "raw": raw,
            "copy": v.synth.voc.render(real),
            "timed": v.synth.voc.render(w),
            "live": y.astype("f") / 32768.0,
        }
        expected = (len(w) - 1) * 256
        if any(len(signals[k]) != expected for k in ("raw", "copy", "timed")):
            raise ValueError("paired waveforms differ in length")
        scores = {k: assess(camp, centroid, x) for k, x in signals.items()}
        yield {"j": j, "g": g, "s": s, "scores": scores}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", type=Path, required=True)
    p.add_argument("--origin", type=Path, required=True)
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--out", type=Path, default=Path("reports/voice_flow_probe.json"))
    a = p.parse_args()
    rows = []
    for row in examples(a.base, a.root, a.origin):
        rows.append(row)
        if len(rows) % 16 == 0:
            print(len(rows), flush=True)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    save(a.out, report(rows, a.root))


if __name__ == "__main__":
    main()
