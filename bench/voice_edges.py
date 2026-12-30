"""Independent utterance-edge and short reaction evaluation for cl15."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
import soundfile as sf

from bench.voice_cadence import compare, ends, reaction, reaction_summary
from bench.voice_challenge import verified_count
from bench.voice_clock import ROOT, digest
from bench.voice_edges_board import SIGNATURE, board
from bench.voice_endings import score, signature
from bench.voice_groups import interval
from bench.voice_links import save
from bench.voice_noise import Judge
from bench.voice_pacing import RATE, play
from bench.voice_reactions_eval import Trace, check_pair, paired_marks
from shira.mel_edges import WEIGHTS
from shira.mel_emphasis import SOURCE
from shira.mel_sampler import DesktopVoice

MODES = {
    "base": (False, False),
    "edges": ("edges", True),
    "accent": ("accent", True),
}


def compare_reactions(records):
    a = records["base"]
    b = records["edges"]
    common = [
        (x["junction"], y["junction"])
        for x, y in zip(a, b, strict=True)
        if x["junction"] is not None and y["junction"] is not None
    ]
    shifts = {}
    for key in ("step_st", "step_db", "unvoiced_ms"):
        if not common:
            continue
        shifts[key] = interval(*([abs(row[j][key]) for row in common] for j in (0, 1)))
    return {
        "paired": paired_marks({"plain": a, "expressive": b}),
        "mean_absolute": shifts,
        "arms": {tag: reaction_summary(records[tag]) for tag in ("base", "edges")},
        "max_tail_lsb": max(row["tail_lsb"] for r in records.values() for row in r),
    }


def report(out):
    prompts = list(board())
    if out["header"]["signature"] != signature(prompts):
        raise ValueError("incorrect evaluation board")
    records = out["records"]
    if any(len(arm) != len(prompts) for arm in records.values()):
        raise ValueError("incomplete evaluation")

    def pick(group, kind=None):
        indices = [
            i
            for i, (g, *_) in enumerate(prompts)
            if g == group and (not kind or records["base"][i].get("reaction") == kind)
        ]
        return {tag: [r[i] for i in indices] for tag, r in records.items()}

    for i, (g, *_) in enumerate(prompts):
        hashes = [r[i]["hash"] for r in records.values()]
        if g == "other" and len(set(hashes)) > 1:
            raise ValueError("unexpected change in protected speech")
        if g == "reactions" and hashes[1] != hashes[2]:
            raise ValueError("edge adjustment changed a reaction")
    speech = pick("speech")
    styles = sorted({s for g, s, t, r in prompts if g == "speech"})
    per = {}
    for style in styles:
        ix = [i for i, (g, s, *_) in enumerate(prompts) if g == "speech" and s == style]
        per[style] = {}
        for tag in MODES:
            rows = [records[tag][i] for i in ix]
            per[style][tag] = {
                "phrases": len(ix),
                "words": sum(r["words"] for r in rows),
                "errors": sum(r["error_sum"] for r in rows),
                "timbre": round(float(np.mean([r["timbre"] for r in rows])), 6),
                "low_ms": round(float(np.mean([r["final_low_ms"] for r in rows])), 3),
                "onset_hz": round(float(np.mean([r["onset_p95_hz"] for r in rows])), 3),
            }
    return {
        **out["header"],
        "groups": dict(Counter(g for g, *_ in prompts)),
        "columns": ["left", "right", "difference", "lower_95", "upper_95"],
        "views_ms": [0, 220],
        "modes": MODES,
        "negative_controls_pcm_unchanged": True,
        "reactions_equal_across_edge_modes": True,
        "speech": {tag: compare(speech, "base", tag) for tag in ("edges", "accent")},
        "by_style": per,
        "reactions": compare_reactions(pick("reactions")),
        "gestures": {
            name: compare_reactions(pick("reactions", name))
            for name in ("sigh", "giggle")
        },
    }


def run(a):
    prompts = list(board())
    if signature(prompts) != SIGNATURE:
        raise RuntimeError("stale comparison board")
    verified = verified_count(
        [(s, t) for _, s, t, _ in prompts], ROOT, ROOT / "cl15/report.json"
    )
    v = DesktopVoice(
        a.base,
        threads=1,
        groups=False,
        pacing=False,
        final_clock=False,
        cadence=False,
        bridge=False,
        entry=False,
    )
    if v.identity != SOURCE or not v.clusters or not v.reactions or not v.boundaries:
        raise ValueError("calibrated cl15 required")
    v.fast_cpu = False
    list(v.stream("Давай проверим."))
    trace = Trace(v.synth)
    judge = Judge(a.asr)
    a.work.mkdir(exist_ok=True, parents=True)
    header = {
        "source": v.identity,
        "signature": SIGNATURE,
        "training_examples_checked": verified,
        "readout": hashlib.sha256(WEIGHTS.tobytes()).hexdigest(),
        "reactions": digest(a.base / "voice_reactions.npz"),
        "camp": digest(Path("data/raw/camp.onnx")),
        "asr": digest(a.asr / "tone.onnx"),
    }
    records = {tag: [] for tag in MODES}
    if a.resume:
        previous = json.loads((a.work / "scores.json").read_text(encoding="utf8"))
        if previous["header"] != header or set(previous["records"]) != set(MODES):
            raise ValueError("incompatible checkpoint")
        if any(
            len(rows) < a.resume for rows in previous["records"].values()
        ) or not 0 < a.resume <= len(prompts):
            raise ValueError("invalid checkpoint offset")
        records = {tag: rows[: a.resume] for tag, rows in previous["records"].items()}
    data = {"header": header, "records": records}
    for i, (group, style, text, rate) in enumerate(prompts):
        if i < a.resume:
            continue
        raw = None
        if group == "reactions":
            trace.intro = None
            profile = v.reactions
            v.reactions = None
            v.cadence = False
            v.bridge = False
            try:
                raw = play(v, style, text, rate)[0].astype("f") / 32768.0
            finally:
                v.reactions = profile
            if trace.intro is not None:
                raise RuntimeError("unprotected raw reference")
        cache = {}
        order = list(MODES)
        j = i % len(order)
        for tag in order[j:] + order[:j]:
            v.cadence, v.bridge = MODES[tag]
            trace.intro = None
            y, timing = play(v, style, text, rate)
            key = timing["hash"]
            if key not in cache:
                if group == "reactions":
                    row = reaction(judge, style, text, y, trace.intro)
                    row["tail_lsb"] = check_pair(
                        raw, y.astype("f") / 32768.0, trace.intro
                    )
                elif group == "speech":
                    row = {**score(judge, text, y), **ends(y)}
                else:
                    row = {}
                cache[key] = row
                if a.audio:
                    sf.write(a.work / (key + ".wav"), y, RATE, subtype="PCM_16")
            records[tag].append({**cache[key], **timing})
        if i % 4 == 3:
            print(group, i + 1, flush=True)
            save(a.work / "scores.json", data)
    save(a.work / "scores.json", data)
    save(a.out, report(data))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", type=Path, default=Path(".local/models"))
    p.add_argument("--asr", type=Path, default=Path(".local/models"))
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--audio", action="store_true")
    p.add_argument("--out", type=Path, default=Path("reports/voice_edges.json"))
    p.add_argument("--resume", type=int, default=0)
    run(p.parse_args())


if __name__ == "__main__":
    main()
