"""Speech-only recognition and transition quality after a short vocal response.

Score explicit openings in one-sentence synthetic test replies, before and after
matching the neighbourhood in mel space. No acoustic onset data from the
recognizer or human reference audio enters the synthesizer.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import soundfile as sf

from bench.voice_cadence import reaction
from bench.voice_challenge import verified_count
from bench.voice_clock import ROOT, digest
from bench.voice_edges import compare_reactions
from bench.voice_endings import signature
from bench.voice_groups import interval
from bench.voice_links import save
from bench.voice_noise import Judge
from bench.voice_pacing import RATE, play
from bench.voice_reactions_eval import Trace, check_pair
from bench.voice_switch_board import SIGNATURE, board
from shira.mel_emphasis import SOURCE
from shira.mel_sampler import DesktopVoice

ARMS = {"plain": False, "predicted": True, "local": "local"}


def prompts():
    items = list(board())
    if signature(items) != SIGNATURE:
        raise ValueError("altered transfer board")
    return [p for p in items if p[0] in ("sigh", "giggle", "quoted")]


def summarize(raw):
    tests = prompts()
    n = len(tests)
    records = raw["records"]
    if (
        raw["header"]["prompts"] != signature(tests)
        or set(records) != set(ARMS)
        or any(len(r) != n for r in records.values())
    ):
        raise ValueError("mismatched transfer result")
    guards = [i for i, (group, *_) in enumerate(tests) if group == "quoted"]
    for i in guards:
        if len({records[k][i]["hash"] for k in ARMS}) > 1:
            raise ValueError("changed negative control")
    changes = {}
    for left, right in (
        ("plain", "local"),
        ("plain", "predicted"),
        ("predicted", "local"),
    ):
        item = {}
        for kind in ("all", "sigh", "giggle"):
            indices = [
                i
                for i, (g, *_) in enumerate(tests)
                if g != "quoted" and (g == kind or kind == "all")
            ]
            a, b = ([records[k][i] for i in indices] for k in (left, right))
            if any(m["intro_ms"] != n["intro_ms"] for m, n in zip(a, b, strict=True)):
                raise ValueError("reaction duration changed")
            row = compare_reactions({"base": a, "edges": b})
            row["arms"] = {left: row["arms"]["base"], right: row["arms"]["edges"]}
            row["content_errors_per_sentence"] = interval(
                *([sum(y["content_errors"]) for y in side] for side in (a, b))
            )
            row["cpu_first_ms"] = interval(
                *([y["cpu_first"] for y in side] for side in (a, b))
            )
            row["cpu_rtf"] = interval(
                *([y["cpu_rtf"] for y in side] for side in (a, b))
            )
            row["local_transition_counts"] = [
                sum(x["adjusted"] for x in side) for side in (a, b)
            ]
            item[kind] = row
        changes[left + "_to_" + right] = item
    return {
        **raw["header"],
        "arms": ARMS,
        "items": n,
        "protected_unchanged": len(guards),
        "views_ms": [0, 220],
        "columns": [
            "first",
            "second",
            "difference",
            "paired_lower_95",
            "paired_upper_95",
        ],
        "results": changes,
    }


def run(a):
    items = prompts()
    count = verified_count(
        [(style, t) for _, style, t, _ in items], ROOT, ROOT / "cl15/report.json"
    )
    v = DesktopVoice(
        a.base, threads=1, bridge=False, cadence=False, groups="clear", entry="narrow"
    )
    if not v.reactions or not v.clusters or not v.boundaries or v.identity != SOURCE:
        raise ValueError("calibrated cl15 profile required")
    v.fast_cpu = False
    list(v.stream("Я здесь."))
    trace = Trace(v.synth)
    judge = Judge(a.asr)
    a.work.mkdir(exist_ok=True, parents=True)
    header = {
        "source": SOURCE,
        "prompts": signature(items),
        "board": SIGNATURE,
        "training_examples_checked": count,
        "asr": digest(a.asr / "tone.onnx"),
        "reactions": digest(a.base / "voice_reactions.npz"),
    }
    records = {tag: [] for tag in ARMS}
    if a.resume:
        previous = json.loads((a.work / "scores.json").read_text(encoding="utf8"))
        if (
            previous["header"] != header
            or set(previous["records"]) != set(ARMS)
            or not 0 < a.resume <= len(items)
        ):
            raise ValueError("incompatible checkpoint")
        if min(map(len, previous["records"].values())) < a.resume:
            raise ValueError("insufficient checkpoint length")
        records = {k: rows[: a.resume] for k, rows in previous["records"].items()}
    data = {"header": header, "records": records}
    for i, (kind, style, text, rate) in enumerate(items):
        if i < a.resume:
            continue
        v.bridge = False
        trace.intro = None
        reference = None
        if kind != "quoted":
            network = v.reactions
            v.reactions = None
            try:
                reference = play(v, style, text, rate)[0].astype("f") / 32768
            finally:
                v.reactions = network
        keys = list(ARMS)
        j = i % len(keys)
        prior = {}
        for key in keys[j:] + keys[:j]:
            v.bridge = ARMS[key]
            trace.intro = None
            y, meta = play(v, style, text, rate)
            digest0 = meta["hash"]
            if digest0 not in prior:
                row = {}
                if reference is not None:
                    row = reaction(judge, style, text, y, trace.intro)
                    if row["reaction"] != kind:
                        raise ValueError("wrong opening")
                    row["tail_lsb"] = check_pair(
                        reference, y.astype("f") / 32768, trace.intro
                    )
                elif trace.intro is not None:
                    raise ValueError("unrequested gesture")
                prior[digest0] = row
                if a.audio:
                    sf.write(a.work / (digest0 + ".wav"), y, RATE, subtype="PCM_16")
            records[key].append(
                {
                    **prior[digest0],
                    **meta,
                    "adjusted": bool(trace.intro and trace.intro.handoff),
                }
            )
        if i % 4 == 3:
            print(i + 1, kind, flush=True)
            save(a.work / "scores.json", data)
    save(a.work / "scores.json", data)
    save(a.out, summarize(data))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", type=Path, default=Path(".local/models"))
    p.add_argument("--asr", type=Path, default=Path(".local/models"))
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--audio", action="store_true")
    p.add_argument("--resume", type=int, default=0)
    p.add_argument("--out", type=Path, default=Path("reports/voice_handoff.json"))
    run(p.parse_args())


if __name__ == "__main__":
    main()
