"""Paired speech audit for consonant clusters, vowel sequences and clause gaps.

The listen-back target is the prompt before it reaches the synthesizer.
No feedback from recognition or the scoring hypotheses reaches inference.
All arm differences are measured on utterances from voice_groups_board.
"""

from __future__ import annotations

import argparse
import json
import re
from contextlib import nullcontext
from functools import partial
from pathlib import Path
from unittest.mock import patch

import numpy as np
import soundfile as sf
from scipy.special import log_softmax

from bench.voice_cadence import compare, ends
from bench.voice_challenge import verified_count
from bench.voice_clock import ROOT, digest
from bench.voice_endings import score, signature
from bench.voice_groups_board import SIGNATURE, board
from bench.voice_links import save
from bench.voice_noise import Judge
from bench.voice_pacing import RATE, play
from shira import mel_stream
from shira.language import clean
from shira.mel_emphasis import SOURCE
from shira.mel_groups import COEFFICIENTS, locate
from shira.mel_sampler import DesktopVoice
from shira.vocos import HOP

MODES = {
    "plain": (False, False, False),
    "groups": (True, False, False),
    "restrained": (False, "restrained", False),
    "pace": (True, False, "phrase"),
    "mix": (True, "restrained", "phrase"),
}
# Fixed before evaluating. Only one grapheme group varies per competitor.
# Include non-words to test the two elisions independently of spellcheck.
RIVALS = {
    "send": (r"шлю\b", ("шю", "шу", "шло", "шла", "слю")),
    "play": (r"\bвыиграю\b", ("выигрю", "выигрею", "выигра", "выигрыю")),
    "singular": (r"щее (?=и)", ("щие ", "щий ", "щей ", "щая ")),
    "initial": (r"^испр", ("еспр", "я спр", "я испр", "яспр", "эспр")),
    "transfer": (r"^исп", ("есп", "я сп", "я исп", "ясп", "эсп")),
    "time": (r"\bв восемь\b", ("восемь", "всемь", "в семь")),
    "wait": (r"\bпогоди\b", ("пободи", "побади", "повади", "покади", "пододи")),
    "race": (r"\bго(?=нк)", ("бо", "до", "ко", "во", "гу")),
    "transfer_go": (r"\bго(?=[а-я]{2,})", ("бо", "до", "ко", "во", "гу")),
}


def alternatives(group, ref):
    if group not in RIVALS:
        return []
    pattern, variants = RIVALS[group]
    if not re.search(pattern, ref):
        return []
    return [re.sub(pattern, v, ref, count=1) for v in variants]


def ctc(logp, labels, blank):
    """Total log probability over all CTC paths for a fixed label string."""
    states = np.full(2 * len(labels) + 1, blank, dtype=np.int32)
    states[1::2] = labels
    # Allow transitions over one blank unless two labels agree.
    skip = (states != blank) & (states != np.roll(states, 2))
    skip[:2] = False
    previous = np.full(len(states) + 2, -np.inf)
    previous[2] = 0
    for row in logp:
        previous[2:] = (
            np.logaddexp(
                np.logaddexp(previous[2:], previous[1:-1]),
                np.where(skip, previous[:-2], -np.inf),
            )
            + row[states]
        )
    return float(np.logaddexp(previous[-1], previous[-2]))


def margin(listener, candidates, scores):
    index = {c: i for i, c in listener.symbols.items()}
    probs = log_softmax(np.concatenate(scores).astype(np.float64), axis=1)
    values = [
        ctc(probs, [index[c] for c in text], index["[PAD]"]) for text in candidates
    ]
    if not np.all(np.isfinite(values)):
        raise ValueError("candidate exceeds acoustic timeline")
    return round(values[0] - max(values[1:]), 5)


def assess(judge, group, text, y):
    ref = clean(text.replace("\u0301", ""))
    others = alternatives(group, ref)
    recordings = []
    ear = judge.listener
    original = ear.reset

    def observe():
        original()
        ear.turn_scores = []
        recordings.append(ear.turn_scores)
        ear.score_limit = 100

    try:
        with patch.object(ear, "reset", observe):
            row = score(judge, text, y)
    finally:
        original()
    if len(recordings) != 2:
        raise ValueError("expected the two recognition windows")
    row["margins"] = (
        [margin(ear, [ref, *others], frames) for frames in recordings] if others else []
    )
    return {**row, **ends(y)}


def gap_pcm(y, offset):
    # Local energy relative to 90th percentile of power in the utterance.
    # Use the aligned PCM, not the predicted duration, to assess the gap.
    frames = y.astype("f").reshape(-1, HOP)
    p = np.mean(np.square(frames), axis=1)
    ref = max(float(np.percentile(p, 90)), 1.0)
    near = p[max(0, offset - 6) : offset + 6] / ref
    quiet = near < 1.0e-3
    a = np.diff(np.r_[0, quiet, 0].astype(int))
    durations = np.flatnonzero(a == -1) - np.flatnonzero(a == 1)
    return {
        "deepest_ms": float(durations.max(initial=0)) * HOP * 1000 / RATE,
        "midpoint_db": float(10 * np.log10(max(1e-9, float(np.mean(near[4:8]))))),
    }


def render(voice, group, style, text, rate):
    stress = ""
    clock = []
    letters = mel_stream.letters
    stretch = mel_stream.stretch

    def note(stressed, *args):
        nonlocal stress
        stress = stressed
        return letters(stressed, *args)

    def spans(lengths):
        clock.append((stress, lengths))
        return stretch(lengths)

    with (
        patch.object(mel_stream, "letters", note),
        patch.object(mel_stream, "stretch", spans),
    ):
        y, info = play(voice, style, text, rate)
    info["boundary"] = None
    if group == "boundary":
        # The blank is in the first phrase. This board contains no reaction
        # lead-in or inter-packet speech and hence no external time shift.
        marked, d = clock[0]
        plain = marked.replace("+", "")
        if len(plain) != len(d):
            raise ValueError("mismatched clock")
        _, hints = letters(marked)
        cue = next((c for c in locate(plain, hints) if c.kind == "lead"), None)
        if cue is not None:
            if info["removed"]:
                raise ValueError("unmapped boundary after time compression")
            pos = int(d[: cue.left].sum() + d[cue.left] // 2)
            info["boundary"] = {"blank": int(d[cue.left]), **gap_pcm(y, pos)}
    return y, info


def interval(a, b):
    """Paired percentile interval, with both window positions kept together."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    if not len(a):
        return None
    changes = b - a
    sample = np.random.default_rng(731759).integers(0, len(a), size=(10000, len(a)))
    ci = np.percentile(changes[sample].mean(1), [2.5, 97.5])
    return [round(float(v), 5) for v in (a.mean(), b.mean(), changes.mean(), *ci)]


def category(a, b):
    changed = [i for i in range(len(a)) if a[i]["hash"] != b[i]["hash"]]
    result = {
        "items": len(a),
        "changed": len(changed),
        "words_per_view": sum(r["words"] for r in a),
        "errors": [sum(r["error_sum"] for r in rows) for rows in (a, b)],
        "last": [sum(r["last"] for r in rows) for rows in (a, b)],
    }
    if any(r["margins"] for r in a):
        rows = [[r["margins"] for r in arm if r["margins"]] for arm in (a, b)]
        result.update(
            margin_items=len(rows[0]),
            margin_nats=interval(*(np.mean(x, axis=1) for x in rows)),
            margin_losses=[int(np.sum(np.asarray(x) <= 0)) for x in rows],
        )
    if any(r["boundary"] for r in a):
        pairs = [[r["boundary"] for r in arm if r["boundary"]] for arm in (a, b)]
        result.update(
            candidate_gaps=len(pairs[0]),
            **{
                field: interval(*([r[field] for r in side] for side in pairs))
                for field in ("blank", "deepest_ms", "midpoint_db")
            },
        )
    return result


def report(data, *, prompts=None, pairs=None):
    if prompts is None:
        prompts = list(board())
    if data["header"]["signature"] != signature(prompts):
        raise ValueError("different speech board")
    records = data["records"]
    if any(len(rows) != len(prompts) for rows in records.values()):
        raise ValueError("incomplete paired audit")
    for i, (group, _, text, _) in enumerate(prompts):
        row = {name: arm[i]["hash"] for name, arm in records.items()}
        if group == "other" and any(
            row[name] != row["plain"]
            for name in (
                "groups",
                "aligned",
                "extended",
                "learned",
                "transfer",
                "mean",
                "edge",
                "body",
                "steady",
                "held",
                "voice",
                "joint",
            )
            if name in row
        ):
            raise ValueError("negative control changed")
        if "\u0301" in text and len(set(row.values())) > 1:
            raise ValueError("user accent was altered")
    checks = {}
    for left, right in pairs or (
        ("plain", "groups"),
        ("plain", "restrained"),
        ("plain", "mix"),
        ("groups", "pace"),
        ("pace", "mix"),
    ):
        row = compare(records, left, right)
        groups = {}
        for name in dict.fromkeys(g for g, *_ in prompts):
            ids = [i for i, (g, *_) in enumerate(prompts) if g == name]
            groups[name] = category(
                *([records[arm][i] for i in ids] for arm in (left, right))
            )
        row["by_group"] = groups
        checks[f"{left}_to_{right}"] = row
    return {
        **data["header"],
        "columns": [
            "first",
            "second",
            "difference",
            "paired_lower_95",
            "paired_upper_95",
        ],
        "views_ms": [0, 220],
        "reference_words_per_view": sum(r["words"] for r in records["plain"]),
        "negative_controls_preserved": True,
        "marked_preserved": True,
        "checks": checks,
    }


def run(
    a,
    *,
    prompts=None,
    expected=SIGNATURE,
    modes=MODES,
    pairs=None,
    delivery=None,
    scope=None,
    fingerprint=None,
    tint=False,
    contacts=False,
):
    if prompts is None:
        prompts = list(board())
    if signature(prompts) != expected:
        raise ValueError("changed prompts")
    checked = verified_count(
        [(s, t) for _, s, t, _ in prompts], ROOT, ROOT / "cl15/report.json"
    )
    voice = DesktopVoice(
        a.base,
        turn_pauses=False,
        threads=1,
        pacing=False,
        final_clock=False,
        cadence=False,
        tint=tint,
        contacts=contacts,
        lift=False,
        request_joins=False,
        groups=False,
        entry=False,
        bridge=False,
    )
    if voice.identity != SOURCE or not voice.clusters or not voice.boundaries:
        raise ValueError("need calibrated cl15 with boundaries")
    if tint and voice.tint is None:
        raise ValueError("need active timbre profile")
    if delivery is not None:
        if delivery not in ("auto", "elated", "angry"):
            raise ValueError("unknown expressive mode")
        voice.stream = partial(voice.stream, mode=delivery)
    voice.fast_cpu = False
    list(voice.stream("Хорошо, давай начнём."))
    judge = Judge(a.asr)
    a.work.mkdir(parents=True, exist_ok=True)
    header = {
        "signature": expected,
        "source": voice.identity,
        "training_examples_checked": checked,
        "boundaries": digest(a.base / "voice_boundaries.npz"),
        "asr": digest(a.asr / "tone.onnx"),
        "camp": digest(Path("data/raw/camp.onnx")),
        "coefficients": COEFFICIENTS.size,
    }
    if delivery is not None:
        # Reusing a checkpoint from a different emotional mode would mix
        # two populations in a single paired comparison.
        header.update(
            delivery=delivery, controls={k: list(v) for k, v in modes.items()}
        )
    if tint:
        from shira.mel_tint import profile_path

        header["tint"] = digest(profile_path(a.base))
    if contacts:
        header["contacts"] = True
    if fingerprint is not None:
        if set(header).intersection(fingerprint):
            raise ValueError("experiment fingerprint shadows required metadata")
        header.update(fingerprint)
    records = {mode: [] for mode in modes}
    if a.resume:
        previous = json.loads((a.work / "scores.json").read_text(encoding="utf8"))
        if previous["header"] != header or list(previous["records"]) != list(modes):
            raise ValueError("incompatible speech checkpoint")
        if any(len(rows) < a.resume for rows in previous["records"].values()):
            raise ValueError("invalid speech checkpoint extent")
        if not 0 < a.resume <= len(prompts):
            raise ValueError("invalid resume point")
        records = {tag: rows[: a.resume] for tag, rows in previous["records"].items()}
    data = {"header": header, "records": records}
    for i, (group, style, text, rate) in enumerate(prompts):
        if i < a.resume:
            continue
        cache = {}
        order = list(modes)
        j = i % len(order)
        for mode in order[j:] + order[:j]:
            voice.groups, voice.cadence, voice.pacing, *entry = modes[mode]
            voice.entry = entry[0] if entry else False
            trial = (
                scope(voice, mode)
                if scope is not None and mode != "plain"
                else nullcontext()
            )
            with trial:
                y, info = render(voice, group, style, text, rate)
            key = info["hash"]
            if key not in cache:
                cache[key] = assess(judge, group, text, y)
                if a.audio:
                    sf.write(a.work / (key + ".wav"), y, RATE, subtype="PCM_16")
            records[mode].append({**cache[key], **info})
        if i % 4 == 3:
            print("Scored", i + 1, group, flush=True)
            save(a.work / "scores.json", data)
    save(a.work / "scores.json", data)
    save(a.out, report(data, prompts=prompts, pairs=pairs))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", type=Path, default=Path(".local/models"))
    p.add_argument("--asr", type=Path, default=Path(".local/models"))
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--audio", action="store_true")
    p.add_argument("--resume", type=int, default=0)
    p.add_argument("--out", type=Path, default=Path("reports/voice_groups.json"))
    run(p.parse_args())


if __name__ == "__main__":
    main()
