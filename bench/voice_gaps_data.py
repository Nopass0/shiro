"""Pair cl15 word boundaries on its predicted clock and original recordings.

The two clocks are independent. A model must operate on the predicted tracks
alone, with the exception of targets supplied by the reference recordings.
No waveform is needed in the cache. Each token, split and clock is verifiable
against the same frozen cl15 training manifest.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from unittest.mock import patch

import numpy as np

from bench.voice_cadence_fit import selected
from bench.voice_clock import ROOT, digest
from shira import mel_stream
from shira.mel import letters
from shira.mel_emphasis import SOURCE
from shira.mel_sampler import DesktopVoice


def energy(log_mel):
    value = 10 * np.log10(np.exp(2 * np.clip(log_mel, -16, 8)).sum(1))
    return (value - np.percentile(value, 90)).astype("f")


class Captured(Exception):
    pass


def track(voice, text, style):
    """Stop the live generator after it predicts the first acoustic segment."""
    result = {}
    stretch = mel_stream.stretch
    source = mel_stream.letters
    condition = voice.synth._condition

    def note(t, *args):
        result["text"] = t
        return source(t, *args)

    def time(d):
        result["d"] = d.copy()
        return stretch(d)

    def capture(t, s, stop):
        n, c, z, *extra = condition(t, s, stop)
        result["skip"] = len(extra) > 1 or voice.synth.settings.get("following")
        q = voice.dialogue.estimate(c)
        result["predicted"] = np.repeat(q, 2, 0)[:n]
        result["power"] = energy(z.reshape(-1, 100)[:n] * 2 - 2)
        raise Captured

    with (
        patch.object(voice.front, "stress", lambda _: text),
        patch.object(voice.synth, "_condition", capture),
        patch.object(mel_stream, "letters", note),
        patch.object(mel_stream, "stretch", time),
    ):
        try:
            next(voice.stream(text.replace("+", ""), style=style, seed=6701))
        except Captured:
            if result["skip"] or result["text"].replace("+", "") != text.replace(
                "+", ""
            ):
                return None
            return result
        raise ValueError("could not capture acoustic clock")


def rows(base, root):
    from scripts.speech_shards import restore

    voice = DesktopVoice(
        base, turn_pauses=False, threads=1, reactions=False, lift=False
    )
    if voice.identity != SOURCE or not voice.boundaries or not voice.tint:
        raise ValueError("requires a calibrated cl15 voice")
    for i, (split, _, style, row) in enumerate(selected(root)):
        t = row["stress"]
        _, _, ref = letters(t, row["dur"])
        if not 15 <= len(t) <= 112 or " " not in t or int(ref.sum()) != len(row["mel"]):
            continue
        result = track(voice, t, style)
        if result is None:
            continue
        yield i, split, t, style, ref, energy(restore(row["mel"])), result


def write(path, base, root):
    buf = []
    for record in rows(base, root):
        buf.append(record)
        if len(buf) % 200 == 0:
            print(len(buf), record[0], flush=True)
    ids, splits, text, styles, ref, power, r = zip(*buf, strict=True)
    weights = np.concatenate([x["d"] for x in r])
    raw = np.concatenate(ref)
    np.savez(
        path,
        source=SOURCE,
        manifest=digest(root / "cl15/report.json"),
        ids=ids,
        split=splits,
        text=text,
        style=styles,
        plain=[x["text"] for x in r],
        cut=np.cumsum([0] + [len(x) for x in ref]),
        actual=raw.astype("i2"),
        predicted=weights.astype("i2"),
        seen=np.concatenate(power).astype("f"),
        estimate=np.concatenate([x["power"] for x in r]).astype("f"),
        q=np.concatenate([x["predicted"] for x in r]).astype("f"),
    )


def load(path, tracks, root):
    from bench.voice_cadence_fit import verify

    with np.load(path, allow_pickle=False) as f:
        data = dict(f)
    with np.load(tracks, allow_pickle=False) as f:
        corpus = dict(f)
    verify(corpus, root)
    if data["source"].item() != SOURCE or data["manifest"].item() != digest(
        root / "cl15/report.json"
    ):
        raise ValueError("incompatible acoustic tracks")
    ids = data["ids"]
    if not (
        len(ids) > 0
        and (np.diff(ids) > 0).all()
        and ids[0] >= 0
        and ids[-1] < len(corpus["split"])
    ):
        raise ValueError("invalid pairing")
    for key in ("text", "split", "style"):
        if not np.array_equal(corpus[key][ids], data[key]):
            raise ValueError("unexpected manifest item")
    if (
        len(data["cut"]) != len(ids) + 1
        or data["cut"][0] != 0
        or data["cut"][-1] != len(data["actual"])
        or len(data["predicted"]) != len(data["actual"])
        or len(data["plain"]) != len(ids)
    ):
        raise ValueError("incorrect letter clock")
    n = int(data["predicted"].sum())
    if (
        data["q"].shape != (n, 4)
        or len(data["seen"]) != int(data["actual"].sum())
        or len(data["estimate"]) != n
        or (data["predicted"] < 0).any()
        or not all(np.isfinite(data[k]).all() for k in ("seen", "estimate", "q"))
    ):
        raise ValueError("inconsistent acoustic tracks")
    a = b = 0
    for j, i in enumerate(ids):
        text = data["plain"][j]
        where = slice(*data["cut"][j : j + 2])
        _, _, raw = letters(
            data["text"][j], corpus["d"][slice(*corpus["clock"][i : i + 2])]
        )
        if not np.array_equal(raw, data["actual"][where]) or text.replace(
            "+", ""
        ) != data["text"][j].replace("+", ""):
            raise ValueError("changed alignment")
        spans = data["predicted"][where]
        nr, npred = int(raw.sum()), int(spans.sum())
        q = corpus["truth"][slice(*corpus["cut"][i : i + 2])]
        body = (spans, data["estimate"][b : b + npred], data["q"][b : b + npred])
        reference = (raw, data["seen"][a : a + nr], np.repeat(q, 2, 0)[:nr])
        yield j, data["split"][j], text, data["style"][j], body, reference
        a += nr
        b += npred


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=Path(".local/models"))
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--cache", type=Path, required=True)
    a = parser.parse_args()
    a.cache.parent.mkdir(exist_ok=True, parents=True)
    write(a.cache, a.base, a.root)
    print(str(a.cache), a.cache.stat().st_size, digest(a.cache), flush=True)


if __name__ == "__main__":
    main()
