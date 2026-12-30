"""Test pre-flow, bounded spectral compensation aligned to a voiced energy edge."""

from __future__ import annotations

import json
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from unittest.mock import patch

import numpy as np

from bench.voice_sustain_features import (
    BASIS,
    LENGTH,
    OFFSETS,
    PHASE,
    cues,
    curve,
    lookup,
    profile,
)
from bench.voice_sustain_fit import digest_matrix
from shira.mel_emphasis import SOURCE
from shira.mel_links import ramp


def load(path, report):
    with np.load(path, allow_pickle=False) as raw:
        w = raw["w"]
        graph = raw["source"].item()
    desc = json.loads(Path(report).read_text(encoding="utf8"))
    if (
        w.dtype != np.float32
        or w.shape != (34, 4, 7)
        or not np.isfinite(w).all()
        or graph != SOURCE
        or desc["source"] != SOURCE
        or digest_matrix(w) != desc["weights"]
    ):
        raise ValueError("invalid end-window matrix")
    return w


@dataclass(frozen=True)
class Controller:
    strength: float = 0.75
    stretch: float = 0.0
    trim: float = 0.0
    boost: float = 0.0
    stop: bool = False


def change(prior, n, end, w, setting):
    if n < LENGTH or end.kind == "stop" and not setting.stop:
        return prior
    original = prior.reshape(-1, 100)[:n][-LENGTH:]
    z = original * 2 - 2
    a = profile(z)
    if not a or a.length < 5:
        return prior
    # The controller was fitted on 18 frames with a maximum lead of 14.
    # Only the last 24+14 frames of the utterance can ever change.
    pred = PHASE @ (cues(end, a) @ w.reshape(len(w), -1)).reshape(w.shape[1:])
    db = curve(end, a, pred, setting.strength) @ BASIS
    shift = np.clip(setting.stretch, 0.0, 2.0)
    if end.kind == "stop":
        shift = 0.0
    point = a.last + OFFSETS
    x = z[point]
    if shift:
        width = min(a.length, 12)
        shift = min(shift, (LENGTH - 3 - a.last) * 0.35, width * 0.4)
        offset = (
            shift
            * ramp((OFFSETS + width) / (width + shift - 0.2))
            * ramp((3.0 - OFFSETS) / 2.4)
        )
        src = point - offset
        j = src.astype(int)
        w2 = (src - j).astype("f")[:, None]
        x = (1 - w2) * z[j] + w2 * z[np.minimum(j + 1, LENGTH - 1)]
    if setting.boost:
        envelope = ramp((OFFSETS + min(11, a.length)) / 6.0) * ramp(
            (2.0 - OFFSETS) / 3.0
        )
        db += setting.boost * envelope[:, None]
    updated = prior.copy()
    tail = updated.reshape(-1, 100)[:n][-LENGTH:]
    delta = 0.5 * (x - z[point]) + np.float32(np.log(10) / 40.0) * db
    tail[point] += delta
    if setting.trim and end.kind != "stop":
        gain = setting.trim * ramp((np.arange(LENGTH) - a.last - 1.0) / 4.0)
        tail -= np.float32(np.log(10) / 40.0) * gain[:, None]
    return updated


@contextmanager
def apply(voice, w, setting):
    original = voice.synth._condition

    def wrap(stressed, style, stop):
        result = original(stressed, style, stop)
        cfg = voice.synth.settings
        if (
            result is None
            or len(result) != 3
            or voice.identity != SOURCE
            or stop()
            or any(
                cfg.get(name)
                for name in (
                    "explicit",
                    "following",
                    "entering",
                    "marked",
                    "cue",
                    "links",
                    "link_incoming",
                    "link_outgoing",
                    "final_clock",
                )
            )
        ):
            return result
        end = lookup(stressed)
        if not end:
            return result
        n, c, p = result
        return n, c, change(p, n, end, w, setting)

    with patch.object(voice.synth, "_condition", wrap):
        yield
