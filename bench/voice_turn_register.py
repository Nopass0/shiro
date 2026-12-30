"""Smooth, data-driven cl15 register transport, in relative semitones.

Only estimates and the current grapheme clock enter synthesis. The learned
function predicts adjustments on voiced rows from the speaker's pitch rank,
local clause position and style. The regularizer and solver are offline.
"""

from __future__ import annotations

import re

import numpy as np

from bench import voice_turn as base
from shira.mel_cadence import confidence
from shira.mel_links import F, curve, project

NODES = np.array([-8, -5, -3, -2, -1, 0, 1, 2, 3.5, 5, 7], dtype="f")
DIM = len(NODES) + 9


def design(f, pos, mark, terminal, style):
    anchors = np.arange(len(NODES))
    index = np.interp(f, NODES, anchors)
    basis = np.clip(1 - abs(index[:, None] - anchors), 0, 1)
    pressure = (mark == ",") * 1.0 + (mark in "!?") * -0.5
    if style in ("joy", "playful", "curious", "surprised"):
        affect = 1
    elif style in ("serious", "calm", "focused"):
        affect = -1
    else:
        affect = 0
    context = np.column_stack((np.ones(len(f)), 0.67 * (pos - 0.5), np.tanh(f / 3)))
    return np.column_stack(
        [
            basis,
            context * (0.62 * pressure),
            context * (0.60 * (terminal - 0.3)),
            context * (0.24 * affect),
        ]
    )


def feature(q):
    w = confidence(q)
    return curve(q[:, 0] * F, w, 3), w


def chunks(t, d, q):
    """Map each punctuation-delimited group to a disjoint set of frame pairs."""
    edge = np.r_[0, np.cumsum(d)]
    tick = 2 * np.arange(len(q)) + 1
    start = 0
    for m in re.finditer("[.?!,:]", t):
        stop = m.start()
        if stop <= start:
            continue
        lower = 0 if start == 0 else edge[start] - max(0, d[start - 1] // 3)
        upper = (
            tick[-1] + 2
            if stop == len(t) - 1
            else edge[stop] + max(0, d[stop : stop + 2].sum() // 2)
        )
        idx = np.flatnonzero((tick >= lower) & (tick < upper))
        pos = np.clip(
            (tick[idx] - edge[start]) / max(1, edge[stop] - edge[start]), 0, 1
        )
        if len(idx):
            yield idx, m[0], stop == len(t) - 1, pos
        start = stop + 2


def transport(t, d, q, style, model, *, mix=1.0):
    f, w = feature(q)
    delta = np.zeros(len(f))
    for idx, mark, end, pos in chunks(t, d, q):
        if len(idx) < 3 or np.sum(w[idx] > 0.4) < 3:
            continue
        pred = design(f[idx], pos, mark, end, style) @ model
        delta[idx] = np.clip(pred, -2.0, 1.0)
    move = curve(delta, w, 5) * w
    return np.clip(move, np.minimum(-0.08, -6.9 - f), np.maximum(0.05, 5.28 - f)) * mix


def shift(t, h, d, q, style, model, mode):
    f, w = feature(q)
    gain = np.zeros(len(w), "f")
    if len(q) < 5 or np.sum(w > 0.57) < 5:
        return gain.copy(), gain
    delta = transport(t, d, q, style, model, mix=0.82)
    move = curve(delta, w, 4)
    if mode == "soft":
        ref = np.median(f[w > 0.57])
        offset = np.clip(0.40 * (-1.1 - ref), -0.66, 0.46)
        fall = w * (offset + np.clip(0.081 * (f - ref), -0.5, 0.28))
        move = 0.4 * move + 0.60 * fall
    elif mode != "tone":
        raise ValueError("unknown contour")
    direction = curve(f, w, 3)
    scale = np.clip(
        1 - 0.13 * np.maximum(0, np.abs(np.gradient(direction)) - 1), 0.50, 1.0
    )
    tick = np.arange(len(q)) * 2 + 1
    voice = np.sqrt(w) * w
    move = move * voice * scale
    for rise in base.short_questions(t, h, d, tick, w):
        r = curve(rise, w, 3) * 0.52
        move += r * voice
        gain += np.maximum(0.28 * r * voice, 0)
    move = np.clip(move, np.minimum(-0.05, -6.4 - f), np.maximum(0.05, 5.4 - f))
    return move, gain


def adjust(dlg, t, h, d, c, z, selected, *, mode, style, model):
    if mode == "clock" or not selected:
        return c, z
    q = dlg.estimate(c)
    move, gain = shift(t, h, d, q, style, model, mode)
    return project(dlg, q, move, gain, c, z, limit=1.25)
