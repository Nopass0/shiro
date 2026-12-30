"""Parallel, typed reply tokens. No strings, device events or action vocabulary."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

TOPICS = (
    "work",
    "many",
    "decision",
    "mistake",
    "conflict",
    "tired",
    "distraction",
    "win",
    "speech",
    "worry",
    "lonely",
    "sad",
    "sleep",
    "opinion",
    "drawing",
    "exam",
    "focus",
    "game",
    "writing",
    "progress",
    "boredom",
    "skill",
)
MOVES = ("open", "next", "easier", "other", "doubt", "why", "listen", "done", "thanks")
TAGS = (*TOPICS, *("@" + s for s in MOVES[1:]), "skip")
# 0 ... 6 are different phrases for each topic. Later tokens cover situations
# in which changing course matters more than continuing the previous subject.
BODIES = (
    "first",
    "then",
    "simple",
    "variant",
    "risk",
    "reason",
    "success",
    "second",
    "listen",
    "stay",
    "welcome",
    "question",
    "follow",
    "reduce",
    "clarify",
    "another",
    "listen_more",
    "support",
    "acknowledge",
    "justify",
    "continue",
)
PREFACES = (
    "none",
    "own",
    "got",
    "bright",
    "gentle",
    "serious",
    "choice",
    "warm",
    "ready",
)
ENDS = ("none", "ask", "reply")
STYLES = ("neutral", "calm", "bright")
LENGTHS = ("short", "normal", "long")
VOCABS = (TOPICS, MOVES, BODIES, PREFACES, ENDS)
SIZES = tuple(map(len, VOCABS))
WIDTH = sum(SIZES)
CONDITION = sum(
    (
        len(TAGS) - 1,
        len(TOPICS) + 1,
        len(BODIES) + 1,
        len(STYLES),
        len(LENGTHS),
        len(MOVES) + 1,
        4,
    )
)
IN = CONDITION + WIDTH
T, M, B, H, E = range(5)
OFFSET = np.cumsum((0, *SIZES))[:-1]
BODY = {k: i for i, k in enumerate(BODIES)}


@dataclass(frozen=True)
class Thread:
    topic: int = -1
    body: int = -1
    move: int = -1
    quiet: bool = False
    alternate: bool = False
    second: bool = False
    asked: bool = False


def next_thread(previous, row):
    topic, move, body, _, end = map(int, row)
    if move == 0 or previous.topic != topic:
        previous = Thread()
    return Thread(
        topic,
        body,
        move,
        MOVES[move] == "listen"
        or (previous.quiet and MOVES[move] in ("done", "thanks", "doubt", "next")),
        previous.alternate or body == BODY["variant"],
        previous.second or body == BODY["second"],
        previous.asked or (end == 1),
    )


def cue(tag, prior, style, length):
    if not 0 <= tag < len(TAGS) - 1:
        raise ValueError("not a conversation token")
    a = np.zeros(CONDITION, np.float32)
    start = 0
    for ix, size in [
        (tag, len(TAGS) - 1),
        (prior.topic + 1, len(TOPICS) + 1),
        (prior.body + 1, len(BODIES) + 1),
        (style, len(STYLES)),
        (length, len(LENGTHS)),
        (prior.move + 1, len(MOVES) + 1),
    ]:
        if not 0 <= ix < size:
            raise ValueError("context token out of range")
        a[start + ix] = 1
        start += size
    a[start:] = (prior.quiet, prior.alternate, prior.second, prior.asked)
    return a


def sigmoid_linear(x):
    return x / (1 + np.exp(np.clip(-x, -40, 40)))


class Refiner:
    """A single small residual MLP, reused to fill all five discrete slots."""

    def __init__(self, arrays):
        self.layers = []
        h = 160
        for name, i, o in (("stem", IN, h), ("inner", h, h), ("out", h, WIDTH)):
            a, b = arrays[name + "_weight"], arrays[name + "_bias"]
            if (
                a.shape != (i, o)
                or b.shape != (o,)
                or a.dtype != np.float32
                or b.dtype != np.float32
                or not np.isfinite(a).all()
                or not np.isfinite(b).all()
            ):
                raise ValueError("unexpected reply projection")
            self.layers.append((a, b))

    def project(self, data):
        (w, b), (f, g), (u, v) = self.layers
        x = sigmoid_linear(data @ w + b)
        x = x + sigmoid_linear(x @ f + g)
        return x @ u + v

    def decode(self, c, passes=3, trace=None):
        if (
            c.shape != (CONDITION,)
            or not np.isfinite(c).all()
            or passes not in (1, 2, 3)
        ):
            raise ValueError("invalid denoising context")
        x = np.zeros(IN, np.float32)
        x[:CONDITION] = c
        filled = np.zeros(5, bool)
        out = np.full(5, -1, dtype=np.int64)
        scores = np.zeros(5, np.float32)
        for n in {1: (5,), 2: (3, 5), 3: (2, 4, 5)}[passes]:
            logits = self.project(x)
            if not np.isfinite(logits).all():
                return None, 0.0
            mode = np.zeros(5, np.int64)
            prob = np.zeros(5, np.float32)
            for j in range(5):
                s = logits[OFFSET[j] : OFFSET[j] + SIZES[j]]
                k = int(s.argmax())
                mode[j] = k
                prob[j] = 1.0 / np.exp(s - s[k]).sum()
            for j in np.argsort(-prob, kind="stable"):
                if filled[j]:
                    continue
                k = mode[j]
                x[CONDITION + OFFSET[j] + k] = 1
                scores[j] = prob[j]
                out[j] = k
                filled[j] = True
                if filled.sum() >= n:
                    break
            if trace is not None:
                trace.append(
                    {
                        "tokens": out.tolist(),
                        "proposal": mode.tolist(),
                        "confidence": [round(float(z), 5) for z in prob],
                    }
                )
        return out, float(scores.min())
