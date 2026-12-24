"""Incremental planner driven by goal ids, observation codes and operation ids.

The caller keeps the request bytes and slots. A fresh observation only requires
one new forward pass over the bounded numeric state.
"""

import numpy as np

from .plan_tokens import (
    HISTORY,
    HORIZON,
    OFFSETS,
    SLOTS,
    Goal,
    Op,
    decode_steps,
    events,
)
from .policy import softmax
from .workflows import oracle


class Stepper:
    def __init__(self, path):
        with np.load(path, allow_pickle=False) as f:
            self.w = dict(f)

    def predict(self, goals, state, history):
        g = np.atleast_1d(goals)
        s = np.atleast_2d(state)
        h = np.atleast_2d(history)
        if (
            g.ndim != 1
            or s.shape != (len(g), len(SLOTS))
            or h.shape != (len(g), HISTORY)
        ):
            raise ValueError("incompatible state or history")
        if not all(a.dtype.kind in "iu" for a in (g, s, h)) or any(
            np.any(a < 0) or np.any(a >= limit)
            for a, limit in [(g, len(Goal)), (s, SLOTS), (h, len(Op))]
        ):
            raise ValueError("invalid numeric plan token")
        w = self.w

        def linear(x, k):
            return x @ w[k + ".weight"].T + w[k + ".bias"]

        def act(x):
            return x / (1 + np.exp(np.clip(-x, -60, 60)))

        x = np.concatenate(
            (
                w["goals.weight"][g],
                w["states.weight"][s + OFFSETS].reshape(len(g), -1),
                w["events.weight"][h].reshape(len(g), -1),
            ),
            axis=-1,
        )
        z = act(linear(x, "reduce"))
        z += act(linear(z, "refine"))
        z = (z - z.mean(-1, keepdims=True)) / np.sqrt(z.var(-1, keepdims=True) + 1.0e-5)
        y = act(linear(z, "read").reshape(len(g), HORIZON, -1))
        a, b = softmax(linear(y, "action")), softmax(linear(y, "pointer"))
        return np.stack([a.argmax(-1), b.argmax(-1)], -1), np.minimum(
            a.max(-1), b.max(-1)
        )

    def plan(self, goal, state, history):
        ids, conf = self.predict(int(goal), state.encode(), events(history))
        try:
            proposal = decode_steps(ids[0])
        except ValueError:
            proposal = ()
        # Fail closed when a proposal exceeds its capability, misses a precondition,
        # or points at a slot the user didn't supply.
        allowed = oracle(goal, state, history)
        ok = bool(proposal and proposal == allowed)
        return (
            (proposal if ok else allowed),
            ok,
            float(conf[0, : len(allowed) + 1].min()),
        )
