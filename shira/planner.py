"""Small non-autoregressive plan decoder. No string decoding or sampling here."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .plan_tokens import HISTORY, NUM_BUCKETS, OFFSETS, QUERY_LEN, SLOTS, Op
from .policy import softmax


@dataclass(frozen=True)
class Plan:
    goals: np.ndarray
    pairs: np.ndarray
    confidence: np.ndarray
    vectors: np.ndarray


class Planner:
    def __init__(self, path):
        with np.load(path, allow_pickle=False) as f:
            self.w = dict(f)

    def infer(self, query, state, history):
        """Three integer arrays in, numeric opcodes and reference IDs out."""
        q = np.atleast_2d(query)
        s = np.atleast_2d(state)
        h = np.atleast_2d(history)
        if not (
            q.shape == (len(s), QUERY_LEN)
            and s.shape[1] == len(SLOTS)
            and h.shape == (len(s), HISTORY)
        ):
            raise ValueError("incompatible token shape")
        if not all(a.dtype.kind in "iu" for a in [q, s, h]) or any(
            np.any(a < 0) or np.any(a >= limit)
            for a, limit in [(q, NUM_BUCKETS), (s, SLOTS), (h, len(Op))]
        ):
            raise ValueError("invalid token id")
        w = self.w

        def linear(x, k):
            return x @ w[k + ".weight"].T + w[k + ".bias"]

        def silu(x):
            return x / (1 + np.exp(np.clip(-x, -80, 80)))

        def norm(x):
            return (x - x.mean(-1, keepdims=True)) / np.sqrt(
                x.var(-1, keepdims=True) + 1e-5
            )

        vec = w["query.weight"][q].sum(1) / np.sqrt(
            np.maximum(1, (q != 0).sum(1, keepdims=True))
        ).astype(np.float32)
        text = silu(linear(norm(vec), "read"))
        mem = w["actions.weight"][h].reshape(len(q), -1)
        obs = w["states.weight"][s.astype(np.int64) + OFFSETS].reshape(len(q), -1)
        z = silu(linear(np.concatenate([text, obs, mem], -1), "merge"))
        z = norm(z + silu(linear(z, "mix")))
        goals = softmax(linear(z, "goal"))
        raw = linear(z, "decode").reshape(len(z), w["pos"].shape[0], -1)
        x = silu(raw + w["pos"])
        y = silu(linear(x, "ff")) + x
        op = softmax(linear(y, "op"))
        ref = softmax(linear(y, "ref"))
        pairs = np.stack((op.argmax(-1), ref.argmax(-1)), axis=-1)
        confidence = np.minimum(op.max(-1), ref.max(-1))
        return Plan(
            goals,
            pairs,
            confidence,
            text / np.maximum(1e-8, np.linalg.norm(text, axis=1, keepdims=True)),
        )
