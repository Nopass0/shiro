"""Small request classifier for the token planner. No parameter rendering."""

from __future__ import annotations

import numpy as np

from .plan_tokens import NUM_BUCKETS, QUERY_LEN, Goal
from .policy import softmax


class Request:
    def __init__(self, path):
        with np.load(path, allow_pickle=False) as f:
            self.w = {k: f[k].astype(np.float32, copy=False) for k in f.files}
        self.lex = "tokens.weight" in self.w
        self.semantic = "avg" in self.w
        self.joint = "mix.weight" in self.w
        if (
            not self.lex
            and not self.semantic
            or self.joint != (self.lex and self.semantic)
        ):
            raise ValueError("incomplete request model")
        shapes = {}
        if self.lex:
            shapes.update(
                {
                    "tokens.weight": (NUM_BUCKETS, 40),
                    "lex.weight": (112, 40),
                    "head_l.weight": (len(Goal), 112),
                }
            )
        if self.semantic:
            shapes.update(
                {
                    "avg": (312,),
                    "std": (312,),
                    "sem.weight": (112, 312),
                    "head_s.weight": (len(Goal), 112),
                }
            )
        if self.joint:
            shapes["mix.weight"] = (len(Goal), 336)
        for key, shape in list(shapes.items()):
            if key.endswith(".weight") and key != "tokens.weight":
                shapes[key[:-6] + "bias"] = (shape[0],)
        if set(shapes) != set(self.w) or any(
            self.w[key].shape != shape or not np.isfinite(self.w[key]).all()
            for key, shape in shapes.items()
        ):
            raise ValueError("invalid request weights")
        if self.semantic and (self.w["std"] <= 0).any():
            raise ValueError("invalid request scale")
        if self.lex and self.w["tokens.weight"][0].any():
            raise ValueError("padding must be zero")

    def forward(self, ids, features=None):
        w = self.w

        def linear(v, layer):
            return v @ w[layer + ".weight"].T + w[layer + ".bias"]

        def branch(vec, layer):
            x = vec - vec.mean(-1, keepdims=True)
            x /= np.sqrt((x * x).mean(-1, keepdims=True) + 1.0e-5)
            y = linear(x, layer)
            return y / (1.0 + np.exp(np.clip(-y, -60, 60)))

        q = np.atleast_2d(ids)
        if (
            q.ndim != 2
            or q.shape[1] != QUERY_LEN
            or q.dtype.kind not in "iu"
            or (q < 0).any()
            or (q >= NUM_BUCKETS).any()
        ):
            raise ValueError("invalid request tokens")
        if self.lex:
            x = branch(w["tokens.weight"][q].sum(1), "lex")
            left = linear(x, "head_l")
            if not self.semantic:
                return softmax(left)
        feat = np.atleast_2d(features)
        if (
            feat.shape != (q.shape[0], 312)
            or feat.dtype.kind != "f"
            or not np.isfinite(feat).all()
        ):
            raise ValueError("invalid request features")
        y = branch((feat.astype(np.float32, copy=False) - w["avg"]) / w["std"], "sem")
        right = linear(y, "head_s")
        if not self.lex:
            return softmax(right)
        pair = np.concatenate((x, y, x * y), -1)
        return softmax(linear(pair, "mix") + 0.35 * (left + right))
