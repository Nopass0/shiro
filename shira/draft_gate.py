"""Small CPU policy for deciding when to spend a masked reverse pass.

Only public training priors, the current token and the visible history enter
this policy. The verifier remains the sole authority for text emission.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .draft_data import PAD, H
from .policy import softmax

N_HIDDEN = 24
N_ANCHOR = 96
N_FEATURE = 30


def features(short, scores, anchor_map):
    ids = short[:, :H]
    top = short[:, H:]
    prob = softmax(scores)
    recent = ids[:, -4:]

    def known(x):
        return (x >= 3).astype("f")

    columns = np.concatenate(
        [
            np.clip(scores[:, 1:7], -12, 0) * 0.1,
            prob[:, :3],
            prob[:, [0]] - prob[:, [1]],
            -np.sum(prob * np.log(np.maximum(prob, 1e-9)), axis=1, keepdims=True) * 0.3,
            known(recent),
            known(top[:, :4]),
            (recent[:, -1:] == top[:, :1]).astype("f"),
            known(anchor_map[:, None]),
            (top[:, :1] == anchor_map[:, None]).astype("f"),
            np.log1p(anchor_map[:, None].astype("f")) / 9.0,
            np.log1p(np.maximum(0, recent.astype("f"))) / 9.0,
            (known(top) * prob).sum(1, keepdims=True),
            np.mean(known(ids), 1, keepdims=True),
            np.sum((ids == anchor_map[:, None]).astype("f"), axis=1, keepdims=True)
            / 4.0,
        ],
        -1,
    )
    return columns.astype("f")


def compose(ids, scores, anchors, table):
    signals = features(ids, scores, anchors)
    return np.concatenate([signals, table[anchors], table[ids[:, H - 1]]], axis=1)


class Gate:
    def __init__(self, path):
        with np.load(Path(path), allow_pickle=False) as f:
            required = {
                "mean": (N_FEATURE + 2 * N_ANCHOR,),
                "inv": (N_FEATURE + 2 * N_ANCHOR,),
                "weight": (N_HIDDEN, N_FEATURE + 2 * N_ANCHOR),
                "bias": (N_HIDDEN,),
                "head": (3, N_HIDDEN),
                "base": (3,),
                "settings": (4,),
            }
            if set(f.files) != set(required):
                raise ValueError("bad draft gate layout")
            for tag, size in required.items():
                val = np.array(f[tag], dtype="f")
                if val.shape != size or not np.isfinite(val).all():
                    raise ValueError("bad draft gate weight")
                setattr(self, tag, val)
            if not (
                np.all(self.inv > 0)
                and np.all((self.settings >= 0) & (self.settings <= 1))
            ):
                raise ValueError("bad draft gate scaling")

    def predict(self, x):
        h = np.clip((x - self.mean) * self.inv, -6.0, 6.0) @ self.weight.T + self.bias
        return 1.0 / (
            1.0 + np.exp(np.clip(-(np.tanh(h) @ self.head.T + self.base), -40.0, 40.0))
        )

    def allow(self, ids, p, anchor, weights):
        x = compose(ids[None, :], p[None, :], np.array([anchor], np.int32), weights)
        return bool(self.predict(x)[0, 0] >= self.settings[0])

    def propose(self, net, history, logits, first, limit=3):
        from .draft import ranking

        if limit < 1 or first < 0 or first >= PAD or net.map[first] <= 2:
            return [], []
        idx, p = ranking(logits)
        source = (H - len(history)) * [PAD] + history[-H:]
        ids = net.map[np.concatenate((source, idx))]
        current = np.array([net.map[first], 0, 0, 0], dtype=np.int64)
        if not self.allow(ids, p, current[0], net.w["w.weight"]):
            return [], []
        tokens, conf, trace = net.predict(ids, p, current, 1)
        result = []
        for tok, cut, score in zip(tokens[1:], self.settings[1:], conf, strict=True):
            if tok <= 2 or score < cut:
                break
            val = int(net.tokens[tok])
            if not 0 <= val < PAD:
                break
            result.append(val)
            if len(result) >= limit:
                break
        return result, trace
