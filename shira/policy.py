"""Pure NumPy execution of the learned action policy, for small Windows machines."""

from __future__ import annotations
from pathlib import Path
import numpy as np
from .language import hash_ids, OPS, matrix, extract


def softmax(x):
    y = np.exp(x - x.max(axis=-1, keepdims=True))
    return y / y.sum(axis=-1, keepdims=True)


def relu(x):
    return np.maximum(x, 0)


class Policy:
    def __init__(self, path):
        with np.load(path, allow_pickle=False) as weights:
            self.w = dict(weights)

    def predict(self, ids):
        w = self.w
        e = w["embed.weight"][ids]
        mask = (ids != 0)[..., None]
        pooled = (e * mask).sum(-2) / np.sqrt(np.maximum(mask.sum(-2), 1)).astype(
            np.float32
        )
        h = relu(pooled @ w["intent.0.weight"].T + w["intent.0.bias"])
        return softmax(h @ w["intent.2.weight"].T + w["intent.2.bias"])

    def intent(self, text):
        p = self.predict(np.asarray(hash_ids(text)))
        i = int(p.argmax())
        return extract(OPS[i], text), float(p[i])

    def rank(self, x):
        w = self.w
        h = relu(x @ w["ref.0.weight"].T + w["ref.0.bias"])
        h = relu(h @ w["ref.2.weight"].T + w["ref.2.bias"])
        return (h @ w["ref.4.weight"].T + w["ref.4.bias"])[..., 0]

    def point(self, target, nodes, command=""):
        if not nodes:
            return None, 0.0
        scores = self.rank(matrix(target, nodes, command))
        keep = np.array([n.enabled and not n.sensitive for n in nodes])
        if not keep.any():
            return None, 0.0
        probs = softmax(np.where(keep, scores, -np.inf))
        i = int(probs.argmax())
        return i, float(probs[i])
