"""Masked block inference without a training framework, one or two reverse passes."""

from __future__ import annotations

import numpy as np

from .draft_data import END, PAD, TOP, H, K
from .policy import softmax


def ranking(scores, k=TOP):
    # Restrict controls before selecting top-k.
    vals = scores[: END + 1].copy()
    vals[PAD:END] = -np.inf
    threshold = vals.max() - 11.0
    candidates = np.flatnonzero(vals > threshold)
    if len(candidates) < k:
        indices = np.argpartition(vals, -k)[-k:]
    elif len(candidates) > k:
        indices = candidates[np.argpartition(vals[candidates], -k)[-k:]]
    else:
        indices = candidates
    indices = indices[np.argsort(-vals[indices], kind="stable")]
    return indices, vals[indices] - vals[indices[0]]


def act(x):
    return x / (1 + np.exp(np.clip(-x, -70.0, 70.0)))


class Draft:
    def __init__(self, path):
        with np.load(path, allow_pickle=False) as f:
            self.map = f["encode"]
            self.tokens = f["decode"]
            self.w = {
                k: f[k].astype(np.float32) for k in f if k not in ("encode", "decode")
            }
        if (
            len(self.map) != 248320
            or self.map[END] != 2
            or np.min(self.map) < 0
            or np.max(self.map) >= len(self.tokens)
        ):
            raise ValueError("wrong vocabulary")
        if not all(np.isfinite(v).all() for v in self.w.values()):
            raise ValueError("invalid parameters")

    def predict(self, ids, logp, current, passes=2):
        w = self.w

        def linear(x, name):
            return x @ w[name + ".weight"].T + w[name + ".bias"]

        def norm(x, name):
            return (
                (x - x.mean(-1, keepdims=True))
                / np.sqrt(x.var(-1, keepdims=True) + 1.0e-5)
            ) * w[name + ".weight"] + w[name + ".bias"]

        tokens = w["w.weight"][ids]
        ctx, options = tokens[:H], tokens[H:]
        summary = linear(ctx, "recency").reshape(-1)
        v = (options * softmax(logp)[:, None]).sum(0)
        z = norm(
            act(
                linear(
                    np.concatenate(
                        (
                            summary,
                            ctx[-1],
                            options[0],
                            options[1],
                            v,
                            logp.clip(-10.0, 0.0) * 0.1,
                        )
                    ),
                    "head.0",
                )
            ),
            "head.2",
        )
        z = z + linear(act(linear(z, "ff.0")), "ff.2")
        trace = []
        fixed = np.zeros(K - 1, dtype=np.float32)
        for i in range(passes):
            x = linear(np.concatenate((z, w["w.weight"][current].flatten())), "z")
            x = norm(x + linear(act(linear(x, "u.0")), "u.2"), "scale")
            slot = linear(x, "blocks").reshape(K - 1, -1)
            scores = linear(norm(slot + w["bias"], "ln"), "out")
            prob = softmax(scores)
            conf = prob.max(-1)
            pred = prob.argmax(-1)
            if i == passes - 1:
                chosen = current[1:] == 0
            else:
                chosen = np.zeros(K - 1, bool)
                chosen[int(np.where(current[1:] == 0, conf, -1.0).argmax())] = True
            current[1:][chosen] = pred[chosen]
            fixed[chosen] = conf[chosen]
            trace.append((int(chosen.sum()), float(conf[chosen].min())))
        return current, fixed, trace

    def propose(self, history, logits, first, passes=2, min_conf=0.25):
        idx, p = ranking(logits)
        source = (H - len(history)) * [PAD] + history[-H:]
        ids = self.map[np.concatenate((source, idx))]
        current = np.zeros(K, np.int64)
        current[0] = self.map[first]
        tokens, conf, trace = self.predict(ids, p, current, passes)
        proposal = []
        for j, score in zip(tokens[1:], conf):
            if j < 2 or score < min_conf:
                break
            t = int(self.tokens[j])
            if not 0 <= t < PAD:
                break
            proposal.append(t)
        return proposal, trace


def verified_prefix(suffix, predicted):
    """Keep a consecutive prefix only. The rest of the sampled block is invalid."""
    if len(predicted) < len(suffix):
        raise ValueError("missing verifier predictions")
    for i, q in enumerate(suffix):
        if int(q) != int(predicted[i]):
            return i
    return len(suffix)
