"""Optional CPU dialogue encoder. A prior is one of 23 integers, never text."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .reply_tokens import TAGS, TOPICS

GRAPH = "situations.onnx"
DIM = len(TAGS)
SUBJECTS = len(TOPICS)
TOKENS = 54


@dataclass(frozen=True)
class Reading:
    label: int
    mass: float
    skip_gap: float
    relevant: float
    follows: float
    old: float
    anchor: float


def combine(logits, old, gate, topic):
    # Classify in log space. Limit the influence of an extreme response
    # from the linear head; it was trained on much shorter commands.
    if logits.shape != (DIM + 2,) or old.shape != (DIM,):
        return
    if (
        not np.isfinite(logits).all()
        or not np.isfinite(old).all()
        or not np.isfinite(gate)
    ):
        return
    relevant, follows = map(float, logits[-2:])
    z = logits[:DIM].astype(np.float64)
    z += np.clip(0.32 * old, -1.6, 1.6)
    if topic >= 0:
        z[SUBJECTS:-1] += np.clip(0.22 * follows, -0.6, 1.4)
    tag = int(np.argmax(z[:-1]))
    delta = z - z[tag]
    return Reading(
        tag,
        1.0 / float(np.exp(delta.clip(-80, 80)).sum()),
        float(-delta[-1]),
        relevant,
        follows,
        float(gate),
        float(old[tag] - old[-1]),
    )


def accept(reading, topic, strict=False):
    """Reserve uncertain turns for a general language model when available."""
    r = reading
    linked = topic >= 0 and r.label >= SUBJECTS
    return (
        r.mass >= (0.58 if strict else 0.25 if linked else 0.29)
        and r.skip_gap >= (2.25 if strict else 0.6)
        and r.relevant >= (2.8 if strict else 0.65)
        and (
            r.old >= (-0.15 if strict else -3.1)
            or (
                r.old >= (-3.1 if strict else -5.0)
                and r.relevant >= (9.0 if strict else 6.0)
                and r.mass >= (0.93 if strict else 0.78)
                and r.skip_gap >= (5.5 if strict else 2.0)
            )
        )
    )


class Situations:
    @classmethod
    def open(cls, models, encoder):
        from .ocr import session

        path = Path(models) / GRAPH
        if not path.is_file() or not callable(getattr(encoder, "tokenize", None)):
            return
        try:
            if not 1_000_000 <= path.stat().st_size <= 4_000_000:
                return
            net = session(path, 1)
            names = [e.name for e in net.get_inputs()]
            if names not in [["x", "mask", "prior"], ["x", "mask"]]:
                return
            out = net.get_outputs()
            if len(out) != 1 or out[0].name != "scores" or out[0].shape[-1] != DIM + 2:
                return
            return cls(encoder, net, "prior" in names)
        except Exception:
            # ORT reports a different exception type for each kind of
            # invalid or unsupported graph. Old client assets remain usable.
            return

    def __init__(self, encoder, net, history):
        self.encoder = encoder
        self.net = net
        self.history = history

    def predict(self, text, topic):
        if type(topic) is not int or not -1 <= topic < SUBJECTS:
            return
        ids = self.encoder.tokenize([text])
        if not 2 < ids.shape[1] <= TOKENS:
            return
        h = self.encoder
        data = {
            "x": h.table[ids].astype(np.float32) * h.scale[ids],
            "mask": (ids != 0).astype(np.float32),
        }
        if self.history:
            data["prior"] = np.asarray([topic + 1], dtype=np.int64)
        logits = self.net.run(["scores"], data)[0]
        if logits.shape == (1, DIM + 2) and np.isfinite(logits).all():
            return logits[0]
