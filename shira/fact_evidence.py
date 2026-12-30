"""Three mutually exclusive outputs from the same small span model.

An inert extra context position represents a revoked fact. It has no offset
in the user's text and can never be read back or passed to an action.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .span_reader import Evidence, Window, arrays, rank, windows

MODEL = "recollect_edit.onnx"


@dataclass(frozen=True)
class Decision:
    hit: Evidence | None
    changed: float


def insert(tok, w):
    index = w.start
    token = tok.token_to_id("[MASK]")
    if token is None:
        raise ValueError("Missing edit position")
    return Window([*w.ids[:index], token, *w.ids[index:]], index, [(0, 0), *w.offsets])


def decide(text, w, y):
    if len(w.offsets) < 2 or w.offsets[0] != (0, 0):
        raise ValueError("Missing virtual edit token")
    if not np.isfinite(y).all():
        return None
    # Remove the artificial position from the grid of legal spans.
    source = Window(w.ids, w.start + 1, w.offsets[1:])
    literal = rank(text, [source], [y])
    change = float(y[w.start].sum() - y[0].sum())
    margin = change - max(0, literal.score if literal else 0)
    if literal:
        from dataclasses import replace

        literal = replace(literal, score=literal.score - max(0, change))
    return Decision(literal, margin)


def predict(reader, q, body, cancel=lambda: False):
    if cancel() or len(q) > 200 or len(body) > 200:
        return None
    prepared = windows(reader.tok, q, body)
    if len(prepared) != 1 or len(prepared[0].offsets) > 64:
        return None
    w = insert(reader.tok, prepared[0])
    ids, segment = arrays([w])
    features = reader.table[ids].astype(np.float32) * reader.scale[ids]
    if cancel():
        return None
    result = reader.model.run(
        None, {"x": features, "segment": segment, "mask": (ids != 0).astype(np.float32)}
    )[0]
    return None if cancel() else decide(body, w, result[0])
