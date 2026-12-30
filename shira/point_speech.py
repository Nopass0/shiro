"""Spoken caption hints. No OS input, chat routing or automatic execution.

One shot. Candidate captions come solely from the current window pixels.
The model may reject an absent target or a near-duplicate. Only return
normalized geometry to a dedicated read-only consumer.
"""

from __future__ import annotations

import base64
import binascii
import re
from dataclasses import dataclass

import numpy as np

from .memory import sensitive
from .one_value import YO, E, edits, fold, score_ctc
from .race_ear import trim_outer_spaces
from .slot_ear import lattice

CUES = ("покажи", "где", "найди")
PLAIN = re.compile("[а-яё]{1,25}(?: [а-яё]{1,25}){0,3}")
BAD = re.compile(
    r"\b(?:ни|не|нет|или|затем|сначала|вместо|кроме|давай|первый|последний|похож\w*|потом|везде|далее|еще|тоже|стоп|постой|отмена|отмени|хватит|погоди|забудь|перестань|нажми|нажать|клик\w*|удали|сотри|введи|отправь|запусти|запиши|закрой|открой|сделай|скопируй|перенеси|сохрани|отключи)\b"
)
MAX_WORDS = 48
MAX_ROWS = 18


def label(s):
    if not isinstance(s, str):
        return ""
    z = fold(" ".join(s.lower().split()))
    if not 2 <= len(z) <= 35 or not PLAIN.fullmatch(z) or sensitive(z) or BAD.search(z):
        return ""
    return z


def request(s):
    if not isinstance(s, str) or not 5 <= len(s) <= 44 or s != s.lower():
        return None
    head, _, body = fold(s).partition(" ")
    if (
        head not in CUES
        or not label(body)
        or label(body) != body
        or any(z in CUES for z in body.split())
    ):
        return None
    return head, body


def encode(s, rows):
    if not request(s) or not rows or len(rows) > MAX_ROWS:
        return None
    if any(
        not isinstance(x, np.ndarray) or x.shape != (10, 35) or x.dtype.kind != "f"
        for x in rows
    ):
        return None
    x = np.concatenate(rows)
    if lattice(s, x) is None:
        return None
    return base64.b64encode(x.astype("<f2").tobytes()).decode("ascii")


def decode(s, payload):
    if (
        not request(s)
        or not isinstance(payload, str)
        or not 900 <= len(payload) <= 16800
    ):
        return None
    try:
        b = base64.b64decode(payload, validate=True)
    except (ValueError, binascii.Error):
        return None
    if not 700 <= len(b) <= MAX_ROWS * 700 or len(b) % 700:
        return None
    x = np.frombuffer(b, "<f2").reshape(-1, 35).astype("f")
    return x if lattice(s, x) is not None else None


@dataclass
class Shortlist:
    names: tuple[str, ...]
    ranks: np.ndarray
    features: np.ndarray
    heard: str


def shortlist(raw, logp, labels):
    pair = request(raw)
    if pair is None or not 1 <= len(labels) <= MAX_WORDS:
        return None
    stream = lattice(raw, logp)
    if stream is None:
        return None
    x, points = stream
    if len(x) > MAX_ROWS * 10:
        return None
    y = trim_outer_spaces(x)
    if y is None:
        return None
    y[:, E] = np.logaddexp(y[:, E], y[:, YO])
    y[:, YO] = -np.inf
    cue, body = pair
    first = len(cue) + 1
    seq = fold(raw)
    remaining = []
    for i, candidate in enumerate(labels):
        w = label(candidate)
        if not w or abs(len(w) - len(body)) > max(4, len(body) // 2):
            continue
        changes = edits(body, w)
        if changes <= max(3, min(7, (len(w) + 2) // 2)):
            remaining.append((changes, w, i))
    if not remaining:
        return None
    remaining.sort()
    if len(remaining) > 24 and remaining[23][0] == remaining[24][0]:
        return None
    names = tuple(r[1] for r in remaining[:24])
    idx = np.asarray([r[2] for r in remaining[:24]], "i")
    phrases = tuple(cue + " " + w for w in names) + (seq,)
    odds = score_ctc(y, phrases)
    if not np.isfinite(odds[-1]):
        return None
    gap = np.maximum(-128.0, odds[:-1] - odds[-1])
    ent = -(x * np.exp(x)).sum(1)
    top = np.partition(x[points[first:]], -2, axis=1)[:, -2:]
    margin = top[:, 1] - top[:, 0]
    body_indices = points[first:]
    near = body_indices[0]
    beyond = body_indices[-1] + 1
    global_features = [
        min(len(labels), 24),
        len(names),
        len(body),
        len(body.split()),
        len(x),
        float(cue == "найди"),
        float(cue == "где"),
        float(cue == "покажи"),
        top[:, 1].mean(),
        top[:, 1].min(),
        margin.mean(),
        margin.min(),
        ent[near:beyond].mean(),
        ent[body_indices].mean(),
        ent.max(),
        x[points[first - 1]].max(),
        x[points[:first]].max(1).mean(),
        float(np.mean(margin < 0.5)),
        top[0, 1],
        top[-1, 1],
    ]
    features = []
    for i, (cost, w, _) in enumerate(remaining[:24]):
        score = gap[i]
        rival = max((float(s) for j, s in enumerate(gap) if j != i), default=-80.0)
        other = min((c for j, (c, _, _) in enumerate(remaining) if i != j), default=8)
        pre = 0
        for a, b in zip(body, w):
            if a != b:
                break
            pre += 1
        features.append(
            [
                score,
                score / len(w),
                score / len(body),
                min(score - rival, 32),
                score - gap.max(),
                float(cost == 0),
                float(cost == 1),
                float(cost == 2),
                float(cost >= 3),
                cost,
                cost / len(w),
                cost / len(body),
                cost - min(8, other),
                len(w),
                len(w.split()),
                abs(len(w) - len(body)),
                abs(w.count(" ") - body.count(" ")),
                float(w[0] == body[0]),
                float(w[-1] == body[-1]),
                pre / len(w),
                float(body.startswith(w)),
                float(w.startswith(body)),
                float(body.endswith(w)),
                float(w.endswith(body)),
                *global_features,
            ]
        )
    return Shortlist(names, idx, np.asarray(features, "f"), body)


def distribution(a, state):
    x = np.clip((a.features - state["mean"]) / state["scale"], -4, 4)
    o = x @ state["0.weight"].T + state["0.bias"]
    if "3.weight" in state:
        o = o / (1 + np.exp(-np.clip(o, -40, 40)))
        o = o @ state["3.weight"].T + state["3.bias"]
    z = np.append(o[:, 0].astype(np.float64), 0.0)
    v = np.exp(z - z.max())
    v /= v.sum()
    return v


def choose(a, state, threshold):
    if a is None:
        return None
    p = distribution(a, state)
    i = int(np.argmax(p))
    if i == len(a.names) or p[i] < threshold or a.names.count(a.names[i]) != 1:
        return None
    if a.heard in a.names and a.heard != a.names[i]:
        return None
    return int(a.ranks[i]), float(p[i])


class PointSpeech:
    def __init__(self, path):
        with np.load(path, allow_pickle=False) as source:
            state = {k: source[k].astype("f") for k in source.files}
        shapes = {"mean": (44,), "scale": (44,), "threshold": (1,)}
        if "3.weight" in state:
            shapes.update(
                {
                    "0.weight": (20, 44),
                    "0.bias": (20,),
                    "3.weight": (1, 20),
                    "3.bias": (1,),
                }
            )
        else:
            shapes.update({"0.weight": (1, 44), "0.bias": (1,)})
        if (
            set(shapes) != set(state)
            or any(
                state[k].shape != shape or not np.isfinite(state[k]).all()
                for k, shape in shapes.items()
            )
            or state["scale"].min() < 0.05
            or not 0.5 <= float(state["threshold"][0]) <= 1
        ):
            raise ValueError("caption ranker")
        self.state = state
        self.threshold = float(state["threshold"][0])

    def pick(self, raw, x, labels):
        return choose(shortlist(raw, x, labels), self.state, self.threshold)


# These are the only literal commands that may cross the boundary without a
# lattice, and the consumer can only guide within this one selected window.
GUIDE = frozenset(
    (
        "где цель",
        "где рамка",
        "скажи где",
        "подскажи где",
        "покажи стрелкой",
        "покажи на окне",
        "отметь стрелкой",
        "покажи стрелку",
        "увеличь фрагмент",
        "приблизь",
        "покажи крупнее",
        "покажи лупу",
    )
)


def reply(serial, nonce, raw, rows, overlong):
    answer = {"event": "pointed", "id": serial, "nonce": nonce}
    if not overlong:
        if raw in GUIDE:
            answer["guide"] = raw
        elif (payload := encode(raw, rows)) is not None:
            answer.update(raw=raw, data=payload)
    return answer
