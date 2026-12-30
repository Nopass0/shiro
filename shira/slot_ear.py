"""Local dictation into an already chosen lesson. Never route or execute speech.

Only literal spans of a single utterance may become editable suggestions.
The visible form supplies the label sequence. No speaker or values are stored.
"""

from __future__ import annotations

import itertools
import re
from dataclasses import dataclass

import numpy as np

from .memory import sensitive
from .race_ear import ALPHABET, BLANK, edits

MAX_FIELDS = 8
REJECT = re.compile(
    r"\b(?:и|или|потом|затем|снова|не|нет|вместо|еще|никак|нельзя|почему|предположим|"
    r"стоп|стой|отмена|отменяй|отмени|остановись|пауза|хватит|подожди|пример|например|"
    r"неправильно|извин\w*|ошиб\w*|исправ\w*|поменя\w*|передум\w*|замени\w*|"
    r"открой|закрой|скачай|скажи|введи|нажми|напиши|впиши|запомни|покажи|ответь|"
    r"вставь|добавь|перейди|запусти|сохрани|печатай|продолж\w*|дали|удали|"
    r"очисти|произнеси|сотри|отправь|подтверди|выполни|значение)\b"
)
FORM_KEY = re.compile("[а-яё]{2,22}(?:[ _][а-яё]{2,20}){0,2}")
PLAIN = re.compile("[а-яё]+(?: [а-яё]+)*")
NAMES = {"имя", "отчество", "город", "фамилия", "страна", "столица", "поселок", "село"}


def fields(labels):
    if not isinstance(labels, (list, tuple)) or not 1 <= len(labels) <= MAX_FIELDS:
        return ()
    result = []
    for key in labels:
        if not isinstance(key, str) or not FORM_KEY.fullmatch(key) or len(key) > 24:
            return ()
        folded = key.replace("_", " ").replace("ё", "е")
        if folded in result or REJECT.search(folded) or sensitive(folded):
            return ()
        result.append(folded)
    return tuple(result)


def valid(raw, keys):
    if not isinstance(raw, str) or not 4 <= len(raw) <= 144 or not PLAIN.fullmatch(raw):
        return False
    return bool(
        keys
        and len(raw.split()) <= 36
        and not sensitive(raw)
        and not REJECT.search(raw.replace("ё", "е"))
    )


def values_ok(values, keys):
    if len(values) != len(keys):
        return False
    for field, value in zip(keys, values, strict=True):
        if not value or len(value) > 68 or not PLAIN.fullmatch(value):
            return False
        if len(value.split()) > (4 if field in NAMES else 6) or sensitive(value):
            return False
        if field in NAMES and any(len(w) < 2 for w in value.split()):
            return False
        if any(" " + k + " " in " " + value.replace("ё", "е") + " " for k in keys):
            return False
    return True


def display(values, keys):
    return [
        v[0].upper() + v[1:] if k in NAMES else v
        for v, k in zip(values, keys, strict=True)
    ]


def exact(raw, labels):
    """Typed invocation and strict text-only comparator."""
    keys = fields(labels)
    if not valid(raw, keys):
        return None
    folded = " " + raw.replace("ё", "е") + " "
    spans = []
    for key in keys:
        token = " " + key + " "
        start = folded.find(token)
        if (
            start < 0
            or folded.find(token, start + 1) >= 0
            or (not spans and start != 0)
        ):
            return None
        spans.append((start, start + len(key) + 1))
    if any(a[1] >= b[0] for a, b in itertools.pairwise(spans)):
        return None
    vals = [
        raw[e : spans[i + 1][0] - 1 if i + 1 < len(spans) else None]
        for i, (_, e) in enumerate(spans)
    ]
    return tuple(vals) if values_ok(vals, keys) else None


@dataclass(frozen=True)
class Evidence:
    raw: str
    keys: tuple
    values: tuple
    features: np.ndarray
    repaired: bool


def lattice(raw, scores):
    """Get the frame with the strongest acoustic evidence for each visible symbol."""
    x = np.asarray(scores)
    if (
        x.dtype.kind != "f"
        or x.ndim != 2
        or x.shape[1] != 35
        or not 10 <= len(x) <= 270
        or not np.isfinite(x).all()
        or x.max() > 0.02
        or x.min() < -1000
    ):
        return None
    x = x.astype("f")
    if np.max(abs(np.exp(x).sum(1) - 1)) > 0.025:
        return None
    seq = x.argmax(1)
    starts = np.flatnonzero(np.r_[True, seq[:-1] != seq[1:]])
    labels = seq[starts]
    stops = np.r_[starts[1:], len(seq)]
    mask = labels < BLANK
    starts, stops, labels = (v[mask] for v in (starts, stops, labels))
    chars = "".join(ALPHABET[i] for i in labels)
    if raw != chars.strip() or len(raw) < 2:
        return None
    lo = len(chars) - len(chars.lstrip())
    hi = lo + len(raw)
    points = np.asarray(
        [
            a + x[a:b, c].argmax()
            for a, b, c in zip(starts[lo:hi], stops[lo:hi], labels[lo:hi], strict=True)
        ]
    )
    return x, points


def markers(raw, key, index):
    compact = key.replace(" ", "")
    n = len(compact)
    budget = min(3, max(1, n // 4))
    letters = raw.replace("ё", "е")
    found = []
    for start in range(1, len(raw) - 1) if index else (0,):
        if letters[start] == " ":
            continue
        # Disallow skipping a full complete word to reach a distant match.
        extra = key.count(" ") + 1
        for stop in range(
            start + max(n - budget, 2),
            min(len(raw) - 1, start + n + budget + extra) + 1,
        ):
            if letters[stop - 1] == " ":
                continue
            chunk = letters[start:stop]
            if chunk.count(" ") > extra:
                continue
            lab = chunk.replace(" ", "")
            if abs(len(lab) - n) > budget:
                continue
            if start and letters[start - 1] != " " and letters[start] != compact[0]:
                continue
            if sum(c not in compact for c in lab) > budget:
                continue
            dist = edits(lab, compact)
            if dist > budget or dist * 2 >= n:
                continue
            spaces = int(start > 0 and letters[start - 1] != " ") + int(
                letters[stop] != " "
            )
            cost = (
                dist
                + 0.54 * spaces
                + 0.37 * abs(key.count(" ") - chunk.count(" "))
                + 0.24 * abs(len(lab) - n)
            )
            found.append((cost, start, stop, dist, spaces))
    return sorted(found)[:14]


def split(raw, keys):
    """Small bounded search over label spans. All other characters stay literal."""
    paths = [(0.0, 0, [], [])]
    for i, key in enumerate(keys):
        choices = markers(raw, key, i)
        stage = []
        for loss, prev, spans, features in paths:
            for add, a, b, dist, spaces in choices:
                if i and (prev >= a or len(raw[prev:a].strip()) < 2):
                    continue
                stage.append(
                    (loss + add, b, spans + [(a, b)], features + [(dist, spaces)])
                )
        paths = sorted(stage)[:24]
        if not paths:
            return None
    best = None
    for loss, _, spans, changes in paths:
        vals = tuple(
            raw[b : spans[i + 1][0] if i + 1 < len(spans) else None].strip()
            for i, (_, b) in enumerate(spans)
        )
        if not values_ok(vals, keys):
            continue
        if best is not None:
            if vals != best[0]:
                return (*best, min(4.0, loss - best[2]))
        else:
            best = (vals, spans, loss, changes)
    return (*best, 4.0) if best else None


def stats(x):
    return [x.mean(), x.std(), x.min(), np.sort(x)[min(len(x) - 1, 1)]]


def evidence(raw, labels, scores):
    """Candidate fields plus 1-D confidence features, never word identities."""
    keys = fields(labels)
    if not valid(raw, keys):
        return None
    capture = lattice(raw, scores)
    if capture is None:
        return None
    x, points = capture
    strict = exact(raw, keys)
    parsed = split(raw, keys)
    if parsed is None:
        return None
    values, spans, cost, changes, margin = parsed
    if strict is not None and strict != values:
        return None
    if strict is None and (cost > 3.25 or margin <= 0.05):
        return None
    # Split CTC rows at the centre of the quiet margin between letters.
    bounds = np.r_[0, (points[:-1] + points[1:] + 1) // 2, len(x)]
    peaks = x[points].max(1)
    pairs = np.partition(x[points], -2, axis=1)
    gaps = np.minimum(pairs[:, -1] - pairs[:, -2], 12)
    entropy = -(np.exp(x) * x).sum(1)
    content = np.ones(len(raw), bool)
    change = np.asarray(changes)
    timings = []
    for i, (start, stop) in enumerate(spans):
        content[start:stop] = False
        after = stop + int(raw[stop] == " ")
        until = spans[i + 1][0] if i + 1 < len(spans) else len(raw)
        if after >= until:
            return None
        score = peaks[after:until]
        tail = points[until - int(raw[until - 1] == " ") - 1]
        timings.append(
            (
                score.mean(),
                score.min(),
                score[0],
                peaks[stop - 1],
                peaks[stop],
                peaks[until - 1],
                entropy[bounds[after] : bounds[until]].mean(),
                points[after] - points[stop - 1],
                x[tail].max(),
            )
        )
    if not content.any() or content.all():
        return None
    nonspace = np.array([c != " " for c in raw])
    inside = content & nonspace
    if not inside.any():
        return None
    interval = entropy[bounds[:-1]]
    weak = np.exp(x[:, BLANK]) * (1.0 - np.exp(x[:, BLANK]))
    quality = np.asarray(timings, dtype=np.float32)
    f = [
        float(strict is None),
        cost,
        margin,
        change[:, 0].sum(),
        change[:, 1].sum(),
        len(keys),
        len(raw) / len(keys),
        len(raw) / len(x),
        sum(len(v.split()) for v in values) / len(keys),
        max(len(v.split()) for v in values),
        min(map(len, values)),
        max(map(len, values)),
        *stats(peaks[inside]),
        *stats(gaps[inside]),
        *stats(peaks[~content]),
        *stats(peaks),
        *stats(gaps),
        *stats(-interval[inside]),
        entropy.mean(),
        entropy.max(),
        weak.mean(),
        np.max(weak),
        np.mean(peaks < -0.1),
        np.mean(peaks < -0.25),
        np.mean(peaks < -0.5),
        np.mean(gaps < 1),
        np.mean(gaps < 0.3),
        *quality.mean(0),
        *quality.min(0),
    ]
    z = np.array(f, dtype=np.float32)
    if z.shape != (63,) or not np.isfinite(z).all():
        raise ValueError(("invalid evidence", z.shape))
    return Evidence(raw, keys, values, z, strict is None)


class Readback:
    """Small abstention model. Input = fixed speech statistics, output = one bit."""

    def __init__(self, path):
        with np.load(path, allow_pickle=False) as source:
            self.w = {k: source[k].astype("f") for k in source.files}
        shapes = {"mean": (63,), "sd": (63,), "threshold": (1,)}
        if "3.weight" in self.w:
            shapes.update(
                {
                    "0.weight": (16, 63),
                    "0.bias": (16,),
                    "3.weight": (1, 16),
                    "3.bias": (1,),
                }
            )
        else:
            shapes.update({"0.weight": (1, 63), "0.bias": (1,)})
        if (
            set(self.w) != set(shapes)
            or any(
                self.w[k].shape != shape or not np.isfinite(self.w[k]).all()
                for k, shape in shapes.items()
            )
            or np.min(self.w["sd"]) < 0.09
            or not 0.25 <= float(self.w["threshold"][0]) <= 1.0
        ):
            raise ValueError("bad dictation weights")
        self.threshold = float(self.w["threshold"][0])

    def predict(self, x):
        w = self.w
        z = np.clip((np.asarray(x, dtype=np.float32) - w["mean"]) / w["sd"], -4.0, 4.0)
        y = z @ w["0.weight"].T + w["0.bias"]
        if "3.weight" in w:
            y = y / (1.0 + np.exp(-np.clip(y, -50, 50)))
            y = y @ w["3.weight"].T + w["3.bias"]
        return 1.0 / (1.0 + np.exp(-np.clip(y[..., 0], -50, 50)))

    def suggest(self, raw, labels, rows):
        if not rows or len(rows) > 27:
            return None
        if any(a.shape != (10, 35) or a.dtype.kind != "f" for a in rows):
            return None
        scores = np.concatenate(rows).astype("<f2").astype("f")
        item = evidence(raw, labels, scores)
        if item is None or float(self.predict(item.features)) < self.threshold:
            return None
        return {"values": display(item.values, item.keys), "repaired": item.repaired}
