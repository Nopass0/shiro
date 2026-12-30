"""One spoken project at the end of a file question. No other command can use it.

A short, single-use trace of CTC scores permits comparing only the headings
in the visible line. The string matches remain local and are never cached.
"""

from __future__ import annotations

import base64
import binascii
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .race_ear import ALPHABET, BLANK, edits, trim_outer_spaces
from .record_scope import HEADER, canonical

FILE = "reader_names.npz"
# A project marker and a short spoken suffix. No edit to any instruction verb.
MARKER = re.compile(
    r"(?<!\w)(?:прое?й?[кт]т?|проэкт|проект)(?:а|е|у|ом)? (?P<name>[а-яё]{2,22}(?: [а-яё]{2,18}){0,2})$"
)
KNOWN = re.compile(r"^[а-яё]{2,22}(?: [а-яё]{2,18})?(?: [1-9])?$")
NUMBERS = (
    "ноль",
    "один",
    "два",
    "три",
    "четыре",
    "пять",
    "шесть",
    "семь",
    "восемь",
    "девять",
)
DIGIT_WORDS = set(NUMBERS) | {
    "первая",
    "первый",
    "второе",
    "вторая",
    "второй",
    "третий",
    "четвёртый",
    "дважды",
    "одна",
    "две",
    "номер",
}
NEEDED = re.compile(
    r"\b(?:где|когда|чей|чьи|назови|сколько|кто|кому|что|како[еймгу]{1,3}|как[а-яё]{0,4})\b"
)
REJECT = re.compile(
    r"\b(?:не|ни|вместо|или|кроме|первый|оба|обоих|а не|другой|если|все|покажи|удали|пошли|закрой|сохрани|запиши|открой)\b"
)


def suffix(query):
    if (
        not 9 <= len(query) <= 88
        or query != query.lower()
        or any(c not in ALPHABET for c in query)
    ):
        return None
    match = MARKER.search(query)
    if match is None or match.start() == 0:
        return None
    start = query[: match.start()]
    if REJECT.search(query) or not NEEDED.search(start) or "проект" in start:
        return None
    return match


def encode(query, frames):
    if suffix(query) is None or not frames:
        return None
    logp = np.concatenate(frames, axis=0)
    if (
        logp.ndim != 2
        or not 15 <= len(logp) <= 180
        or logp.shape[1] != 35
        or not np.isfinite(logp).all()
    ):
        return None
    return base64.b64encode(logp.astype("<f2").tobytes()).decode("ascii")


def scores(data):
    if not isinstance(data, str) or not 1400 <= len(data) <= 16800:
        return None
    try:
        binary = base64.b64decode(data, validate=True)
    except (ValueError, binascii.Error):
        return None
    if len(binary) % 70 or not 15 * 70 <= len(binary) <= 180 * 70:
        return None
    x = np.frombuffer(binary, dtype="<f2").reshape(-1, 35).astype(np.float32)
    if not np.isfinite(x).all() or x.max() > 0.1 or x.min() < -1e3:
        return None
    return x


def transcript(logp):
    ids = logp.argmax(axis=1)
    ids = ids[np.r_[True, ids[1:] != ids[:-1]]]
    return "".join(ALPHABET[idx] for idx in ids if idx != BLANK).strip()


def sum_paths(logp, names):
    """CTC forward with a blank between repeated symbols. No LRU of user text."""
    n = len(names)
    width = max(map(len, names)) * 2 + 1
    idx = np.full((n, width), BLANK, np.intp)
    lengths = np.asarray(list(map(len, names)), np.intp) * 2
    for r, name in enumerate(names):
        idx[r, 1 : lengths[r] : 2] = [ALPHABET.index(k) for k in name]
    hops = (idx[:, 2:] != BLANK) & (idx[:, 2:] != idx[:, :-2])
    a = np.full(idx.shape, -np.inf, np.float32)
    a[:, 0] = 0
    for row in logp:
        b = a.copy()
        b[:, 1:] = np.logaddexp(b[:, 1:], a[:, :-1])
        np.logaddexp(b[:, 2:], a[:, :-2], where=hops, out=b[:, 2:])
        a = b + row[idx]
    return np.logaddexp(a[np.arange(n), lengths], a[np.arange(n), lengths - 1])


def spoken(name):
    return " ".join(
        NUMBERS[int(w)] if w in tuple("123456789") else w
        for w in canonical(name).split()
    )


def exact_suffix(raw, words):
    return [
        j for j, s in enumerate(words) if raw.replace("ё", "е") == s.replace("ё", "е")
    ]


def sounds(text):
    return (
        text.translate(str.maketrans("ёояыизбвдгж", "еаеииспфткш"))
        .replace("ь", "")
        .replace("ъ", "")
    )


@dataclass(frozen=True)
class Hypothesis:
    index: int
    direct: bool
    x: np.ndarray


def choice(q, headings, logp):
    m = suffix(q)
    if not m or not 1 <= len(headings) <= 6:
        return None
    names = [canonical(k) for k in headings]
    if not all(KNOWN.fullmatch(k) for k in names):
        return None
    words = list(map(spoken, names))
    if len(set(words)) != len(words):
        return None
    raw = m["name"]
    one = exact_suffix(raw, words)
    if len(one) == 1:
        return Hypothesis(one[0], True, np.zeros(19, np.float32))
    if (
        len(one) > 1
        or logp is None
        or not 15 <= len(logp) <= 180
        or logp.shape[1:] != (35,)
        or not np.isfinite(logp).all()
    ):
        return None
    # A model may correct letters but never insert, switch or remove a number.
    said_numbers = [x for x in raw.split() if x in DIGIT_WORDS]
    eligible = [
        i
        for i, s in enumerate(words)
        if [x for x in s.split() if x in DIGIT_WORDS] == said_numbers
        and len(raw.split()) == len(s.split())
        and len(s) >= 4
        and raw[0] == s[0]
        and edits(raw, s) <= max(2, len(s) // 3)
    ]
    if not eligible:
        return None
    norm = trim_outer_spaces(logp)
    if norm is None:
        return None
    prefix = q[: m.start("name")]
    seq = (q, *(prefix + s for s in words))
    values = sum_paths(norm, seq)
    if not np.isfinite(values[0]):
        return None
    raw_score = values[0]
    ref = values[1:]
    idx = max(eligible, key=lambda j: ref[j])
    if not np.isfinite(ref[idx]):
        return None
    name = words[idx]
    others = np.delete(ref, idx)
    gap = float(ref[idx] - np.max(others)) if len(others) else 100.0
    ratio = float(ref[idx] - raw_score)
    if gap < 1 or ratio < -24:
        return None
    distance = edits(name, raw)
    phone = edits(sounds(name), sounds(raw))
    # Is the chosen prefix/ending supported by frame-level mass at all?
    ids = norm.argmax(-1)
    active = np.flatnonzero((ids < 33) & np.r_[True, ids[1:] != ids[:-1]])
    last = active[-min(len(active), len(raw.replace(" ", "")))]
    local = norm[max(0, last - 2) :]
    best_local = local - local.max(1, keepdims=True)
    evidence = np.array(
        [best_local[:, ALPHABET.index(c)].max() for c in name if c != " "]
    )
    vector = np.asarray(
        [
            np.clip(ratio, -24, 3),
            min(25, gap),
            min(10, len(name)),
            distance,
            distance / len(name),
            phone,
            abs(len(raw) - len(name)),
            float(name.startswith(raw)),
            float(raw.startswith(name)),
            float(name[:2] == raw[:2]),
            float(name[:3] == raw[:3]),
            float(name[-1] == raw[-1]),
            float(len(name) > len(raw)),
            float(bool(said_numbers)),
            max(-20.0, float(evidence.min())),
            max(-20.0, float(evidence[-1])),
            float(np.mean(evidence)),
            float(np.mean(evidence >= -2)),
            min(1.0, ratio / len(name)),
        ],
        np.float32,
    )
    return Hypothesis(idx, False, vector)


def revise(query, context, trace, model):
    if not trace or len(context) > 1536 or suffix(query) is None:
        return None
    headings = [h["name"] for h in HEADER.finditer(context)]
    z = scores(trace)
    if z is None or transcript(z) != query:
        return None
    h = choice(query, headings, z)
    if not h:
        return None
    target = headings[h.index]
    if not h.direct:
        if not (Path(model) / FILE).is_file():
            return None
        with np.load(Path(model) / FILE, allow_pickle=False) as weights:
            beta = weights["beta"]
            cut = float(weights["cut"].item())
            if (
                beta.shape != (20,)
                or not np.isfinite(beta).all()
                or not np.isfinite(cut)
            ):
                return None
            v = float(h.x @ beta[:-1] + beta[-1])
        if v < cut or not np.isfinite(v):
            return None
    m = suffix(query)
    return query[: m.start("name")] + "«" + target + "»", target, not h.direct


def options(query, context, trace):
    """Offer verified project names, in document order, without guessing."""
    m = suffix(query)
    if m is None or len(context) > 1536:
        return []
    raw = scores(trace)
    if raw is None or transcript(raw) != query:
        return []
    found = list(HEADER.finditer(context))
    if not 2 <= len(found) <= 4:
        return []
    labels = [h["name"] for h in found]
    if not all(
        len(s) <= 32
        and KNOWN.fullmatch(canonical(s))
        and s.strip() == s
        and re.search(r"\bпроект[аеу]?\b", h[0].split(s, 1)[0], re.IGNORECASE)
        for h, s in zip(found, labels, strict=True)
    ):
        return []
    if len({spoken(s) for s in labels}) != len(labels):
        return []
    return labels


def confirm(query, context, slot):
    """A choice re-reads one heading. It cannot change the file question."""
    if type(slot) is not int or not 0 <= slot <= 3:
        return None
    names = [h["name"] for h in HEADER.finditer(context)]
    m = suffix(query)
    if m is None or len(names) > 4 or slot >= len(names):
        return None
    target = names[slot]
    if not KNOWN.fullmatch(canonical(target)) or len(target) > 32:
        return None
    return query[: m.start("name")] + "«" + target + "»", target, False
