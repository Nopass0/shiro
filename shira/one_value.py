"""Propose a name OR city only within the selected field of the private editor.

The dictionary contains public lemmas. Candidate words are compared with
the full utterance, including the acoustic frames before and after the
word. All per-utterance data is local to the inference call.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np

from .memory import sensitive
from .race_ear import ALPHABET, BLANK, trim_outer_spaces
from .slot_ear import PLAIN, REJECT, lattice

FIELD = ("имя", "город")
PATTERN = re.compile("[а-яё]{2,22}")
LIMIT = 14
IDS = {c: i for i, c in enumerate(ALPHABET)}
E, YO = IDS["е"], IDS["ё"]


def edits(pattern, text):
    """Unit-cost Levenshtein distance by Myers' bit-vector update.

    Positive and negative unit differences encode one dynamic programming
    column. Words of up to 35 letters fit in two CPython integer digits.
    """
    if not pattern or not text:
        return len(pattern) + len(text)
    if pattern == text:
        return 0
    if len(pattern) < len(text):
        pattern, text = text, pattern
    equal = {}
    for bit, ch in enumerate(pattern):
        equal[ch] = equal.get(ch, 0) | (1 << bit)
    high = 1 << (len(pattern) - 1)
    dist = len(pattern)
    pv, mv = -1, 0
    for ch in text:
        eq = equal.get(ch, 0)
        vx = eq | mv
        hx = (((eq & pv) + pv) ^ pv) | eq
        hp = mv | ~(hx | pv)
        hm = pv & hx
        dist += bool(hp & high) - bool(hm & high)
        hp = (hp << 1) | 1
        pv = (hm << 1) | ~(vx | hp)
        mv = hp & vx
    return dist


def fold(text):
    return text.replace("ё", "е")


def strip(raw, key):
    """Comparator with literal boundaries. Never given the prompt mode."""
    for k in (key, "здесь"):
        if raw.startswith(k + " "):
            raw = raw[len(k) + 1 :]
            break
    return raw.removesuffix(" точка").strip()


def grams(word):
    s = "#" + word + "#"
    return {s[i : i + 2] for i in range(len(s) - 1)}


class Group:
    """Bounded, read-only bigram index of the public lemmas of one type."""

    def __init__(self, words):
        self.words = tuple(sorted(words))
        self.original = {k: words[k][1] for k in self.words}
        self.prior = np.asarray([words[k][0] for k in self.words], "f")
        self.lens = np.asarray([len(k) for k in self.words], "f")
        self.count = np.empty(len(words), "f")
        groups = {}
        for i, word in enumerate(self.words):
            ids = grams(word)
            self.count[i] = len(ids)
            for g in ids:
                groups.setdefault(g, []).append(i)
        self.ix = {k: np.asarray(ids, np.int32) for k, ids in groups.items()}

    def best(self, seed):
        x = np.zeros(len(self.words), "f")
        q = grams(seed)
        for g in sorted(q):
            if g in self.ix:
                x[self.ix[g]] += 1
        score = (
            2 * x / (self.count + len(q))
            - 0.032 * np.abs(self.lens - len(seed))
            + 0.22 * self.prior
        )
        take = min(LIMIT, len(self.words))
        if not take:
            return []
        # Resolve tied preselection scores identically across NumPy versions.
        cut = np.partition(score, -take)[-take]
        keep = np.flatnonzero(score >= cut)
        if len(keep) > take:
            above = np.flatnonzero(score > cut)
            keep = np.r_[above, np.flatnonzero(score == cut)[: take - len(above)]]
        return [(self.words[i], float(self.prior[i]), float(score[i])) for i in keep]


def read_lexicon(path):
    if path.stat().st_size > 2**20:
        raise ValueError("oversized table")
    words = [{}, {}]
    for line in path.read_text(encoding="utf-8").splitlines():
        tag, freq, word = line.split("\t")
        if (
            tag not in ("0", "1")
            or freq not in ("0", "1")
            or not PATTERN.fullmatch(word)
        ):
            raise ValueError("bad name table")
        k = fold(word)
        group = words[int(tag)]
        if k in group and group[k][0] >= int(freq):
            continue
        group[k] = (int(freq), word)
    if any(not group or len(group) > 16000 for group in words):
        raise ValueError("invalid table size")
    return {k: Group(d) for k, d in zip(FIELD, words, strict=True)}


def score_ctc(x, names):
    """Exact path weights in an ephemeral trie, including repeated letters.

    Unlike a fixed command bank, candidates could identify a person.
    Never intern or globally cache them. Recompute with independent
    scaling if the forward mass approaches underflow.
    """
    index = {"": 0}
    ids = [BLANK]
    links = [0]
    for name in names:
        for i, ch in enumerate(name):
            prefix = name[: i + 1]
            if prefix in index:
                continue
            parent = index[name[:i]]
            symbol = IDS[ch]
            links.append(2 * parent + int(symbol == ids[parent]))
            index[prefix] = len(ids)
            ids.append(symbol)
    addresses = np.asarray(links, np.intp)
    symbols = np.asarray(ids, np.intp)
    state = np.zeros((len(ids), 2), np.float64)
    linear = state.ravel()
    all_mass, blank = state.T
    all_mass[0] = blank[0] = 1.0
    emit = np.zeros_like(all_mass)
    weights = np.exp((x - x.max(axis=1, keepdims=True)).astype(np.float64))
    for row in weights:
        emit += linear[addresses]
        emit[0] = 0
        emit *= row[symbols]
        np.multiply(all_mass, row[BLANK], out=blank)
        np.add(blank, emit, out=all_mass)
    result = all_mass[[index[name] for name in names]]
    if result.min(initial=1.0) < 1e-255:
        return stable_ctc(x, names)
    return np.log(result)


def stable_ctc(x, names):
    """Sum every CTC path, independently per chain. No global phrase cache.

    Scaling at every row keeps the 64-bit forward mass in range. Subtract
    each row's largest logit, giving all paths the same additive constant.
    """
    n = len(names)
    ends = 2 * np.fromiter(map(len, names), np.int32)
    target = np.full((n, int(ends.max()) + 1), BLANK, np.int32)
    for i, name in enumerate(names):
        target[i, 1 : ends[i] : 2] = [IDS[c] for c in name]
    jump = (target[:, 2:] != BLANK) & (target[:, 2:] != target[:, :-2])
    mass = np.zeros(target.shape, np.float64)
    mass[:, 0] = 1
    weights = np.exp((x - x.max(axis=1, keepdims=True)).astype(np.float64))
    log_scale = np.zeros(n)
    rows = np.arange(n)
    for p in weights:
        a = mass.copy()
        a[:, 1:] += mass[:, :-1]
        a[:, 2:] += jump * mass[:, :-2]
        a *= p[target]
        den = np.maximum(a.max(axis=1), 1e-200)
        log_scale += np.log(den)
        mass = a / den[:, None]
    last = mass[rows, ends] + mass[rows, ends - 1]
    with np.errstate(divide="ignore"):
        return log_scale + np.log(last)


def contexts(s, key):
    """A prefix, a framed word, or the word alone, inferred only from speech."""
    tight = s.replace(" ", "")
    pieces = s.split()
    if len(tight) < 2:
        return
    yield 0, "", "", tight, float(len(pieces) == 1)
    if len(tight) >= len(key):
        a = min(
            range(max(1, len(key) - 2), min(len(tight) - 1, len(key) + 2)),
            key=lambda i: (
                edits(key, tight[:i])
                + 0.1 * abs(i - len(key))
                - 0.35 * (len(pieces[0]) == i)
            ),
        )
        if edits(key, tight[:a]) <= 2 or len(pieces) > 1:
            yield 1, key + " ", "", tight[a:], float(s.startswith(key + " "))
        if len(pieces) > 1 and a != len(pieces[0]) and len(tight) - len(pieces[0]) >= 2:
            yield 1, key + " ", "", tight[len(pieces[0]) :], 0.0
    if len(tight) >= 7 and ("зде" in s[:5] or "точ" in s[-7:] or s.endswith("чка")):
        a, b = len("здесь"), len("точка")
        if len(pieces) >= 3:
            yield (
                2,
                "здесь ",
                " точка",
                "".join(pieces[1:-1]),
                float(pieces[0] == "здесь" and pieces[-1] == "точка"),
            )
        left = min(
            range(2, 7), key=lambda i: edits(tight[:i], "здесь") + 0.1 * abs(i - a)
        )
        right = min(
            range(2, 7), key=lambda i: edits(tight[-i:], "точка") + 0.1 * abs(i - b)
        )
        if len(tight) >= left + right + 2:
            yield 2, "здесь ", " точка", tight[left:-right], 0.0


def lexical(raw, key, table):
    selected = {}
    for mode, prefix, suffix, seed, marker in contexts(raw, key):
        if not 2 <= len(seed) <= 24:
            continue
        for w, known, prior in table.best(seed):
            phrase = prefix + w + suffix
            if phrase not in selected or prior > selected[phrase][-1]:
                selected[phrase] = (w, seed, known, marker, mode, prior)
    return selected


@dataclass
class Options:
    words: tuple[str, ...]
    evidence: np.ndarray
    acoustic: np.ndarray
    matched: np.ndarray
    marker: np.ndarray
    prior: np.ndarray
    prompt: np.ndarray
    raw: str
    key: str


def candidates(raw, key, scores, table):
    if (
        key not in FIELD
        or not isinstance(raw, str)
        or not 2 <= len(raw) <= 35
        or not PLAIN.fullmatch(raw)
        or len(raw.split()) > 5
        or REJECT.search(fold(raw))
        or sensitive(raw)
    ):
        return None
    result = lattice(raw, scores)
    if result is None:
        return None
    mat, points = result
    if len(mat) > 160:
        return None
    x = trim_outer_spaces(mat)
    if x is None:
        return None
    x[:, E] = np.logaddexp(x[:, E], x[:, YO])
    x[:, YO] = -np.inf
    s = fold(raw)
    selected = lexical(s, key, table)
    if not selected:
        return None
    names = tuple(selected)
    odds = score_ctc(x, names + (s,))
    if not np.isfinite(odds[-1]):
        return None
    valid = np.isfinite(odds[:-1])
    if valid.sum() < 2:
        return None
    acoustic = np.maximum(-160.0, odds[:-1][valid] - odds[-1])
    h = -(mat * np.exp(mat)).sum(1)
    p = mat[points]
    top = np.partition(p, -2, axis=1)[:, -2:]
    gaps = top[:, 1] - top[:, 0]
    align = float(mat.max(axis=1).sum() / len(s))
    shared = (
        float(key == FIELD[1]),
        len(s),
        len(s.split()),
        len(mat),
        len(mat) / len(s),
        align,
        h.mean(),
        h.max(),
        h[points].mean(),
        top[:, 1].mean(),
        top[:, 1].min(),
        gaps.mean(),
        gaps.min(),
        np.mean(gaps < 1),
    )
    best = float(acoustic.max())
    features = []
    words = []
    for score, ix in zip(acoustic, np.flatnonzero(valid), strict=True):
        phrase = names[ix]
        word, seed, known, marker, mode, prior = selected[phrase]
        distance = edits(seed, word)
        errors = edits(phrase, s)
        ratio = len(word) / len(seed)
        features.append(
            (
                score,
                score / len(word),
                score / len(phrase),
                score - best,
                known,
                prior,
                marker,
                float(mode == 0),
                float(mode == 1),
                float(mode == 2),
                float(phrase == s),
                float(seed == word),
                float(strip(s, key) == word),
                float(word[0] == seed[0]),
                float(word[-1] == seed[-1]),
                errors,
                errors / len(phrase),
                errors - distance,
                distance,
                distance / len(word),
                ratio,
                abs(ratio - 1),
                len(word),
                len(seed),
                *shared,
            )
        )
        words.append(table.original[word])
    f = np.asarray(features, "f")
    return Options(
        tuple(words),
        f,
        f[:, 0],
        f[:, 11],
        f[:, 6],
        f[:, 4],
        f[:, 7:10].argmax(1),
        s,
        key,
    )


def rank(options, params):
    """Normalize jointly over candidate phrases and an explicit reject state."""
    p = params
    z = np.clip((options.evidence - p["mean"]) / p["sd"], -4, 4)
    x = z @ p["0.weight"].T + p["0.bias"]
    if "3.weight" in p:
        x = x / (1 + np.exp(-np.clip(x, -60, 60)))
        x = x @ p["3.weight"].T + p["3.bias"]
    logits = x[:, 0].astype(np.float64)
    offset = max(0.0, float(logits.max()))
    masses = np.exp(logits - offset)
    denom = float(masses.sum() + np.exp(-offset))
    total = {}
    for w, m in zip(options.words, masses, strict=True):
        total[w] = total.get(w, 0.0) + float(m)
    key = max(total, key=total.get)
    return key, total[key] / denom


class OneValue:
    """Read-only public lexicon and learned abstention model, no user history."""

    def __init__(self, path, table):
        with np.load(path, allow_pickle=False) as src:
            p = {key: src[key].astype("f") for key in src.files}
        shapes = {"mean": (38,), "sd": (38,), "threshold": (1,)}
        if "3.weight" in p:
            shapes.update(
                {
                    "0.weight": (24, 38),
                    "0.bias": (24,),
                    "3.weight": (1, 24),
                    "3.bias": (1,),
                }
            )
        else:
            shapes.update({"0.weight": (1, 38), "0.bias": (1,)})
        if (
            set(shapes) != set(p)
            or any(
                p[k].shape != shape or not np.isfinite(p[k]).all()
                for k, shape in shapes.items()
            )
            or np.min(p["sd"]) < 0.09
            or not 0.3 <= float(p["threshold"][0]) <= 0.99
        ):
            raise ValueError("invalid field decision weights")
        self.threshold = float(p["threshold"][0])
        self.params = p
        self.book = read_lexicon(table)

    def suggest(self, raw, labels, rows):
        if (
            not isinstance(labels, (list, tuple))
            or len(labels) != 1
            or labels[0] not in FIELD
            or not isinstance(rows, (list, tuple))
            or not 1 <= len(rows) <= 16
            or any(
                not isinstance(a, np.ndarray)
                or a.shape != (10, 35)
                or a.dtype.kind != "f"
                for a in rows
            )
        ):
            return None
        x = np.concatenate(rows).astype("<f2").astype("f")
        key = labels[0]
        opts = candidates(raw, key, x, self.book[key])
        if not opts:
            return None
        word, p = rank(opts, self.params)
        if p < self.threshold or sensitive(word) or REJECT.search(fold(word)):
            return None
        return {
            "values": [word.capitalize()],
            "repaired": strip(fold(raw), key) != fold(word),
            "single": True,
        }
