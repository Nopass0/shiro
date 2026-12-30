"""Recover cl15's actual encoder clock and aligned training durations."""

import json
import re
from time import monotonic

import numpy as np

from bench.voice_challenge import canonical
from bench.voice_clock import digest, entries
from shira import mel_stream as ms
from shira.articulation import lead, margins
from shira.mel import delivery_code, durations, letters
from shira.mel_dialogue import release
from shira.mel_diction import spelling
from shira.mel_emphasis import SOURCE
from shira.mel_profile import STYLES
from shira.mel_rhythm import connect, internal
from shira.mel_sampler import DesktopVoice, interpretation

SEED = 892172


def source(root):
    """Partition by the original manifest. Choose 1/8 of direct training for development."""
    rng = np.random.default_rng(SEED)
    for j, (group, part, style, row) in enumerate(
        entries(root, json.loads((root / "cl15/report.json").read_text())["shards"])
    ):
        t = row["stress"]
        direct = group == "direct"
        if not direct:
            if row["cer"] > 0.04 or row["alignment"] < 0.72 or not 14 <= len(t) <= 112:
                continue
            if part == "train" and not group.startswith("perf") and rng.random() > 0.38:
                continue
        tag = (
            "valid" if part == "valid" else "dev" if direct and j % 8 == 3 else "train"
        )
        yield j, tag, group, style if style in STYLES else "neutral", row


def extract(v, style, t, d):
    """Use pre-marked training stress, common articulation and one fixed speech rate."""
    c = v.profile.controls(style, interpretation(style, 0, None)[1])
    c[1] *= 0.78
    u = np.r_[c, delivery_code(style, 0.60 if style == "playful" else 1.0)][None]
    ids, h, raw = letters(t, d)
    aux = spelling(lead(t))
    if len(aux.replace("+", "")) != len(h):
        return None
    t = aux
    ids, h = letters(t)
    enc = v.synth.enc
    x, pred = enc.run(None, {"ids": ids[None], "hints": h[None], "style": u})
    x, pred = v.dialogue.encode(t, u, enc, x, pred)
    x, pred = connect(t, u, enc, x, pred)
    x, pred = internal(t, u, enc, x, pred)
    x = v.diction.encode(t, u, enc, x)
    x = v.word_release.encode(t, x)
    x = v.clusters.encode(t, x)
    pred = v.profile.timing(h, x, pred)
    spans = durations(pred, h, 1.09, text=t, phrasing=0.65)
    spans = margins(t, spans, gap=3)
    plain = t.replace("+", "")
    spans = ms.name_duration(t, spans)
    spans = ms.syllables(t, spans, 1.09)
    spans = v.diction.timing(t, spans, 1.09)
    spans = v.word_release.timing(t, spans, 1.09)
    spans = v.clusters.timing(t, spans, 1.09)
    original = spans
    spans = release(plain, spans, 1.09)
    spans = ms.shorten(plain, original, spans, 1.09)
    spans = ms.initial_fricative(t, spans, 1.09)
    if raw.max() > 255 or spans.max() > 255:
        raise ValueError("unexpected duration")
    return {
        "text": plain,
        "x": x[0].astype("f2"),
        "ids": ids.astype("u1"),
        "h": h.astype("f2"),
        "target": raw.astype("u1"),
        "pred": pred.flatten().astype("f"),
        "d": spans.astype("u1"),
    }


def collect(directory, base, root):
    v = DesktopVoice(base, threads=1)
    if v.identity != SOURCE or not v.clusters:
        raise ValueError("need frozen cl15 and calibration")
    directory.mkdir(exist_ok=True, parents=True)
    start = monotonic()
    out = []
    meta = []
    shards = []
    n = 0

    def save():
        f = directory / f"feat-{len(shards):03d}.npz"
        i = np.cumsum([0] + [len(q["x"]) for q in out])
        np.savez(
            f,
            part=np.array([m[1] for m in meta]),
            group=np.array([m[2] for m in meta]),
            style=np.array([m[3] for m in meta]),
            id=np.array([m[0] for m in meta]),
            confidence=np.array([m[4] for m in meta]),
            txt=np.array([q["text"] for q in out]),
            start=i,
            **{
                k: np.concatenate([q[k] for q in out])
                for k in ("x", "ids", "h", "target", "pred", "d")
            },
        )
        shards.append((f.name, int(i[-1]), len(out), digest(f)))
        meta.clear()
        out.clear()
        print(len(shards), n, round(monotonic() - start), flush=True)

    for j, part, group, style, r in source(root):
        q = extract(v, style, r["stress"], r["dur"])
        if q is None:
            continue
        n += len(q["d"])

        out.append(q)
        meta.append((j, part, group, style, r["alignment"]))
        if len(out) >= 400:
            save()
    if out:
        save()
    (directory / "index.json").write_text(json.dumps(shards))


def load(directory):
    for f, n, count, h in json.loads((directory / "index.json").read_text()):
        path = directory / f
        if digest(path) != h:
            raise ValueError(f"changed cached features in {path}")
        with np.load(path) as src:
            yield dict(src)


LEAD = frozenset(
    [
        "в",
        "во",
        "с",
        "со",
        "из",
        "на",
        "у",
        "по",
        "об",
        "о",
        "обо",
        "до",
        "к",
        "ко",
        "от",
        "за",
        "под",
        "над",
        "для",
        "при",
        "через",
        "про",
        "без",
        "подо",
        "изо",
        "между",
        "перед",
    ]
)
GLUE = LEAD.union(["как", "или", "и", "а", "но", "не", "ни", "ли", "же", "да", "то"])
V = "аяеёиоуыэю"
S = "чщжшзсфхц"
G = "пткдбг"
SON = "мнврйл"
WORDS = re.compile("[а-яё]+")


def phones(plain, h, d):
    """Letter classes, metrical context and neighbours at offsets -2,-1,+1,+2."""
    chars = np.array(list(plain))
    n = len(chars)
    _a, v, s, p = h[:, :4].T.astype("f")
    bed = np.stack(
        [
            np.isin(chars, list(tag))
            for tag in [
                V,
                S,
                G,
                SON,
                "ъь",
                "еияёю",
                "оыаэу",
                "птк",
                "дбг",
                "чщжш",
                "сз",
                "вф",
                "лр",
                "мн",
            ]
        ],
        1,
    ).astype("f")
    stat = np.zeros((n, 13), "f")
    seeds = np.zeros(n, dtype="i")
    key = 0
    for m in WORDS.finditer(plain):
        i, j = m.span()
        w = m[0]
        N = j - i
        right = int(j < n and plain[j] == " ")
        dec = stat[i : j + right]
        dec[:, 0] = float(w in GLUE)
        dec[:, 1] = float(w in LEAD)
        dec[:, 2] = min(1.4, N * 0.17)
        dec[:, 3] = min(1.4, v[i:j].sum() * 0.4)
        dec[:, 4] = s[i:j].any()
        dec[:, 5] = min(2.0, np.sum(d[i:j]) * 0.025)
        dec[:, 6] = float(j < n and plain[j] != " ")
        dec[:, 7] = float(i < 2 or plain[i - 2] != " " and not plain[i - 2].isalpha())
        dec[:, 8] = float(right and j + 1 < n and plain[j + 1] == w[0])
        if w in LEAD and right:
            dec[-1, 9] = 1.0
        if w in GLUE and right:
            words = WORDS.match(plain, j + 1)
            if words:
                stat[j + 1 : words.end(), 10] = 1.0
        seeds[i : j + right] = key
        key += 1
        if not right:
            key += 1
    for sign, i in [(1, 11), (-1, 12)]:
        z = 0.0
        for j in range(n) if sign > 0 else range(n - 1, -1, -1):
            if p[j]:
                z = 0.0
            if s[j]:
                z = 1.0
            stat[j, i] = z
            z *= 0.77
    event = np.column_stack(
        (
            h[:, :4],
            stat[:, 0:3],
            bed[:, :4],
            np.clip(d / 10, 0, 2),
            np.clip((d - 6) / 6, -1, 2),
        )
    )
    P = np.pad(event, ((2, 2), (0, 0)))
    meta = np.column_stack(
        (
            bed,
            stat,
            h,
            np.clip(d / 8, 0, 2),
            np.log1p(d) - 1.7,
            *[P[i : i + n] for i in (0, 1, 3, 4)],
        )
    ).astype("f")
    return meta, seeds


def calculate(plain, h, x, d, params):
    """Pure NumPy probe for checking transfer on generated utterances."""
    meta, _ = phones(plain, h, d)
    z = x @ params["w"] + params["b"]
    h0 = np.tanh(np.column_stack((z, meta)) @ params["v"] + params["c"])
    t = np.pad(h0, ((1, 1), (0, 0)))
    z = np.column_stack((t[:-2], t[1:-1], t[2:]))
    y = np.tanh(z @ params["k"] + params["d"]) @ params["g"] + params["e"]
    active = h[:, 0]
    w = (
        active
        + (
            (active == 0)
            & (h[:, 3] == 0)
            & (np.roll(h[:, 3], 1) == 0)
            & (np.roll(active, -1) == 1)
        )
        * 0.5
    )
    return np.clip(y[:, 0], -1, 1) * (2 + np.minimum(d, 12)) * 0.24 * w


def chunks(directory):
    assignment = {}
    for z in load(directory):
        start = z["start"]
        for j, t in enumerate(z["txt"]):
            a, b = start[j : j + 2]
            part = z["part"][j]
            if assignment.setdefault(canonical(t), part) != part:
                raise ValueError("duplicate metrical split")
            s = tuple(z[k][j] for k in ("group", "part", "style", "confidence", "id"))
            h = z["h"][a:b].astype("f")
            e = z["x"][a:b]
            d = z["d"][a:b].astype("f")
            target = z["target"][a:b].astype("f")
            if np.any(d < 0) or np.any(target < 0):
                continue
            m, w = phones(t, h, d)
            yield t, h, e, d, target, m, w, s


def pack(directory, n=112):
    for items in chunks(directory):
        t, h, e, d, y, m, w, meta = items
        if len(t) > n:
            continue
        a, v, s, p = h[:, :4].T
        ends = np.where((h[:, 7] > 0.57) & (a > 0), 0.91, 1.0)
        wt = np.clip((meta[3] - 0.60) / 0.23, 0.42, 1.0) * np.where(a, 1.0, 0.48) * ends
        join = (a == 0) & (p == 0) & (np.roll(p, 1) == 0) & (np.roll(a, -1) == 1)
        letters = (a > 0) & (d < 18) & (y < 23)
        scale = np.clip(d[letters].sum() / max(1.0, y[letters].sum()), 0.74, 1.32)
        target = np.clip(y * scale, 0.0, 64.0)
        pressure = (2 + np.minimum(d, 12)) * 0.24
        mask = np.where(a, 1.0, np.where(join, 0.5, 0.0))
        keep = np.column_stack((mask, wt, pressure, s, v, a, join))
        f = np.column_stack((e, m, d, y, target, keep)).astype("f2")
        yield f, w, meta
