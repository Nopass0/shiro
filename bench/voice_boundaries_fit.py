"""Fit a compressed pause ranker from private cl15 timings and local TyDi text.

Use the exact speech and Wikipedia passages referenced by the training manifests.
The saved file has 64-bit feature identifiers and signed scalar coefficients.
No teacher recordings, sentences or microphone data are exported.
"""

from __future__ import annotations

import argparse
import itertools
import json
import re
from collections import Counter
from pathlib import Path
from typing import NamedTuple

import numpy as np

from bench.voice_clock import ROOT, digest
from scripts.get_reader import FILES, FOLDER
from shira.mel_boundaries import (
    VERSION,
    Boundaries,
    Gap,
    code,
    features,
    gaps,
    preference,
)
from shira.mel_emphasis import SOURCE

WORD = re.compile("[а-яё+]+")
XQUAD_SHA256 = "90034e23fcdf29dbfc589951a160240cbf8e82afcb10995cfaf7e4ea98d10232"


class Row(NamedTuple):
    gap: Gap
    comma: bool
    frames: int


def unmark(text):
    return text.replace(",", "").replace("ё", "е").replace("+", "").strip(" .?!")


def aligned(text, d=None):
    """Hide all commas before extracting features, including neighbouring ones."""
    intervals = []
    for a, b in itertools.pairwise(WORD.finditer(text)):
        between = text[a.end() : b.start()]
        if between in (" ", ", "):
            frames = int(np.sum(d[a.end() : b.start()])) if d is not None else 0
            intervals.append((a[0], b[0], between[0] == ",", frames))
    raw = list(gaps(text.replace(",", "")))
    if len(raw) != len(intervals):
        return []
    out = []
    for g, (left, right, comma, n) in zip(raw, intervals, strict=True):
        if g.left != unmark(left) or g.right != unmark(right):
            raise ValueError("unequal label and word sequence")
        out.append(Row(g, comma, n))
    return out


def speech(root):
    seen = set()
    report = root / "cl15/report.json"
    for key, checksum in json.loads(report.read_text("utf8"))["shards"].items():
        path = root / key
        if digest(path) != checksum:
            raise ValueError("unexpected timing source")
        with np.load(path, allow_pickle=False) as z:
            meta = json.loads(z["manifest"].tobytes())
            dur = z["dur"]
        offset = 0
        for row in meta["examples"]:
            text = row["stress"]
            d = dur[offset : offset + len(text)]
            offset += len(text)
            name = "".join(c for c in text if c.isalpha()).replace("ё", "е")
            if name in seen:
                continue
            seen.add(name)
            if row["alignment"] < 0.65 or row["cer"] > 0.065:
                continue
            yield row["split"], text, aligned(text, d)
        if offset != len(dur):
            raise ValueError("unexpected lengths in speech shard")


def passages(path, checksum, *, ru_only):
    import pyarrow.parquet as pq

    if digest(path) != checksum:
        raise ValueError("unexpected text source")
    reader = pq.ParquetFile(path)
    for batch in reader.iter_batches(
        batch_size=256, use_threads=False, columns=["id", "context"]
    ):
        for row in batch.to_pylist():
            if ru_only and not row["id"].startswith("russian-"):
                continue
            yield row["context"]


def lines(passages):
    seen = set()
    for paragraph in passages:
        text = " ".join(paragraph.lower().replace("\u0301", "").split())
        for piece in re.split(r"[.!?:;]+", text):
            t = piece.strip()
            if not (18 <= len(t) <= 512 and re.fullmatch(r"[а-яё][а-яё ,]+[а-яё]", t)):
                continue
            name = unmark(t)
            if name in seen:
                continue
            seen.add(name)
            yield name, aligned(t)


def tydi(root, split):
    path = root / f"{split}-00000-of-00001.parquet"
    return lines(passages(path, FILES[split][1], ru_only=True))


def training(root, tydi_root):
    dev = dict(tydi(tydi_root, "validation"))
    valid = {}
    fit = set()
    examples = []
    for split, text, rows in speech(root):
        name = unmark(text)
        if name in dev:
            continue
        if split == "valid":
            valid[name] = rows
        elif split == "train":
            fit.add(name)
            examples.extend(rows)
        else:
            raise ValueError("speech split")
    n = len(examples)
    n_text = len(fit)
    count = 0
    for name, rows in tydi(tydi_root, "train"):
        if name in dev or name in valid:
            continue
        examples.extend(rows)
        fit.add(name)
        count += 1
    if fit & (dev.keys() | valid.keys()):
        raise ValueError("overlap between train and validation")
    stats = {
        "speech_texts": n_text,
        "speech_gaps": n,
        "tydi_texts": count,
        "tydi_gaps": len(examples) - n,
        "tydi_validation_texts": len(dev),
        "speech_validation_texts": len(valid),
    }
    return examples, stats, dev, valid, fit


def matrix(examples, minimum=12):
    from scipy.sparse import csr_matrix

    counts = Counter(k for r in examples for k in features(r.gap))
    keys = {
        k: i for i, k in enumerate(sorted(k for k in counts if counts[k] >= minimum))
    }
    n = len(keys)
    cols = []
    ptr = [0]
    for r in examples:
        cols.extend(j for k in features(r.gap) if (j := keys.get(k)) is not None)
        cols.append(n)
        ptr.append(len(cols))
    x = csr_matrix((np.ones(len(cols)), cols, ptr), shape=(len(examples), n + 1))
    y = np.array(
        [1.0 if r.comma else 0.68 * min(1, max(0, r.frames - 5) / 11) for r in examples]
    )
    return x, y, keys


def fit(examples, regular=3.4, iterations=240):
    from scipy.optimize import minimize
    from scipy.special import expit

    x, y, keys = matrix(examples)
    scale = np.sqrt(x.power(2).T @ np.ones(len(y)) * 0.11 + regular)
    xm = x.multiply((1 / scale)[None, :]).tocsr()

    def objective(w):
        z = xm @ w
        r = w / scale
        r[-1] = 0.0
        loss = np.sum(np.logaddexp(0, z) - y * z) + 0.5 * regular * (r @ r)
        return loss, xm.T @ (expit(z) - y) + regular * r / scale

    w = np.zeros(len(keys) + 1)
    w[-1] = -2.0 * scale[-1]
    initial = float(objective(w)[0] / len(y))
    result = minimize(
        objective,
        w,
        method="L-BFGS-B",
        jac=True,
        tol=1e-9,
        options={"maxiter": iterations},
    )
    if not np.isfinite(result.fun) or not np.isfinite(result.x).all():
        raise ValueError("nonfinite fit")
    weights = (result.x / scale).astype("f")
    stats = {
        "steps": int(result.nit),
        "status": str(result.message),
        "initial": initial,
        "final": float(result.fun / len(y)),
        "features": len(keys),
    }
    return np.asarray(list(keys)), weights, stats


def compress(keys, w, source=SOURCE, threshold=0.22):
    kept = np.abs(w[:-1]) >= threshold
    q = w[:-1][kept]
    scale = max(0.015, float(np.max(np.abs(q))) / 126.0)
    codes = np.array([code(k) for k in keys[kept]], dtype="u8")
    if len(np.unique(codes)) != len(codes):
        raise ValueError("duplicate feature index")
    ix = np.argsort(codes)
    coeff = np.rint(q[ix] / scale).clip(-127, 127).astype("i1")
    return Boundaries(source, codes[ix], coeff, float(w[-1]), float(np.float32(scale)))


def export(path, model):
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        path,
        version=VERSION,
        source=model.source,
        index=model.index,
        coeff=model.coeff,
        bias=np.array(model.bias, "f"),
        step=np.array(model.step, "f"),
    )
    if Boundaries.load(path, model.source) is None:
        raise ValueError("pause profile load failed")


def evaluate(model, items, *, window=True):
    """Known punctuation removed, several acceptable answers in each window."""
    stats = Counter()
    for text, rows in items:
        n = len(text)
        if window:
            if n <= 115:
                continue
            rows = [r for r in rows if 34 <= r.gap.offset < 99]
        if len(rows) < 3 or not any(r.comma for r in rows):
            continue
        choices = [r.gap for r in rows]
        expected = {r.gap for r in rows if r.comma}
        stats["cases"] += 1
        methods = {
            "last": choices[-1],
            "first": choices[0],
            "groups": max(choices, key=lambda g: preference(g, n, 99)),
            "ranker": max(choices, key=model.logit),
            "combined": model.choose(choices, n, 99),
        }
        for method, choice in methods.items():
            stats[method] += int(choice in expected)
    return dict(stats)


def run(args):
    if digest(args.checkpoint) != SOURCE:
        raise ValueError("use cl15 checkpoint")
    data, stats, dev, speech_dev, exclusion = training(args.source, args.tydi)
    if args.fit:
        keys, w, history = fit(data)
        model = compress(keys, w)
        export(args.profile, model)
    else:
        model = Boundaries.load(args.profile, SOURCE)
        if not model:
            raise ValueError("missing or incompatible profile")
        history = {}
    report = {
        "scope": "Russian TyDi and private cl15 timings for fit. Russian TyDi validation and cl15 validation were used for selection. XQuAD and FLEURS are separate checks. No words or recordings from the sources are in the profile.",
        "source": SOURCE,
        "voice_report": digest(args.source / "cl15/report.json"),
        "profile": digest(args.profile),
        "bytes": args.profile.stat().st_size,
        "training": stats,
        "history": history,
        "retained": len(model.coeff),
        "tydi_validation": evaluate(model, dev.items()),
    }
    exclusion.update(dev)
    exclusion.update(speech_dev)
    groups = {}
    if args.xquad:
        groups["xquad"] = (
            args.xquad,
            lines(passages(args.xquad, XQUAD_SHA256, ru_only=False)),
        )
    if args.fleurs:
        groups["fleurs"] = (
            args.fleurs,
            lines(r.split("\t")[2] for r in args.fleurs.read_text("utf8").splitlines()),
        )
    for key, (path, pairs) in groups.items():
        corpus = {t: p for t, p in pairs if t not in exclusion}
        report[key] = {
            "digest": digest(path),
            "texts": len(corpus),
            "window": evaluate(model, corpus.items()),
            "all": evaluate(model, corpus.items(), window=False),
        }
        exclusion.update(corpus)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(report, allow_nan=False, indent=2) + "\n", encoding="utf8"
    )
    print(json.dumps(report, allow_nan=False), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, default=ROOT)
    p.add_argument("--tydi", type=Path, default=FOLDER)
    p.add_argument("--xquad", type=Path)
    p.add_argument("--fleurs", type=Path)
    p.add_argument(
        "--checkpoint", type=Path, default=Path("models/shiro-cl15.safetensors")
    )
    p.add_argument("--fit", action="store_true")
    p.add_argument("--profile", type=Path, default=Path("models/voice_boundaries.npz"))
    p.add_argument(
        "--out", type=Path, default=Path("reports/voice_boundaries_fit.json")
    )
    run(p.parse_args())


if __name__ == "__main__":
    main()
