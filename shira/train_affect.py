"""Train the delivery model offline on local Russian examples and public data.

Use local public data only when already available. No turn, waveform or embedding
is written to disk. NumPy, scipy and the existing one-thread semantic ONNX suffice.
"""

from __future__ import annotations

import argparse
import json
import re
import time
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.sparse import csr_matrix
from scipy.special import log_softmax, softmax

from .affect import BINS, TURNS, TurnModel, angular, lexical, masked
from .ambience import ESC_LABELS
from .corpus import dialogue, permitted, rows
from .events import GROUPS, choose
from .semantic import Meaning

PUBLIC_WEIGHT = 0.03
DIALOGUE_ACTS = {
    "warm": {"hello", "how", "thanks", "agree"},
    "play": {"joke"},
    "support": {"tired", "sad", "nervous"},
    "repair": {"repair", "repeat", "quiet", "verify", "missing"},
    "explore": {"explain"},
}
FACTUAL = re.compile(
    r"^(?:назови|перечисли|како[йея]|какая|кто|что такое|сколько|когда|где|в каком|что означает|что значит|в чем|какие)\b"
)
EXCLUDE = re.compile(
    r"шут|анекдот|смешн|юмор|эмоц|улыб|сме[хя]|ненави|страх|груст|боль|гибел|смерт|болез|счаст|трево|пережив|расстро|печал|сожал|ошиб|злост|горе|улыб|поздрав|успех|\bя\b"
)


def public_questions(path):
    """First prompts from the revisions in scripts/get_data.py, never completions."""
    for r in rows(path):
        if path.name == "ru.jsonl.zst":
            if r.get("label") not in (None, "ok") or r.get("input"):
                continue
            q, a = r["instruction"], r["output"]
        elif path.name == "dialogue.jsonl.zst":
            pair = r.get("messages", [])[:2]
            if len(pair) != 2 or (pair[0]["role"], pair[1]["role"]) != ("user", "bot"):
                continue
            q, a = (part["content"] for part in pair)
        elif "question" in r:
            q, a = r["question"], r["answer"]
        else:
            continue
        if isinstance(q, str) and len(q) <= 110 and permitted(q, a):
            s = masked(q)
            if FACTUAL.search(s) and not EXCLUDE.search(s):
                yield s


def examples(data, external=128):
    seen = set()
    records = []

    def add(s, target, split, source):
        if not s or s in seen:
            return False
        records.append((s, TURNS.index(target), split, source))
        seen.add(s)
        return True

    with (data / "affect.tsv").open(encoding="utf8") as f:
        for line in f:
            if not line.strip() or line.startswith("#"):
                continue
            split, tag, questions = line.rstrip().split("\t")
            for q in questions.split("|"):
                if split not in ("train", "dev", "test") or not add(
                    masked(q), tag, split, "original"
                ):
                    raise ValueError("invalid or duplicate affect data")
    for intent, _, questions, _ in dialogue(data / "dialogue.tsv"):
        tag = next(
            (k for k, intents in DIALOGUE_ACTS.items() if intent in intents), "neutral"
        )
        for q in questions:
            add(masked(q), tag, "train", "dialogue")
    for name, file in (
        ("alpaca", "ru.jsonl.zst"),
        ("saiga", "dialogue.jsonl.zst"),
        ("ruqa", "qa.jsonl"),
    ):
        path = data / "raw" / file
        if external and path.is_file():
            accepted = 0
            for s in public_questions(path):
                # Keep disjoint factual questions as weak diagnostic controls.
                split = (
                    "train"
                    if accepted < external
                    else ("public_dev" if accepted < external + 64 else "public_probe")
                )
                accepted += add(s, "neutral", split, name)
                if accepted >= external + 96:
                    break
    return sorted(records, key=lambda r: len(r[0]))


def lexical_matrix(items):
    indices = []
    indptr = [0]
    for s in items:
        indices.extend(lexical(s))
        indptr.append(len(indices))
    values = np.repeat(1.0 / np.sqrt(np.maximum(1, np.diff(indptr))), np.diff(indptr))
    return csr_matrix((values, indices, indptr), shape=(len(items), BINS))


def fit(x, y, weight, penalty):
    """Class-balanced, L2-regularized multinomial regression."""
    rows = np.arange(len(y))
    shape = (x.shape[1] + 1, len(TURNS))

    def loss(params):
        m = params.reshape(shape)
        scores = x @ m[:-1] + m[-1]
        lp = log_softmax(scores, axis=1)
        value = -weight @ lp[rows, y] + 0.5 * penalty * np.sum(m[:-1] ** 2)
        delta = np.exp(lp)
        delta[rows, y] -= 1.0
        delta *= weight[:, None]
        grad = np.vstack((x.T @ delta + penalty * m[:-1], delta.sum(0)))
        return value, grad.ravel()

    opt = minimize(
        loss,
        np.zeros(np.prod(shape)),
        method="L-BFGS-B",
        jac=True,
        options={"maxiter": 240, "ftol": 1.0e-8},
    )
    if not opt.success:
        raise RuntimeError(opt.message)
    params = opt.x.reshape(shape).astype(np.float32)
    return params[:-1], params[-1]


def quality(p, y, details=False):
    prediction = p.argmax(1)
    confusion = np.zeros((len(TURNS), len(TURNS)), int)
    np.add.at(confusion, (y, prediction), 1)
    y_hot = np.eye(len(TURNS))[y]
    f1 = 2.0 * np.diag(confusion) / np.maximum(1, confusion.sum(0) + confusion.sum(1))
    result = {
        "n": len(y),
        "accuracy": float(np.mean(y == prediction)),
        "macro_f1": float(f1.mean()),
        "nll": float(-np.log(np.maximum(1.0e-9, p[np.arange(len(y)), y])).mean()),
        "brier": float(np.square(p - y_hot).sum(1).mean()),
    }
    if details:
        result.update(f1=dict(zip(TURNS, f1.tolist())), confusion=confusion.tolist())
    return result


def calibrate(logits, y):
    def loss(w):
        scores = np.tensordot(w, logits, 1)
        # Shrink towards unit temperature on this very small development set.
        return -np.mean(log_softmax(scores, 1)[np.arange(len(y)), y]) + 0.01 * np.sum(
            (w - 1) ** 2
        )

    return minimize(
        loss, np.ones(len(logits)), bounds=[(0.0, 4.0)] * len(logits)
    ).x.astype(np.float32)


def quantize(w):
    scale = np.maximum(1.0e-7, np.max(np.abs(w), axis=0) / 127.0)
    return np.rint(w / scale).astype(np.int8), scale.astype(np.float32)


def experiment(embeddings, lex, y, split, sources, include_public):
    own = np.isin(sources, ["original", "dialogue"])
    train = (split == "train") & (own | include_public)
    dev = split == "dev"
    test = split == "test"
    center = embeddings[train].mean(0)
    x = angular(embeddings, center).astype(np.float64)
    target = y[train]
    weight = np.where(own[train], 1.0, PUBLIC_WEIGHT)
    weight /= np.bincount(target, weights=weight)[target] ** 0.75
    weight *= np.count_nonzero(train & own) / weight.sum()
    weights = {"center": center}
    bias = []
    logits = []
    quantized = []
    for name, matrix in (("sem", x), ("lex", lex)):
        head, b = fit(matrix[train], target, weight, penalty=0.12)
        q, scale = quantize(head)
        weights[name] = q
        weights[name + "_scale"] = scale
        bias.append(b)
        logits.append(matrix @ head + b)
        quantized.append(matrix @ (q * scale) + b)
    weights["bias"] = np.stack(bias)
    logits = np.stack(logits)
    quantized = np.stack(quantized)
    mix = calibrate(quantized[:, dev], y[dev])
    lex_temp = calibrate(quantized[1:, dev], y[dev])
    sem_temp = calibrate(quantized[:1, dev], y[dev])
    weights["mix"] = np.concatenate([mix, lex_temp])
    predictions = {
        "semantic": softmax(sem_temp * quantized[0], axis=1),
        "lexical": softmax(lex_temp * quantized[1], axis=1),
        "joint_fp32": softmax(np.tensordot(mix, logits, 1), axis=1),
        "joint_int8": softmax(np.tensordot(mix, quantized, 1), axis=1),
    }
    report = {
        "train": int(train.sum()),
        "development": quality(predictions["joint_int8"][dev], y[dev]),
        "test": {
            name: quality(p[test], y[test], name == "joint_int8")
            for name, p in predictions.items()
        },
        "temperatures": {
            "semantic_only": sem_temp.item(),
            "lexical_only": lex_temp.item(),
            "joint": mix.tolist(),
        },
    }
    for group in ("public_dev", "public_probe"):
        p = predictions["joint_int8"][split == group]
        if len(p):
            report[group] = {
                "n": len(p),
                "predicted_neutral": int((p.argmax(1) == 0).sum()),
                "predicted_bright": int(np.isin(p.argmax(1), (1, 2)).sum()),
                "nll": float(np.mean(-np.log(p[:, 0]))),
            }
    return weights, report, predictions


def estimate_discounts(cache, models):
    """Shrink confidence for known label/basis pairs with measured false positives."""
    path = cache / "ambient.npz"
    if not path.is_file() or not (models / "events.npz").is_file():
        return np.ones(2, np.float32), None
    with np.load(models / "events.npz", allow_pickle=False) as data:
        weights = dict(data)
    with np.load(path, allow_pickle=False) as data:
        folds = data["fold"]
        use = folds >= 4
        labels, preds, states = [data[k][use] for k in ("target", "y", "h")]
    records = []
    for fold, label, yy, hh in zip(folds[use], labels, preds, states):
        for a, b in zip(yy, hh):
            code, p, basis = choose(a, b, weights)
            if code in ESC_LABELS:
                correct = label < len(GROUPS) and code in GROUPS[label]
                records.append((fold, int(basis == "custom"), p, int(correct)))
    fold, basis, p, y = np.asarray(records).T
    factors = []
    for i in range(2):
        keep = (basis == i) & (fold == 4)
        # Scalar least squares with a two-sample prior towards preserving p.
        factor = (2.0 + p[keep] @ y[keep]) / (2.0 + p[keep] @ p[keep])
        factors.append(float(np.clip(factor, 0.1, 1.0)))
    discounts = np.asarray(factors, np.float32)
    q = p * discounts[basis.astype(int)]
    metrics = {}
    for key, f in (("development", 4), ("test", 5)):
        keep = fold == f
        metrics[key] = {
            "fold": f,
            "clips": int((folds == f).sum()),
            "matching_windows": int(keep.sum()),
            "original_brier": float(np.mean((p[keep] - y[keep]) ** 2)),
            "calibrated_brier": float(np.mean((q[keep] - y[keep]) ** 2)),
        }
    return discounts, dict(
        by_basis=dict(zip(("general", "custom"), factors)), **metrics
    )


def train(data, base, models, out, report, external):
    start = time.perf_counter()
    records = examples(data, external)
    text, y, split, sources = zip(*records)
    y, split, sources = map(np.asarray, (y, split, sources))
    encoder = Meaning(base, threads=1)
    embeddings = np.concatenate(
        [encoder.encode(text[i : i + 32]) for i in range(0, len(text), 32)]
    )
    lex = lexical_matrix(text)
    primary, full, reference = experiment(embeddings, lex, y, split, sources, True)
    _, own, _ = experiment(embeddings, lex, y, split, sources, False)
    primary["discounts"], audio = estimate_discounts(data / "cache", models)
    out.mkdir(parents=True, exist_ok=True)
    path = out / "affect.npz"
    np.savez_compressed(path, **primary)
    net = TurnModel(out)
    checks = {}
    for name, vectors in (("joint_int8", embeddings), ("lexical", [None] * len(text))):
        deployed = np.stack([net.predict(s, v) for s, v in zip(text, vectors)])
        checks[name] = float(np.abs(deployed - reference[name]).max())
        if checks[name] > 1.0e-4:
            raise ValueError("runtime differs from training")
    record = {
        "turns": TURNS,
        "sources": dict(Counter(sources[split == "train"].tolist())),
        "lexical_bins": BINS,
        "semantic_dimension": 312,
        "l2": 0.12,
        "weak_weight": PUBLIC_WEIGHT,
        "model_bytes": path.stat().st_size,
        "values": sum(a.size for a in primary.values()),
        "runtime_max_abs_error": checks,
        "with_public": full,
        "own_only": own,
        "sound": audio,
        "seconds": round(time.perf_counter() - start, 3),
    }
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(
        json.dumps(record, indent=2, allow_nan=False) + "\n", encoding="utf8"
    )
    print(record["sources"], record["model_bytes"], record["seconds"], flush=True)
    print("development", full["development"])
    print("weights", full["temperatures"])
    print("sound", audio)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--base", type=Path, default=Path(".local/models"))
    parser.add_argument("--models", type=Path, default=Path("models"))
    parser.add_argument("--out", type=Path, default=Path("models"))
    parser.add_argument(
        "--report", type=Path, default=Path("reports/affect_train.json")
    )
    parser.add_argument("--external", type=int, default=128)
    args = parser.parse_args()
    if not 0 <= args.external <= 1000:
        parser.error("--external must be between 0 and 1000")
    train(**vars(args))
