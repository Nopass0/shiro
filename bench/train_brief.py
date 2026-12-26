"""Train a small CPU multilabel reader from the public synthetic corpus only."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import time
from pathlib import Path

import numpy as np

from shira.brief_model import BUCKETS, TAGS, Reader, features

SUBJECTS = [
    "Фонарь",
    "Платформа",
    "Альтаир",
    "Высота",
    "Орбита",
    "Исток",
    "Рассвет",
    "Радиус",
    "Новая дорога",
    "Гранат",
    "Тайга 12",
    "Городок",
    "Побережье",
    "Север-Восток",
]
AUTHORS = [
    "Группа учёта",
    "Отдел приёмки",
    "Команда планирования",
    "Центр заявок",
    "Региональный штаб",
    "Южный склад",
    "Управление продаж",
    "Мария Луговая",
    "Секция контроля",
    "Смена А",
    "Сектор поставок",
]
TITLES = [
    "Весенняя заявка",
    "План работ",
    "Печать",
    "Закладки",
    "Результаты за месяц",
    "Помощь по графикам",
    "Путь",
    "Лента",
    "Счета",
    "Офис",
    "Планы",
    "Договор на май",
    "Календарь отдела",
    "Письма по проекту",
    "Редакции",
    "Проверка сумм",
]
PROMPTS = [
    "",
    "",
    "",
    "",
    "Широ, ",
    "Привет, ",
    "Мне нужно ",
    "Давай ",
    "Можно ",
    "Будь добра, ",
    "По возможности ",
    "Пожалуйста, ",
    "Сперва ",
    "Лучше ",
]
CONNECT = (". ", ", ", ", затем ", ", потом ", " и ", ", а дальше ", " — ", ". Ещё ")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def authored(path):
    """Read template families before rendering names or mixing clauses."""
    rows = []
    seen = set()
    for line in path.read_text(encoding="utf8").splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        labels, variants = line.split("\t")
        tags = tuple(labels.split())
        assert tags and set(tags) <= set(TAGS)
        for text in variants.split("|"):
            assert text and text.lower() not in seen, text
            rows.append((text, tags))
            seen.add(text.lower())
    return rows


def partitions(rows, seed):
    """Hold out whole patterns, never just a different name in the same pattern."""
    rng = random.Random(seed)
    buckets = {}
    for item in rows:
        buckets.setdefault(item[1], []).append(item)
    train, dev = [], []
    for group in buckets.values():
        rng.shuffle(group)
        n = max(1, round(len(group) * 0.2))
        train.extend(group[n:])
        dev.extend(group[:n])
    return train, dev


def render(rows, seed, mixes):
    rng = random.Random(seed)

    def substitute(text):
        return (
            text.replace("[P]", rng.choice(SUBJECTS))
            .replace("[S]", rng.choice(AUTHORS))
            .replace("[Q]", rng.choice(TITLES))
        )

    out = []
    for s, tags in rows:
        out.append((substitute(s), tags))
        if "[" in s:
            for _ in range(3):
                out.append((substitute(s), tags))
    for _ in range(mixes):
        a, b = rng.sample(rows, k=2)
        pattern = a[0] + rng.choice(CONNECT) + b[0]
        labels = set(a[1] + b[1])
        if labels.intersection({"other", "unsafe", "stop"}):
            continue
        if any(pair <= labels for pair in ({"up", "down"}, {"zone", "team"})):
            continue
        line = rng.choice(PROMPTS) + substitute(pattern)
        out.append((line, tuple(sorted(labels))))
    return out


def build_matrix(rows):
    from scipy.sparse import csr_matrix

    all_ids, all_x, ends = [], [], [0]
    y = np.zeros((len(rows), len(TAGS)), dtype=np.float32)
    for r, (text, labels) in enumerate(rows):
        ids, x = features(text)
        all_ids.append(ids)
        all_x.append(x)
        ends.append(ends[-1] + len(ids))
        for label in labels:
            y[r, TAGS.index(label)] = 1
    data = np.concatenate(all_x), np.concatenate(all_ids), np.asarray(ends, np.int32)
    return csr_matrix(data, shape=(len(rows), BUCKETS)), y


def fit(x, y, epochs=84):
    """Deterministic full-batch Adam with positive-label weighting and L2."""
    from scipy.special import expit

    w = np.zeros((BUCKETS, y.shape[1]), np.float32)
    m = np.zeros_like(w)
    v = np.zeros_like(w)
    bias = np.full(y.shape[1], -3.25, np.float32)
    tx = x.T.tocsr()
    weight = 1.0 + 2.0 * y
    for i in range(1, epochs + 1):
        err = (expit(x @ w + bias) - y) * weight
        grad = tx @ err + 0.4 * w
        m = 0.9 * m + 0.1 * grad
        v = 0.999 * v + 0.001 * grad**2
        lr = 0.09 * (1.0 - 0.8 * (i - 1) / epochs)
        step = lr * np.sqrt(1 - 0.999**i) / (1 - 0.9**i)
        w -= np.float32(step) * m / (np.sqrt(v) + 1.0e-7)
        bias -= 1.4 * err.mean(axis=0)
    return w, bias


def summarize(y, logits, cut=0.50):
    from scipy.special import expit

    selected = expit(logits) >= cut
    target = y > 0
    tp = int((selected & target).sum())
    fp = int((selected & ~target).sum())
    fn = int((~selected & target).sum())
    return {
        "rows": len(y),
        "all_labels_correct": int(np.all(target == selected, axis=1).sum()),
        "threshold": cut,
        "micro_precision": round(tp / max(1, tp + fp), 5),
        "micro_recall": round(tp / max(1, tp + fn), 5),
        "micro_f1": round(2 * tp / max(1, 2 * tp + fp + fn), 5),
    }


def quantized(w):
    scale = np.maximum(np.abs(w).max(axis=0) / 127.0, np.float32(1.0e-6))
    return np.rint(w / scale).clip(-127, 127).astype(np.int8), scale


def train(path, dest, seed, *, mixes=1400):
    start = time.process_time_ns()
    raw = authored(path)
    train, dev = partitions(raw, seed)
    x, y = build_matrix(render(train, seed, mixes))
    xdev, ydev = build_matrix(render(dev, seed + 1, 0))
    xmix, ymix = build_matrix(render(dev, seed + 1, 210))
    w, bias = fit(x, y)
    qdev, scales = quantized(w)
    development = [
        summarize(ydev, (xdev @ qdev.astype("f4")) * scales + bias, t)
        for t in (0.2, 0.35, 0.5, 0.65, 0.8)
    ]
    mixed = summarize(ymix, (xmix @ qdev.astype("f4")) * scales + bias)
    # Freeze the production weights on all authored training phrases. The
    # externally authored instruction challenge is not touched by this script.
    rows = render(raw, seed, mixes)
    x, y = build_matrix(rows)
    w, bias = fit(x, y)
    q, scale = quantized(w)
    with dest.open("xb") as f:
        np.savez_compressed(
            f,
            version=np.array(1, np.int16),
            tags=np.array(TAGS),
            weights=q,
            scale=scale,
            bias=bias,
        )
    reader = Reader(dest)
    prob = 1 / (1 + np.exp(-np.clip(x @ w + bias, -30, 30)))
    deployed = np.array([list(reader.scores(t).values()) for t, _ in rows])
    return {
        "method": "Synthetic templates. Hold out source patterns for development. Refit on all training templates before the full challenge.",
        "sha256": {
            str(path): sha(path),
            "shira/brief_model.py": sha("shira/brief_model.py"),
            "bench/train_brief.py": sha(__file__),
            "model": sha(dest),
        },
        "seed": seed,
        "authored": len(raw),
        "development_authored": len(dev),
        "development": development,
        "development_with_pairs": mixed,
        "tags": len(TAGS),
        "buckets": BUCKETS,
        "sample_mix_attempts": mixes,
        "fitted": summarize(y, x @ w + bias),
        "bytes": dest.stat().st_size,
        "max_probability_error": round(float(np.abs(prob - deployed).max()), 6),
        "top_tag_parity": int((prob.argmax(axis=1) == deployed.argmax(axis=1)).sum()),
        "cpu_seconds": round((time.process_time_ns() - start) / 1.0e9, 3),
    }


def main():

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path("data/brief_training.tsv"))
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--report", type=Path, required=True)
    p.add_argument("--seed", type=int, default=5193)
    a = p.parse_args()
    if any(f.exists() or f.is_symlink() for f in (a.output, a.report)):
        p.error("choose a fresh output path and report")
    result = train(a.data, a.output, a.seed)
    with a.report.open("x", encoding="utf8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write("\n")
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
