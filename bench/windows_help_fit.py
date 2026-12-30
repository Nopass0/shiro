"""Learn support for short technical answers. No personal prompts or model-generated labels."""

from __future__ import annotations

import argparse
import json
import random
import time
from collections import Counter
from pathlib import Path

import numpy as np

from shira.reply_match import matrix, normalize, view
from shira.windows_help import (
    HID,
    NFEAT,
    Help,
    applicable,
    candidates,
    checksum,
    examples,
    read,
    restrict,
)

TABLE = Path("data/windows_help.tsv")
BASE = Path(".local/models")
OUTSIDE = Path("data/windows_help_outside.tsv")
CONTRAST = Path("data/windows_help_contrasts.tsv")
DEV = Path("data/windows_help_dev.tsv")
FILE = "windows_help.npz"


def lines(path):
    return [
        q.strip()
        for q in path.read_text("utf8").splitlines()
        if q.strip() and not q.startswith("#")
    ]


def challenges(path=DEV):
    return [
        (k if k != "-" else "", q)
        for k, q in (line.split("\t", 1) for line in lines(path))
    ]


def mixed(cards):
    """Leave each indexed prompt out while building its own features."""
    data = []
    rng = random.Random(1752)
    for i, c in enumerate(cards):
        for k, q in enumerate(c.queries):
            data.append((i, q, (i, k)))
            parts = q.split()
            if len(parts) >= 5:
                picked = rng.randrange(1, len(parts) - 1)
                if parts[picked] not in {"в", "на", "и", "у", "за"}:
                    parts.pop(picked)
                else:
                    parts.insert(1, "быстро")
                data.append((i, " ".join(parts), (i, k)))
            if len(parts) >= 4:
                # Change discourse markers independently of the answer.
                for start in ("Подскажи как мне", "Чем быстро"):
                    data.append(
                        (i, normalize(start + " " + " ".join(q.split()[1:])), (i, k))
                    )
            if k in {0, 2}:
                # Hard distractors keep the same keywords but require a new
                # setting, exception or tool absent from the passage.
                fragment = rng.choice(
                    [
                        "на чужом устройстве",
                        "с таймером",
                        "для печати на бумаге",
                        "по сетевому подключению",
                        "по голосовому вызову",
                        "и отключить синхронизацию",
                        "с другого диска",
                        "с помощью макроса",
                        "без установки программы",
                        "и включить резервное копирование",
                        "в облачном сервисе",
                        "только для администратора",
                        "после сброса компьютера",
                        "и запретить доступ",
                        "по умолчанию на постоянной основе",
                        "автоматом каждые пять минут",
                        "сразу для нескольких пользователей",
                    ]
                )
                data.append((-1, q + " " + fragment, (i, k)))
    for key in lines(OUTSIDE)[:36] + lines(CONTRAST):
        data.append((-1, normalize(key), None))
    # Different tasks used in other parts of Shiro. No test prompts.
    for row in lines(Path("data/answers.tsv")):
        if row.startswith(("race.", "pc.")):
            continue
        for q in row.split("\t")[2].split("|")[:3]:
            data.append((-1, normalize(q), None))
    return data


def fit(x, y, seed=1561, steps=320):
    import torch
    from torch import nn

    from shira.optim import ShiraStep, state_bytes

    torch.set_num_threads(1)
    torch.manual_seed(seed)
    mean = x.mean(0)
    scale = x.std(0).clip(0.035)
    data = torch.from_numpy(((x - mean) / scale).clip(-5, 5).astype(np.float32))
    ref = torch.from_numpy(y.astype(np.float32))
    model = nn.Sequential(nn.Linear(NFEAT, HID), nn.Tanh(), nn.Linear(HID, 1))
    opt = ShiraStep(model.parameters(), lr=0.004)
    losses = []
    for step in range(steps):
        opt.param_groups[0]["lr"] = 0.004 * (1.0 - 0.90 * step / steps)
        pred = model(data).flatten()
        loss = nn.functional.binary_cross_entropy_with_logits(
            pred, ref, pos_weight=torch.tensor(2.5)
        )
        if step in {0, steps - 1}:
            losses.append(round(loss.item(), 6))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    w, b, p, c = [m.detach().numpy() for m in model.parameters()]
    return (mean, scale, w, b, p[0], c), {
        "seed": seed,
        "steps": steps,
        "losses": losses,
        "train_pairs": len(y),
        "positive": int(y.sum()),
        "params": sum(m.numel() for m in model.parameters()),
        "state_bytes": state_bytes(opt),
    }


def predict(model, query, vector, mode, threshold):
    q = normalize(query)
    a = view(q)
    if mode == "nearest":
        return model.cards[int((model.embeddings @ vector).argmax()) // 4].key
    if mode == "scoped":
        allowed = restrict(query)
        options = [i for i, c in enumerate(model.cards) if applicable(c, a, allowed)]
        if options:
            sims = (model.embeddings @ vector).reshape(-1, 4)
            return model.cards[max(options, key=lambda i: float(sims[i].max()))].key
        return ""
    result = model.choose(a, vector, query, cut=threshold)
    return result[0].key if result is not None else ""


def score(model, cases, features, mode="neural", threshold=None, verbose=False):
    counts = Counter()
    for (expected, q), vector in zip(cases, features, strict=True):
        reply = predict(model, q, vector, mode, threshold)
        label = (
            "abstain"
            if not expected and not reply
            else "outside"
            if not expected
            else "miss"
            if not reply
            else "correct"
            if expected == reply
            else "wrong"
        )
        counts[label] += 1
        if verbose and label in {"outside", "wrong", "miss"}:
            print(label, expected, reply, q)
    return {k: counts[k] for k in ("correct", "miss", "wrong", "outside", "abstain")}


def train(dest, encoder):
    cards = read(TABLE)
    qs = [s for c in cards for s in c.queries]
    views = examples(cards)
    train = mixed(cards)
    dev = challenges() + [("", q) for q in lines(OUTSIDE)[:36]]
    assert not {normalize(q) for _, q in challenges()} & {
        normalize(q) for _, q, _ in train
    }
    all_q = list(
        dict.fromkeys([*qs, *(q for _, q, _ in train), *(normalize(q) for _, q in dev)])
    )
    vec = dict(zip(all_q, matrix(all_q, encoder), strict=True))
    embeddings = np.stack([vec[q] for q in qs])
    x, y = [], []
    for idx, q, omit in train:
        for i, row in candidates(
            view(q), vec[q], views, embeddings, cards, restrict(q), omit, training=True
        ):
            x.append(row)
            y.append(float(i == idx))
    weights, report = fit(np.stack(x), np.asarray(y))

    def save(threshold):
        np.savez(
            dest / FILE,
            digest=checksum(TABLE),
            cut=np.array(threshold),
            embeddings=embeddings,
            **{f"w{i}": v for i, v in enumerate(weights)},
        )

    save(0.0)
    model = Help(dest)
    encoded = np.stack([vec[normalize(q)] for _, q in dev])
    attempts = []
    for t in np.arange(0, 8.5, 0.5).tolist():
        row = score(model, dev, encoded, threshold=t)
        value = row["correct"] - 7 * row["outside"] - 14 * row["wrong"]
        attempts.append((value, t, row))
    _, threshold, best = max(attempts, key=lambda v: (v[0], -abs(v[1])))
    save(threshold)
    print("fit", report, "threshold", threshold, "dev", best, flush=True)
    score(model, dev, encoded, threshold=threshold, verbose=True)
    return {
        **report,
        "cut": threshold,
        "dev_plus_fit_negatives": best,
        "index_queries": len(qs),
        "topics": len(cards),
    }


def evaluate(dest, encoder, cases, verbose):
    model = Help(dest)
    vect = matrix([normalize(q) for _, q in cases], encoder)
    results = {
        mode: score(model, cases, vect, mode=mode, verbose=verbose and mode == "neural")
        for mode in ("nearest", "scoped", "neural")
    }
    elapsed = []
    for (_, q), f in zip(cases, vect, strict=True):
        then = time.perf_counter()
        predict(model, q, f, "neural", None)
        elapsed.append(1000 * (time.perf_counter() - then))
    results["p50_p95_ms_no_encoder"] = np.round(
        np.percentile(elapsed, [50, 95]), 4
    ).tolist()
    return results


if __name__ == "__main__":
    from shira.semantic import Meaning

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dest", type=Path)
    p.add_argument("--fit", action="store_true")
    p.add_argument("--test", type=Path)
    p.add_argument("--verbose", action="store_true")
    args = p.parse_args()
    args.dest.mkdir(parents=True, exist_ok=True)
    encoder = Meaning(BASE)
    if args.fit:
        result = train(args.dest, encoder)
        result["dev"] = evaluate(args.dest, encoder, challenges(), False)
        (args.dest / "fit.json").write_text(
            json.dumps(result, indent=2) + "\n", encoding="utf8"
        )
    if args.test:
        cases = challenges(args.test)
        if args.test.stem == "windows_help_test":
            cases.extend(("", q) for q in lines(OUTSIDE)[36:])
        test = evaluate(args.dest, encoder, cases, args.verbose)
        print(test)
        (
            args.dest / (args.test.stem.removeprefix("windows_help_") + ".json")
        ).write_text(json.dumps(test, indent=2) + "\n", encoding="utf8")
