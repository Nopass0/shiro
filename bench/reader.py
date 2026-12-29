"""Train and evaluate a local passage ranker. No question strings in model assets."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import subprocess
import unicodedata
from pathlib import Path

import numpy as np

from scripts.get_reader import REV, download

D, H, TOP = 32, 32, 48
BASE = Path("runs/reader")
SEED = 373917


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def normalize(s):
    return " ".join(
        unicodedata.normalize("NFKC", s)
        .strip()
        .lower()
        .replace("ё", "е")
        .replace("\u0301", "")
        .split()
    )


def load():
    import pyarrow.parquet as pq

    def rows(split):
        # Keep one physical line per source passage and retain all offsets only
        # in the public source, outside the build tree.
        arr = pq.read_table(download(split), use_threads=False)
        for r in arr.to_pylist():
            if not r["id"].startswith("russian-"):
                continue
            r["context"] = " ".join(r["context"].split())
            r["question"] = " ".join(r["question"].split())
            yield r

    a, b = list(rows("train")), list(rows("validation"))
    deny = {k: {normalize(r[k]) for r in b} for k in ("context", "question", "title")}
    keep = [r for r in a if all(normalize(r[k]) not in deny[k] for k in deny)]
    valid_titles = {
        r["title"]
        for r in keep
        if int(hashlib.sha256(normalize(r["title"]).encode()).hexdigest()[:8], 16) % 10
        == 0
    }
    valid = [r for r in keep if r["title"] in valid_titles]
    keys = {k: {normalize(r[k]) for r in valid} for k in deny}
    fit = [r for r in keep if all(normalize(r[k]) not in keys[k] for k in deny)]
    print(
        "Russian train, after filtering, fit, dev, final",
        len(a),
        len(keep),
        len(fit),
        len(valid),
        len(b),
    )
    return fit, valid, b


def prepare(base, final, prefix):
    fit, dev, test = load()
    base.mkdir(parents=True, exist_ok=True)
    binary = base / "prepare"
    src = Path("src/reader/rank.rs").read_text()
    if "pub const PREFIX: usize = 6;" not in src:
        raise ValueError("unexpected prefix default")
    (base / "rank.rs").write_text(
        src.replace(
            "pub const PREFIX: usize = 6;", f"pub const PREFIX: usize = {prefix};"
        )
    )
    (base / "prepare.rs").write_text(
        Path("bench/reader.rs").read_text().replace("../src/reader/rank.rs", "rank.rs")
    )
    subprocess.run(
        ["rustc", "-O", "--edition=2021", str(base / "prepare.rs"), "-o", str(binary)],
        check=True,
    )
    corpora = [("fit", fit, fit), ("dev", dev, fit + dev)]
    if final:
        corpora = [("held", test, test), ("long", test, fit + dev + test)]
    for name, queries, passages in corpora:
        folder = base / name
        folder.mkdir(exist_ok=True)
        lines = list(dict.fromkeys(r["context"] for r in passages))
        random.Random(SEED).shuffle(lines)
        ids = {v: i for i, v in enumerate(lines)}
        titles = {r["title"]: k for k, r in enumerate(queries)}
        out = [(ids[r["context"]], r["question"]) for r in queries]
        (folder / "lines.txt").write_bytes("".join(v + "\n" for v in lines).encode())
        (folder / "queries.tsv").write_bytes(
            "".join(f"{i}\t{q}\n" for i, q in out).encode()
        )
        np.save(folder / "groups.npy", np.array([titles[r["title"]] for r in queries]))
        subprocess.run([str(binary), str(folder)], check=True)


def table(base, name):
    folder = base / name
    groups = np.load(folder / "groups.npy")
    n = len(groups)
    rows = np.fromfile(folder / "candidates.f32", dtype="<f4").reshape(-1, D + 6)
    idx = rows[:, 0].astype(int)
    j = (
        np.arange(len(idx))
        - np.cumsum(np.bincount(idx, minlength=n))[idx]
        + np.bincount(idx, minlength=n)[idx]
    )
    values = np.zeros((n, TOP, D + 6), dtype="f")
    values[:, :, 1] = -1
    values[idx, j] = rows
    assert np.max(values[:, :, 2].sum(axis=1)) <= 1
    return values, groups


def metrics(rows, pred):
    hit = rows[:, :, 2].astype(bool)
    mask = rows[:, :, 1] < 0
    score = np.where(mask, -np.inf, pred)
    indices = np.argsort(-score, axis=1, kind="stable")
    sorted_hit = np.take_along_axis(hit, indices, axis=1)
    return {
        **{
            f"hit{n}": int(np.any(sorted_hit[:, :n], axis=1).sum())
            for n in (1, 3, 5, TOP)
        },
        "mrr": round(float(np.mean(sorted_hit @ (1 / np.arange(1, TOP + 1)))), 6),
    }, sorted_hit[:, 0]


def paired(a, b, groups):
    # Resample articles, not candidates. Preserve questions per sampled article.
    keys, idx = np.unique(groups, return_inverse=True)
    delta = np.bincount(idx, (b.astype(float) - a))
    n = np.bincount(idx)
    rng = np.random.default_rng(39966)
    curves = []
    for _ in range(40):
        take = rng.integers(len(keys), size=(250, len(keys)))
        curves.extend(delta[take].sum(axis=1) / n[take].sum(axis=1))
    return {
        "articles": len(keys),
        "gain": int((~a & b).sum()),
        "loss": int((a & ~b).sum()),
        "difference": round(float(delta.sum() / n.sum()), 6),
        "interval95": np.quantile(curves, [0.025, 0.975]).round(6).tolist(),
    }


def model():
    import torch

    return torch.nn.Sequential(
        torch.nn.Linear(D, H), torch.nn.Tanh(), torch.nn.Linear(H, 1)
    )


def predict(m, rows):
    import torch

    with torch.no_grad():
        return m(torch.tensor(rows[:, :, 6:])).squeeze(-1).numpy()


def encode(m):
    a = np.concatenate([v.detach().numpy().flatten() for v in m.parameters()]).astype(
        "<f4"
    )
    assert len(a) == D * H + H * 2 + 1 and np.isfinite(a).all()
    return a.tobytes()


def decode(buf):
    import torch

    params = np.frombuffer(buf, dtype="<f4")
    assert np.isfinite(params).all()
    offset = 0
    m = model()
    with torch.no_grad():
        for p in m.parameters():
            end = offset + p.numel()
            p.copy_(torch.tensor(params[offset:end].reshape(p.shape)))
            offset = end
    if offset != len(params):
        raise ValueError("wrong byte count")
    return m


def evaluate(m, base, name):
    data, groups = table(base, name)
    pred = predict(m, data)
    simple, h1 = metrics(data, data[:, :, 3])
    bm, _ = metrics(data, data[:, :, 6])
    learned, h2 = metrics(data, pred)
    folder = base / name
    return {
        "questions": len(groups),
        "passages": sum(1 for _ in (folder / "lines.txt").open("rb")),
        "lines_sha256": digest(folder / "lines.txt"),
        "questions_sha256": digest(folder / "queries.tsv"),
        "bm25_within_candidates": bm,
        "lexical": simple,
        "network": learned,
        "paired_with_lexical": paired(h1, h2, groups),
    }


def train(base, epochs, seed, lr, optim):
    import torch
    import torch.nn.functional as F

    from shira.optim import ShiraStep, state_bytes

    torch.set_num_threads(1)
    torch.manual_seed(seed)
    data, _ = table(base, "fit")
    dev, _ = table(base, "dev")
    keep = data[:, :, 2].sum(axis=1) > 0
    tgt = torch.from_numpy(np.argmax(data[keep, :, 2], axis=1))
    x = torch.tensor(data[keep, :, 6:])
    mask = torch.tensor(data[keep, :, 1] < 0)
    m = model()
    opt = (ShiraStep if optim == "shiro" else torch.optim.AdamW)(
        m.parameters(), lr=lr, weight_decay=0.0
    )
    best = -1
    new = base / f"{optim}-{seed}"
    new.mkdir(exist_ok=True)
    print(
        optim,
        "ceiling",
        len(tgt),
        "fit",
        len(data),
        "dev",
        len(dev),
        "lexical",
        metrics(dev, dev[:, :, 3])[0],
    )
    log = []
    for epoch in range(1, epochs + 1):
        loss = 0.0
        for ids in torch.randperm(len(x)).split(96):
            opt.zero_grad(set_to_none=True)
            y = m(x[ids]).squeeze(-1).masked_fill(mask[ids], -1e5)
            val = F.cross_entropy(y, tgt[ids])
            val.backward()
            opt.step()
            loss += val.item() * len(ids)
        pred = predict(m, dev)
        score = metrics(dev, pred)[0]
        row = {"epoch": epoch, "loss": round(loss / len(x), 6), **score}
        log.append(row)
        if epoch in (1, epochs) or epoch % 8 == 0:
            print(row, flush=True)
        if score["mrr"] > best:
            best = score["mrr"]
            chosen = epoch
            (new / "reader.bin").write_bytes(encode(m))
    net = decode((new / "reader.bin").read_bytes())
    report = {
        "seed": seed,
        "epochs": epochs,
        "lr": lr,
        "optimizer": optim,
        "batch": 96,
        "selected_on_dev_mrr": chosen,
        "state_bytes": state_bytes(opt),
        "parameter_count": sum(x.numel() for x in net.parameters()),
        "weights": digest(new / "reader.bin"),
        "source_revision": REV,
        "fit_queries": len(data),
        "fit_targets_in_top48": len(tgt),
        "dev": evaluate(net, base, "dev"),
        "learning": log,
    }
    (new / "learn.json").write_text(json.dumps(report, indent=2) + "\n")
    print(
        "selected",
        chosen,
        report["dev"]["network"],
        report["dev"]["paired_with_lexical"],
    )


def final(base, net, output):
    report = json.loads((net.parent / "learn.json").read_bytes())
    if report["weights"] != digest(net):
        raise ValueError("frozen weights changed")
    m = decode(net.read_bytes())
    for name in ("held", "long"):
        report[name] = evaluate(m, base, name)
        print(name, report[name])
    report["prefix"] = 6
    report["selection"] = (
        "Highest dev MRR over suffix-only and prefix lengths 4,5,6,7, both optimizers, 48 epochs, fixed seed"
    )
    variants = []
    for k in (0, 4, 5, 6, 7):
        for name in ("shiro", "adamw"):
            src = base.parent / f"k{k}" / f"{name}-{SEED}" / "learn.json"
            if src.exists():
                d = json.loads(src.read_bytes())
                variants.append(
                    {
                        "prefix": k,
                        "optimizer": name,
                        "epoch": d["selected_on_dev_mrr"],
                        "bytes": d["state_bytes"],
                        "lexical": d["dev"]["lexical"],
                        "network": d["dev"]["network"],
                        "weights": d["weights"],
                    }
                )
    report["variants"] = variants
    output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["prepare", "prepare-final", "train", "final"])
    p.add_argument("--base", type=Path, default=BASE)
    p.add_argument("--prefix", type=int, default=6, choices=(0, 4, 5, 6, 7))
    p.add_argument("--epochs", type=int, default=48)
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--lr", type=float, default=0.007)
    p.add_argument("--optim", choices=["adamw", "shiro"], default="shiro")
    p.add_argument("--weights", type=Path)
    p.add_argument("--out", type=Path, default=Path("reports/reader.json"))
    a = p.parse_args()
    if a.mode.startswith("prepare"):
        prepare(a.base, a.mode == "prepare-final", a.prefix)
    elif a.mode == "train":
        train(a.base, a.epochs, a.seed, a.lr, a.optim)
    else:
        final(a.base, a.weights, a.out)
