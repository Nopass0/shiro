"""Train the small Rust-embedded sentence selector. Contexts stay local."""

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

import numpy as np
import torch

from bench import reader
from shira.optim import ShiraStep, state_bytes

D, H = 64, 24
PATH = Path("runs/reader/focus-set")
SEED = 81173


def cases(rows):
    for r in rows:
        answers = [" ".join(t.split()) for t in r["answers"]["text"] if t.strip()]
        yield (r["question"], r["context"], answers, r["title"])


def prep(folder, items, driver):
    folder.mkdir(parents=True, exist_ok=True)
    text = folder / "rows.tsv"
    result = folder / "candidates.f32"
    text.write_text("".join(f"{q}\t{row}\n" for q, row, _, _ in items))
    subprocess.run([driver, text, result], check=True)
    raw = np.fromfile(result, dtype="<f4").reshape(-1, D + 3)
    ids = raw[:, 0].astype(int)
    lengths = np.bincount(ids, minlength=len(items))
    parts = np.cumsum(lengths)
    x = np.zeros((len(items), lengths.max(), D), dtype="f")
    y = np.zeros(x.shape[:2], bool)
    valid = np.zeros_like(y)
    positions = np.zeros(x.shape[:2] + (2,), dtype="i")
    titles = {s: i for i, (_, _, _, s) in enumerate(items)}
    groups = np.array([titles[s] for _, _, _, s in items])
    for i, (_, row, answers, _) in enumerate(items):
        r = row.encode()
        for j, p in enumerate(raw[parts[i] - lengths[i] : parts[i]]):
            text = r[int(p[1]) : int(p[2])].decode()
            # Exact, case-sensitive substring in any of the original answers.
            y[i, j] = any(answer in text for answer in answers)
            positions[i, j] = p[1:3]
            x[i, j] = p[3:]
            valid[i, j] = True
    print(
        folder,
        "queries",
        len(x),
        "features",
        len(ids),
        "max",
        max(lengths),
        "labels",
        y.any(1).sum(),
        "multi",
        (lengths > 1).sum(),
        flush=True,
    )
    np.savez_compressed(
        folder / "set.npz", x=x, y=y, positions=positions, valid=valid, groups=groups
    )


def prepare(root, final):
    root.mkdir(parents=True, exist_ok=True)
    exe = root / "rows"
    subprocess.run(
        ["rustc", "-O", "--edition=2021", "bench/reader_focus.rs", "-o", exe],
        check=True,
    )
    fit, dev, held = reader.load()
    if final:
        prep(root / "final", list(cases(held)), exe)
    else:
        prep(root / "train", list(cases(fit)), exe)
        prep(root / "dev", list(cases(dev)), exe)


def model():
    return torch.nn.Sequential(
        torch.nn.Linear(D, H), torch.nn.Tanh(), torch.nn.Linear(H, 1)
    )


def read(root, split):
    src = np.load(root / split / "set.npz")
    return {k: src[k] for k in src.files}


def predict(m, table):
    with torch.no_grad():
        s = m(torch.tensor(table["x"])).squeeze(-1).numpy()
        return np.where(table["valid"], s, -1e6)


def report(m, d):
    score = predict(m, d)
    best = score.argmax(axis=1)
    hit = d["y"][np.arange(len(best)), best]
    multi = d["valid"].sum(1) > 1
    bm = np.where(d["valid"], d["x"][:, :, 0] + d["x"][:, :, 2] * 0.3, -1e5).argmax(
        axis=1
    )
    prior = d["y"][np.arange(len(bm)), bm]
    probability = torch.tensor(score).softmax(1).max(1).values.numpy()
    threshold = {}
    for t in (0.5, 0.6, 0.7, 0.8, 0.9):
        confident = (probability >= t) & multi
        threshold[str(t)] = {
            "offer": int(confident.sum()),
            "covered": int(hit[confident].sum()),
        }
    return {
        "questions": len(hit),
        "covered": int(hit.sum()),
        "lexical": int(prior.sum()),
        "first": int(d["y"][:, 0].sum()),
        "ceiling": int(d["y"].any(1).sum()),
        "multi": int(multi.sum()),
        "multi_covered": int(hit[multi].sum()),
        "multi_lexical": int(prior[multi].sum()),
        "multi_first": int(d["y"][multi, 0].sum()),
        "multi_by_confidence": threshold,
        "paired": reader.paired(prior, hit, d["groups"]),
    }


def train(base, name, seed=SEED, epochs=40, lr=0.006):
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    m = model()
    src = read(base, "train")
    dev = read(base, "dev")
    mask = (src["valid"].sum(axis=1) > 1) & src["y"].any(axis=1)
    valid = torch.tensor(src["valid"][mask])
    y = torch.tensor(src["y"][mask])
    x = torch.tensor(src["x"][mask])
    keep = valid.sum(0) > 0
    x = x[:, keep]
    valid = valid[:, keep]
    y = y[:, keep]
    opt = (ShiraStep if name == "shiro" else torch.optim.AdamW)(
        m.parameters(), lr=lr, weight_decay=0.0
    )
    best = -1e9
    history = []
    folder = base / f"{name}-{seed}"
    folder.mkdir(exist_ok=True)
    for epoch in range(1, epochs + 1):
        total = 0
        for indices in torch.randperm(len(x)).split(96):
            l = valid[indices].sum(axis=1).max()
            pred = m(x[indices, :l]).squeeze(-1).masked_fill(~valid[indices, :l], -1e5)
            # Multiple answer-bearing sentences may be correct.
            loss = (
                torch.logsumexp(pred, dim=1)
                - torch.logsumexp(pred.masked_fill(~y[indices, :l], -1e5), dim=1)
            ).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            total += loss.item() * len(indices)
        pred = predict(m, dev)
        top = pred.argmax(axis=1)
        count = int(dev["y"][np.arange(len(top)), top].sum())
        mask = dev["y"].any(1)
        ce = -np.log(
            (torch.tensor(pred[mask]).softmax(1).numpy() * dev["y"][mask])
            .sum(1)
            .clip(min=1e-12)
        ).mean()
        history.append(
            {
                "epoch": epoch,
                "loss": round(total / len(x), 5),
                "dev": int(count),
                "nll": round(float(ce), 6),
            }
        )
        if -ce > best:
            best = -ce
            weights = np.concatenate(
                [p.detach().numpy().flatten() for p in m.parameters()]
            ).astype("<f4")
            assert len(weights) == D * H + H * 2 + 1
            (folder / "focus.bin").write_bytes(weights.tobytes())
            selected = epoch
        if epoch == 1 or epoch % 10 == 0:
            print(history[-1], flush=True)
    chosen = load(folder)
    result = {
        "optimizer": name,
        "lr": lr,
        "seed": seed,
        "state_bytes": state_bytes(opt),
        "train_pairs": len(x),
        "batch": 96,
        "epochs": epochs,
        "selected": selected,
        "parameters": len(weights),
        "dev": report(chosen, dev),
        "learning": history,
        "sha256": hashlib.sha256((folder / "focus.bin").read_bytes()).hexdigest(),
    }
    (folder / "learn.json").write_text(json.dumps(result, indent=2) + "\n")
    print(name, selected, result["dev"])


def load(folder):
    weights = np.fromfile(folder / "focus.bin", dtype="<f4")
    m = model()
    pos = 0
    with torch.no_grad():
        for p in m.parameters():
            end = pos + p.numel()
            p.copy_(torch.tensor(weights[pos:end].reshape(p.shape)))
            pos = end
    assert pos == len(weights)
    return m


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["prepare", "train", "evaluate"])
    parser.add_argument("--base", type=Path, default=PATH)
    parser.add_argument("--optim", choices=["shiro", "adamw"], default="shiro")
    parser.add_argument("--seed", type=int, default=SEED)
    cfg = parser.parse_args()
    torch.set_num_threads(1)
    base = cfg.base
    if cfg.stage == "prepare":
        prepare(base, False)
    elif cfg.stage == "train":
        train(base, cfg.optim, cfg.seed)
    else:
        folder = base / f"{cfg.optim}-{cfg.seed}"
        model_path = folder / "focus.bin"
        results = json.loads((folder / "learn.json").read_bytes())
        if reader.digest(model_path) != results["sha256"]:
            raise ValueError("changed weights")
        prepare(base, True)
        results["held"] = report(load(folder), read(base, "final"))
        print(results["held"])
        Path("reports/reader_focus.json").write_text(
            json.dumps(results, indent=2) + "\n"
        )
