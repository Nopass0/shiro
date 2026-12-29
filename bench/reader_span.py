"""Train a 3,889 parameter intra-sentence span scorer with a null answer.

Evaluate by article for Russian TyDi QA, fresh authored office tickets
and contrasts with two or more values in a single sentence. The sentence
selector is frozen. All inputs are produced by the native desktop extractor.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from bench.reader import digest, load
from bench.reader_focus import cases
from bench.reader_values import data
from shira.optim import optimizer, state_bytes

D = 160
H = 24
N = D * H + 2 * H + 1
ROOT = Path("runs/reader/values")
SEED = 491026
BANDS = ("train", "dev", "test")
GROUPS = ("articles", "tickets", "contrasts")


def normalize(s):
    return " ".join(re.findall(r"[^\W_]+", s.replace("́", "").lower().replace("ё", "е")))


def prep(path, items, driver):
    path.mkdir(parents=True, exist_ok=True)
    lines = path / "rows.tsv"
    x = path / "candidates.f32"
    lines.write_text("".join(f"{q}\t{c}\n" for q, c, _, _ in items), encoding="utf-8")
    subprocess.run([driver, lines, x], check=True)
    raw = np.memmap(x, dtype="<f4", mode="r").reshape(-1, D + 3)
    group = raw[:, 0].astype("i")
    sizes = np.bincount(group, minlength=len(items))
    exact = np.zeros(len(raw), bool)
    # Answers and character offsets remain in this temporary training folder.
    best = np.zeros(len(raw), "f")
    intentional = np.zeros(len(items), bool)
    for i, ((_, txt, answers, _), count, end) in enumerate(
        zip(items, sizes, np.cumsum(sizes), strict=True)
    ):
        intentional[i] = not answers
        s = txt.encode()
        positive = {a for text in answers if (a := normalize(text))}
        if not positive:
            continue
        acceptable = [a.split() for a in positive]
        for j in range(end - count, end):
            ans = normalize(s[int(raw[j, 1]) : int(raw[j, 2])].decode())
            exact[j] = ans in positive
            if exact[j]:
                best[j] = 1.0
            else:
                tokens = ans.split()
                for gold in acceptable:
                    if tokens and (tokens[0] in gold or tokens[-1] in gold):
                        pairs = sum(
                            min(gold.count(t), tokens.count(t)) for t in set(tokens)
                        )
                        best[j] = max(best[j], 2 * pairs / (len(tokens) + len(gold)))
    # Candidates are binary, counts and short fractions. Quantization to IEEE
    # FP16 only affects fractional features during training, never prediction.
    np.savez(
        path / "data.npz",
        x=raw[:, 3:].astype("e"),
        sizes=sizes,
        exact=exact,
        quality=best,
        null=intentional,
    )
    del raw
    x.unlink()
    print(path, len(items), sizes.sum(), int(exact.sum()), sum(intentional), flush=True)


def prepare(base, driver, final=False):
    splits = load()
    for i in [2] if final else (0, 1):
        part = BANDS[i]
        groups = (list(cases(splits[i])), *data(part))
        for k, items in zip(GROUPS, groups, strict=True):
            prep(base / part / k, items, driver)


def read(base, split):
    merged = {}
    for j, kind in enumerate(GROUPS):
        with np.load(base / split / kind / "data.npz", allow_pickle=False) as z:
            for field in z.files:
                merged.setdefault(field, []).append(z[field])
            merged.setdefault("source", []).append(np.full(len(z["sizes"]), j))
    out = {key: np.concatenate(values) for key, values in merged.items()}
    sizes = out["sizes"]
    if not out["x"].shape == (int(sizes.sum()), D):
        raise ValueError("training array shape")
    out["starts"] = np.cumsum(sizes) - sizes
    out["match"] = np.array(
        [out["exact"][a : a + n].any() for a, n in zip(out["starts"], sizes)]
    )
    return out


def groups(d, count, rng):
    bins = np.searchsorted([8, 16, 32, 64, 128, 196, 310, 576], d["sizes"], side="left")
    batches = []
    for t in range(int(bins.max()) + 1):
        ids = np.flatnonzero((bins == t) & (d["sizes"] > 0))
        if not len(ids):
            continue
        if rng is not None:
            ids = rng.permutation(ids)
        batches.extend(ids[k : k + count] for k in range(0, len(ids), count))
    if rng is not None:
        rng.shuffle(batches)
    for indices in batches:
        n = d["sizes"][indices]
        span = np.arange(n.max())[None]
        valid = span < n[:, None]
        off = d["starts"][indices, None]
        ix = np.where(valid, off + span, 0)
        yield indices, ix, torch.from_numpy(valid)


def make_model():
    return nn.Sequential(nn.Linear(D, H), nn.Tanh(), nn.Linear(H, 1))


def encode(net):
    return (
        np.concatenate([p.detach().numpy().reshape(-1) for p in net.parameters()])
        .astype("<f4")
        .tobytes()
    )


def load_model(blob):
    a = np.frombuffer(blob, "<f4")
    if a.size != N or not np.isfinite(a).all():
        raise ValueError("invalid span weights")
    m = make_model()
    k = 0
    with torch.no_grad():
        for v in m.parameters():
            v.copy_(torch.from_numpy(a[k : k + v.numel()].copy()).reshape(v.shape))
            k += v.numel()
    return m.eval()


def outputs(net, x, valid):
    z = net(x).squeeze(-1).masked_fill(~valid, -1e8)
    null = torch.zeros((len(x), 1))
    return torch.cat((z, null), 1)


def batch_loss(logits, exact, quality, aux):
    missing = ~exact.any(1, keepdim=True)
    ok = torch.cat((exact, missing), 1)
    gold = logits.masked_fill(~ok, -1e8)
    loss = (logits.logsumexp(1) - gold.logsumexp(1)).mean()
    if aux:
        # Positive partial-credit only when an exact value occurs in the span set.
        reward = torch.cat((quality * (~missing), missing.float()), 1)
        loss = loss - aux * (logits.softmax(1) * reward).sum(1).mean()
    return loss


@torch.no_grad()
def predictions(m, d):
    m.eval()
    n = len(d["sizes"])
    conf = np.zeros(n, "f")
    good = np.zeros(n, bool)
    quality = np.zeros(n, "f")
    for idx, ix, valid in groups(d, 128, None):
        z = outputs(m, torch.from_numpy(d["x"][ix]).float(), valid)
        prob = z.softmax(1)[:, :-1].numpy()
        at = prob.argmax(1)
        item = ix[np.arange(len(at)), at]
        conf[idx] = prob.max(1)
        good[idx] = d["exact"][item]
        quality[idx] = d["quality"][item]
    return conf, good, quality


def numbers(mask, conf, good, quality, cut, d, detail=False):
    said = (conf >= cut) & mask
    hits = said & good
    miss = said & ~good
    wrong = int(miss.sum())
    reaches = int((mask & d["match"]).sum())
    correct = int(hits.sum())
    count = int(mask.sum())
    total = int(said.sum())
    silent = int((mask & d["null"]).sum())
    errors = int((said & d["null"]).sum())
    result = {
        "count": count,
        "answer_possible": reaches,
        "suggestions": total,
        "exact": correct,
        "wrong": wrong,
        "precision": round(correct / max(1, total), 5),
        "coverage": round(total / max(1, count), 5),
        "missing_intentional": silent,
        "failed_to_abstain": errors,
        "mean_token_f1_given_suggestion": round(float(quality[said].mean()), 5)
        if total
        else None,
    }
    if detail:
        result["unrestricted_correct"] = int((mask & good).sum())
    return result


def report(d, pred, cut, detail=False):
    conf, good, quality = pred
    out = {"cut": round(float(cut), 6)}
    for i, name in enumerate(GROUPS):
        mask = d["source"] == i
        out[name] = numbers(mask, conf, good, quality, cut, d, detail)
    out["merit"] = round(
        float(
            np.mean(
                [
                    (out[t]["exact"] - 3.5 * out[t]["wrong"]) / out[t]["count"]
                    for t in GROUPS
                ]
            )
        ),
        6,
    )
    return out


def fit(base, name, seed, steps, lr, aux, path):
    t0 = time.perf_counter()
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    m = make_model()
    training = read(base, "train")
    dev = read(base, "dev")
    path.mkdir(exist_ok=True, parents=True)
    opt = optimizer(name, m.parameters(), lr)
    log = {
        "seed": seed,
        "epochs": steps,
        "lr": lr,
        "overlap_bonus": aux,
        "optimizer": name,
        "params": N,
        "sizes": {
            s: [int((d["source"] == k).sum()) for k in range(3)]
            for s, d in (("train", training), ("dev", dev))
        },
        "history": [],
    }
    best = -1e7
    for epoch in range(1, steps + 1):
        m.train()
        stats = []
        for _, ix, valid in groups(training, 96, rng):
            x = torch.from_numpy(training["x"][ix]).float()
            y = torch.from_numpy(training["exact"][ix]) & valid
            v = torch.from_numpy(training["quality"][ix]) * valid
            logits = outputs(m, x, valid)
            cost = batch_loss(logits, y, v, aux)
            opt.zero_grad(set_to_none=True)
            cost.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 2.5)
            opt.step()
            stats.append(float(cost.detach()))
        out = predictions(m, dev)
        row = max(
            (report(dev, out, c, True) for c in np.arange(0.50, 0.991, 0.025)),
            key=lambda r: r["merit"],
        )
        mscore = row["merit"]
        entry = {
            "epoch": epoch,
            "loss": round(float(np.mean(stats)), 5),
            "cut": row["cut"],
            "merit": mscore,
            "summary": [
                [
                    row[k][v]
                    for v in (
                        "exact",
                        "wrong",
                        "unrestricted_correct",
                        "failed_to_abstain",
                    )
                ]
                for k in GROUPS
            ],
        }
        log["history"].append(entry)
        if mscore > best:
            best = mscore
            state = encode(m)
            (path / "reader-span.bin").write_bytes(state)
            log.update(
                best_epoch=epoch, dev=row, sha256=hashlib.sha256(state).hexdigest()
            )
        if epoch % 3 == 1 or epoch == steps:
            print(path.name, entry, flush=True)
    log.update(state_bytes=state_bytes(opt), seconds=round(time.perf_counter() - t0, 3))
    (path / "fit.json").write_text(json.dumps(log, indent=2) + "\n")
    return log


def run(base, driver, action):
    torch.set_num_threads(1)
    if action in ("prepare", "final-prepare"):
        return prepare(base, driver, action == "final-prepare")
    if action == "fit":
        scores = []
        for name, seed, lr, aux in (
            ("shira", SEED, 0.008, 0),
            ("adamw", SEED, 0.006, 0),
            ("shira", SEED + 17, 0.008, 0.45),
            ("adamw", SEED + 17, 0.006, 0.45),
        ):
            log = fit(base, name, seed, 26, lr, aux, base / f"{name}-{seed}")
            scores.append({k: v for k, v in log.items() if k != "history"})
        best = max(scores, key=lambda r: r["dev"]["merit"])
        summary = {"models": scores, "winner": best["sha256"]}
        src = base / f"{best['optimizer']}-{best['seed']}" / "reader-span.bin"
        if digest(src) != best["sha256"]:
            raise ValueError("wrong snapshot")
        (base / "best.bin").write_bytes(src.read_bytes())
        (base / "dev.json").write_text(json.dumps(summary, indent=2) + "\n")
    if action == "check":
        conf = json.loads((base / "dev.json").read_bytes())
        net = base / "best.bin"
        if digest(net) != conf["winner"]:
            raise ValueError("not the selected weights")
        meta = next(r for r in conf["models"] if r["sha256"] == conf["winner"])
        test = read(base, "test")
        pred = predictions(load_model(net.read_bytes()), test)
        result = report(test, pred, meta["dev"]["cut"], True)
        result["weights"] = conf["winner"]
        (base / "held.json").write_text(json.dumps(result, indent=2) + "\n")
        print(result)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=("prepare", "fit", "final-prepare", "check"))
    p.add_argument("--base", type=Path, default=ROOT)
    p.add_argument("--driver", type=Path, default=Path("runs/reader/span"))
    run(**vars(p.parse_args()))
