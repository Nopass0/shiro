"""Constrained sentence residual on mixed public and authored comparison data."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess

import numpy as np
import torch

from bench.reader import digest, load, paired
from bench.reader_focus import cases
from bench.reader_office import generate
from shira.optim import ShiraStep, state_bytes

D, H, SEED = 44, 12, 791021
ROOT = Path("runs/reader/roles")
LIMIT = 3.2


def make(base, name, rows, driver):
    qsrc = base / (name + ".tsv")
    buf = base / (name + ".f32")
    qsrc.write_text("".join(q + "\t" + t + "\n" for q, t, *_ in rows), encoding="utf8")
    subprocess.run([driver, qsrc, buf], check=True)
    data = np.fromfile(buf, "<f4").reshape(-1, D + 4)
    ids = data[:, 0].astype(int)
    n = len(rows)
    counts = np.bincount(ids, minlength=n)
    pos = np.arange(len(ids)) - np.repeat(np.cumsum(counts) - counts, counts)
    usable = np.zeros((n, max(counts)), bool)
    usable[ids, pos] = True
    labels = np.zeros_like(usable)
    x = np.zeros((*labels.shape, D + 1), dtype="f")
    x[ids, pos] = data[:, 3:]
    groups = {g: i for i, (*_, g) in enumerate(rows)}
    title = np.array([groups[g] for *_, g in rows])
    for (i, st, end), j in zip(data[:, :3].astype(int), pos, strict=True):
        _, r, answers, _ = rows[i]
        evidence = r.encode()[st:end].decode()
        labels[i, j] = any(ans and ans in evidence for ans in answers)
    if name.startswith("office") and not (labels.sum(1) == 1).all():
        raise RuntimeError(str(rows[np.argmax(labels.sum(1) != 1)]))
    if not np.isfinite(x).all():
        raise ValueError("feature overflow")
    print(name, len(rows), counts.max(), labels.any(1).sum(), len(groups), flush=True)
    np.savez_compressed(
        base / (name + ".npz"), x=x, y=labels, active=usable, groups=title
    )
    if name.startswith("office"):
        (base / (name + ".groups.json")).write_text(json.dumps(groups))


def prepare(base, final=False):
    base.mkdir(exist_ok=True, parents=True)
    driver = base / "features"
    subprocess.run(
        ["rustc", "-O", "--edition=2021", "bench/reader_roles.rs", "-o", driver],
        check=True,
    )
    split = load()
    for i in [2] if final else [0, 1]:
        part = ("train", "dev", "test")[i]
        make(base, "office-" + part, list(generate(part)), driver)
        make(base, "reading-" + part, list(cases(split[i])), driver)


def read(base, k):
    with np.load(base / (k + ".npz")) as z:
        return {s: z[s] for s in z}


def join(src, extra):
    n = max(src["x"].shape[1], extra["x"].shape[1])
    use = [(d["active"].sum(1) > 1) & d["y"].any(1) for d in (src, extra)]

    def pad(d, idx, k):
        z = d[k][idx]
        return np.pad(z, [(0, 0), (0, n - z.shape[1])] + [(0, 0)] * (z.ndim - 2))

    vals = [
        torch.from_numpy(
            np.concatenate([pad(d, u, k) for d, u in zip([src, extra], use)])
        )
        for k in ("x", "y", "active")
    ]
    vals.append(torch.arange(len(vals[0])) >= use[0].sum())
    return vals


class Adapter(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.net = torch.nn.Sequential(
            torch.nn.Linear(D, H), torch.nn.Tanh(), torch.nn.Linear(H, 1)
        )

    def forward(self, x):
        delta = self.net(x[..., 1:]).squeeze(-1)
        return LIMIT * torch.tanh(delta / LIMIT)


def unpack(path):
    raw = np.fromfile(path, dtype="<f4")
    model = Adapter()
    i = 0
    with torch.no_grad():
        for p in model.parameters():
            j = i + p.numel()
            p.copy_(torch.from_numpy(raw[i:j].reshape(p.shape)))
            i = j
    assert i == len(raw)
    return model


def nll(value, y, active):
    pred = value.masked_fill(~active, -1e5)
    return torch.logsumexp(pred, 1) - torch.logsumexp(pred.masked_fill(~y, -1e5), 1)


@torch.no_grad()
def check(model, d, full=False):
    x, y, a = [torch.from_numpy(d[k]) for k in ("x", "y", "active")]
    mask = y.any(1) & (a.sum(1) > 1)
    raw = x[:, :, 0]
    delta = model(x)

    def hits(z):
        i = z.masked_fill(~a, -1e5).argmax(1)
        return y[torch.arange(len(i)), i].numpy()

    old = hits(raw)
    result = hits(raw + delta)
    final = {
        "questions": len(old),
        "baseline": int(old.sum()),
        "residual": int(result.sum()),
        "possible": int(y.any(1).sum()),
        "nll_base": round(nll(raw, y, a)[mask].mean().item(), 6),
        "nll": round(nll(raw + delta, y, a)[mask].mean().item(), 6),
    }
    if full:
        final["paired_by_group"] = paired(old, result, d["groups"])
        final["paired_by_group"]["groups"] = final["paired_by_group"].pop("articles")
        final["evaluated_group_count"] = len(np.unique(d["groups"]))
    return final


def detail(model, base, split):
    name = "office-" + split
    rows = read(base, name)
    result = check(model, rows, True)
    groups = json.loads((base / (name + ".groups.json")).read_text())
    result["breakdown"] = {}
    for group, i in groups.items():
        mask = rows["groups"] == i
        table = check(model, {k: v[mask] for k, v in rows.items()})
        result["breakdown"][group] = [
            table[k] for k in ("baseline", "residual", "questions")
        ]
    return {
        "office": result,
        "reading": check(model, read(base, "reading-" + split), True),
    }


def fit(base, kind="shiro", penalty=0.08, seed=SEED, lr=0.007, epochs=28):
    torch.manual_seed(seed)
    model = Adapter()
    opt = (ShiraStep if kind == "shiro" else torch.optim.AdamW)(
        model.parameters(), lr=lr, weight_decay=0.0
    )
    x, y, active, office = join(
        *(read(base, f"{d}-train") for d in ("reading", "office"))
    )
    # General-domain answer supervision is preserved. Penalise *differences*
    # in the score change inside a general passage (a shared shift has no effect).
    possible = active.sum(1)
    dev = [read(base, f"{d}-dev") for d in ("reading", "office")]
    best = float("inf")
    history = []
    folder = base / (f"{kind}-{seed}-{penalty}")
    folder.mkdir(exist_ok=True)
    dest = folder / "roles.bin"
    for epoch in range(1, epochs + 1):
        total = 0.0
        for idx in torch.randperm(len(x)).split(96):
            l = possible[idx].max()
            a, b, t = x[idx, :l], y[idx, :l], active[idx, :l]
            d = model(a)
            n = possible[idx]
            m = (t * d).sum(1) / n
            var = (t * (d - m[:, None]).square()).sum(1) / n
            loss = nll(a[:, :, 0] + d, b, t)
            cost = (loss + penalty * var * (~office[idx])).mean()
            opt.zero_grad(set_to_none=True)
            cost.backward()
            opt.step()
            total += cost.item() * len(idx)
        row = [check(model, d) for d in dev]
        objective = row[0]["nll"] + 0.32 * row[1]["nll"]
        record = {
            "epoch": epoch,
            "train_loss": round(total / len(x), 6),
            "general": row[0]["residual"],
            "office": row[1]["residual"],
            "nll": [r["nll"] for r in row],
        }
        history.append(record)
        if objective < best:
            best = objective
            selected = epoch
            w = np.concatenate(
                [p.detach().numpy().flatten() for p in model.parameters()]
            ).astype("<f4")
            assert len(w) == D * H + H * 2 + 1
            dest.write_bytes(w.tobytes())
        if epoch % 7 == 0 or epoch == 1:
            print(record, flush=True)
    chosen = unpack(dest)
    report = {
        "init": digest(Path("models/reader-focus.bin")),
        "role_sha256": digest(dest),
        "n": len(w),
        "state_bytes": state_bytes(opt),
        "seed": seed,
        "optimizer": kind,
        "lr": lr,
        "limit": LIMIT,
        "penalty": penalty,
        "epochs": epochs,
        "selected": selected,
        "batch": 96,
        "criterion": "NLL on general questions + 0.32 NLL on office questions with at least two candidates and one valid answer.",
        "training_rows": {"reading": int((~office).sum()), "office": int(office.sum())},
        "history": history,
        "dev": detail(chosen, base, "dev"),
    }
    (folder / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(
        "selected",
        selected,
        history[selected - 1],
        "bytes",
        report["state_bytes"],
        folder,
        flush=True,
    )


def evaluate(base, folder):
    data = json.loads((folder / "report.json").read_bytes())
    weights = folder / "roles.bin"
    if (
        digest(weights) != data["role_sha256"]
        or digest(Path("models/reader-focus.bin")) != data["init"]
    ):
        raise ValueError("weights changed")
    prepare(base, True)
    data["test"] = detail(unpack(weights), base, "test")
    data["domains"] = {
        "office": "Authored synthetic data. Distinct question and correct-answer template families per split. Reused semantic classes. Not an estimate for natural documents.",
        "reading": "Repeated evaluation on Russian TyDiQA secondary validation. Only sentence localization given the known true paragraph. Paired resampling groups by article.",
        "comparison": "Office group resampling units are the 16 semantic roles. Labels require entire relevant fact, including punctuation.",
    }
    (folder / "final.json").write_text(json.dumps(data, indent=2) + "\n")
    print("held", data["test"])


def publish(folder, root, dest):
    full = json.loads((folder / "final.json").read_bytes())
    if full["role_sha256"] != digest(Path("models/reader-roles.bin")):
        raise ValueError("not the installed residual")
    comparisons = []
    for name in [
        "shiro-791021-0.025",
        "shiro-791021-0.08",
        "shiro-791021-0.25",
        "adamw-791021-0.25",
    ]:
        r = json.loads((root / name / "report.json").read_bytes())
        if r["init"] != full["init"]:
            raise ValueError("incompatible general weights")
        c = {
            k: r[k]
            for k in (
                "role_sha256",
                "selected",
                "lr",
                "seed",
                "epochs",
                "optimizer",
                "state_bytes",
                "penalty",
            )
        }
        c.update(
            {
                k: {
                    key: r["dev"][k][key]
                    for key in ("questions", "baseline", "residual", "nll")
                }
                for k in ("office", "reading")
            }
        )
        comparisons.append(c)
    for split in ("test", "dev"):
        for domain in ("office", "reading"):
            d = full[split][domain]
            d["evaluated_group_count"] = d["paired_by_group"]["groups"]
            d.pop("trained_group_count", None)
    full["fixed_comparison_on_dev"] = comparisons
    dest.write_text(json.dumps(full, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("command", choices=("prepare", "train", "evaluate", "report"))
    p.add_argument("--base", type=Path, default=ROOT)
    p.add_argument("--optim", choices=("shiro", "adamw"), default="shiro")
    p.add_argument("--penalty", type=float, default=0.08)
    p.add_argument("--seed", type=int, default=SEED)
    cfg = p.parse_args()
    torch.set_num_threads(1)
    if cfg.command == "report":
        publish(
            cfg.base / f"{cfg.optim}-{cfg.seed}-{cfg.penalty}",
            cfg.base,
            Path("reports/reader_roles.json"),
        )
    elif cfg.command == "prepare":
        prepare(cfg.base)
    elif cfg.command == "train":
        fit(cfg.base, cfg.optim, cfg.penalty, cfg.seed)
    else:
        evaluate(cfg.base, cfg.base / f"{cfg.optim}-{cfg.seed}-{cfg.penalty}")
