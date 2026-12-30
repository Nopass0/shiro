"""Learn a small joint question and label classifier on a frozen local encoder."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from bench.span_events import FORMS
from bench.span_office import LABELS, NEGATIVE, QUESTIONS
from shira.field_reader import FILE, INPUT, KEYS, features, normalize, question
from shira.semantic import Meaning

LEXICON = Path("data/reader_fields.tsv")


def samples():
    cases = {}

    def add(k, x, q):
        t = question(x) if q else normalize(x)
        if not t:
            return
        before = cases.setdefault((t, q), k)
        if before != k:
            raise ValueError(f"inconsistent training label {t}")

    data = LEXICON.read_text("utf8").splitlines()
    for line in data:
        if not line or line.startswith("#"):
            continue
        k, qs, ls = line.split("\t")
        for x in qs.split("|"):
            add(k, x, True)
        for x in ls.split("|"):
            add(k, x, False)
    for k, (qs, ls) in FORMS.items():
        for t in qs.split("|")[:-1]:
            add(k, t, True)
        for t in ls.split("|")[:-1]:
            add(k, t.split("{}")[0], False)
    for k, qs in QUESTIONS.items():
        for x in qs[:3]:
            add(k, x.format(p=""), True)
        for x in LABELS[k][:2]:
            add(k, x, False)
    for x in NEGATIVE[:3]:
        add("other", x.format(p=""), True)
    return [(text, role, KEYS.index(k)) for (text, role), k in cases.items()]


def fit(args, seed, features_in, rows):
    import torch
    from torch import nn

    from shira.optim import ShiraStep, state_bytes

    torch.manual_seed(seed)
    _, roles, labels = zip(*rows)
    x = torch.from_numpy(features_in)
    y = torch.tensor(labels)
    net = nn.Sequential(
        nn.Linear(INPUT, 64), nn.Tanh(), nn.Dropout(0.08), nn.Linear(64, len(KEYS))
    )
    optim = ShiraStep(net.parameters(), lr=0.006, weight_decay=0.005)
    report = {
        "seed": seed,
        "steps": args.steps,
        "params": sum(p.numel() for p in net.parameters()),
        "questions": sum(roles),
        "labels": len(roles) - sum(roles),
        "train_hash": hashlib.sha256(json.dumps(rows).encode()).hexdigest(),
        "losses": [],
    }
    for t in range(args.steps):
        optim.zero_grad(set_to_none=True)
        indices = torch.randint(len(x), (128,))
        batch = nn.functional.dropout(x[indices], 0.2, True)
        scores = net(batch)
        loss = nn.functional.cross_entropy(scores, y[indices])
        loss.backward()
        optim.step()
        if t in [0, 19, 99, args.steps - 1]:
            report["losses"].append(round(loss.item(), 6))
    net.eval()
    with torch.no_grad():
        report["fit_correct"] = int((net(x).argmax(1) == y).sum())
    report["state_bytes"] = state_bytes(optim)
    return report, {
        "w": net[0].weight.detach().numpy().T.astype(np.float16),
        "b": net[0].bias.detach().numpy(),
        "v": net[-1].weight.detach().numpy().T,
        "c": net[-1].bias.detach().numpy(),
    }


def run(args):
    import torch

    torch.set_num_threads(1)
    encoder = Meaning(args.base)
    rows = samples()
    texts, roles, _ = zip(*rows)
    f, mean = features(list(texts), roles, encoder)
    seeds = [int(x) for x in args.seeds.split(",")]
    if len(seeds) not in (1, 3, 5) or len(set(seeds)) != len(seeds):
        raise ValueError("one, three or five distinct seeds required")
    parts = [fit(args, s, f, rows) for s in seeds]
    arrays = {k: np.stack([v[k] for r, v in parts]) for k in ("w", "b", "v", "c")}
    args.out.mkdir(parents=True, exist_ok=True)
    if len(seeds) == 1:
        arrays = {k: v[0] for k, v in arrays.items()}
    np.savez_compressed(args.out / FILE, keys=np.array(KEYS), center=mean, **arrays)
    report = {"models": [p[0] for p in parts], "voters": len(seeds)}
    report["sha256"] = hashlib.sha256((args.out / FILE).read_bytes()).hexdigest()
    (args.out / "training.json").write_text(json.dumps(report, indent=2) + "\n", "utf8")
    print(report, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--base", type=Path, default=Path(".local/models"))
    p.add_argument("--steps", type=int, default=320)
    p.add_argument("--seeds", default="929")
    run(p.parse_args())
