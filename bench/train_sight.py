"""Train a small listwise scorer from RGB recordings, including empty inputs."""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import time
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
import torch
from torch import nn

from bench.office_web.teacher import Teacher
from bench.train_read import serialize
from shira.optim import optimizer
from shira.printnet import PrintReader
from shira.sight import features, goal_key, logits, marks, text_key, tokens
from shira.watch import Index


def reader_version(model):
    # A reader hash alone will not invalidate stale OCR when the segmentation
    # or the proposal code changed. Capture those inputs as well.
    import shira.printnet
    import shira.watch

    h = hashlib.sha256(model.read_bytes())
    for file in (shira.printnet.__file__, shira.watch.__file__):
        h.update(Path(file).read_bytes())
    h.update(f"{cv2.__version__}/{ort.__version__}/{np.__version__}".encode())
    return h.hexdigest()


def prepare(dirs, model, cache):
    """The cache is an optional convenience only for public test scenes."""
    cv2.setNumThreads(1)
    digest = reader_version(model)
    cache.mkdir(parents=True, exist_ok=True)
    index = Index(PrintReader(model), limit=310)
    examples = []
    for folder in dirs:
        cachefile = cache / (folder.name + "-" + digest[:12] + ".json")
        index.clear()
        memo = json.loads(cachefile.read_text("utf8")) if cachefile.exists() else {}
        for step in Teacher(folder):
            if step.point is None:
                continue
            png = step.png()
            key = hashlib.sha256(png).hexdigest()
            image = cv2.imdecode(np.frombuffer(png, "B"), 1)
            if key not in memo:
                memo[key] = index(image)
            nodes = marks(image, memo[key])
            inside = np.array([m.inside(step.box) for m in nodes], bool)
            examples.append((step.goal, nodes, inside, folder.name + "/" + step.image))
        cachefile.write_text(json.dumps(memo, ensure_ascii=False), encoding="utf8")
    return examples


def associations(samples):
    """Pool caption and sibling evidence across training positives.

    The bank stores strings and rates. Never store images, reference points,
    window coordinates, timestamps, element identifiers or screen order.
    """
    counts = {}
    for goal, nodes, yes, _ in samples:
        key = goal_key(goal)
        n, terms, below, row = counts.setdefault(
            key, [0, collections.Counter(), 0, collections.Counter()]
        )
        hits = [v for p, v in zip(yes, nodes) if p]
        if not hits:
            continue
        counts[key][0] += 1
        if all(m.below for m in hits):
            counts[key][2] += 1
        terms.update({text_key(v.text) for v in hits if len(text_key(v.text)) >= 2})
        neighbours = set().union(*(tokens(v.neighbours) for v in hits))
        row.update(w for w in neighbours if not any(c.isdigit() for c in w))
    bank = {}
    for key, (n, terms, below, row) in counts.items():
        bank[key] = {
            "below": below / max(n, 1),
            "terms": sorted(
                [(k, round(v / n, 5)) for k, v in terms.items() if v >= n * 0.38]
            ),
            "row": sorted(k for k, v in row.items() if v >= n * 0.60),
        }
    return bank


def tensors(samples, bank):
    rows = [features(goal, nodes, bank) for goal, nodes, _, _ in samples]
    first = next((row for row in rows if len(row)), None)
    if first is None:
        raise ValueError("No visible pointing candidates in this split")
    mx = max(map(len, rows))
    x = np.zeros((len(rows), mx, first.shape[1]), "f")
    valid, target = np.zeros(x.shape[:2], bool), np.zeros(x.shape[:2], bool)
    for i, (_, _, yes, _) in enumerate(samples):
        k = len(yes)
        if not k:
            # Count this frame as a miss, including when it comes first.
            continue
        x[i, :k] = rows[i]
        valid[i, :k] = True
        target[i, :k] = yes
    return tuple(torch.from_numpy(a) for a in [x, valid, target])


def evaluate(net, data, rows, debug=False):
    with torch.no_grad():
        x, valid, y = data
        score = net(x)[:, :, 0].masked_fill(~valid, -1e4)
        hits = y.gather(1, score.argmax(1)[:, None])[:, 0]
        stats = {}
        for what, mask in zip(["click", "scroll"], (False, True)):
            where = torch.tensor(
                [goal.lower().startswith("прокрут") == mask for goal, *_ in rows]
            )
            stats[what] = [int((hits & where).sum()), int(where.sum())]
        stats["possible"] = int(y.any(1).sum())
        if debug:
            for i in torch.where(~hits)[0].tolist()[:22]:
                goal, nodes, yes, name = rows[i]
                if not nodes:
                    print(name, goal[:29], "/ no candidates")
                    continue
                best = nodes[score[i].argmax().item()]
                print(
                    name,
                    goal[:29],
                    "/",
                    best.text,
                    "under" if best.below else "on",
                    "ref",
                    [v.text for ok, v in zip(yes, nodes) if ok][:3],
                )
        return int(hits.sum()), stats


def train(args):
    start = time.perf_counter()
    paths = [p.resolve() for p in [*args.train, *args.dev]]
    if len(paths) != len(set(paths)):
        raise ValueError("Overlapping demonstration folders")
    recordings = [
        hashlib.sha256((p / "steps.jsonl").read_bytes()).digest() for p in paths
    ]
    if len(set(recordings)) != len(paths):
        raise ValueError("Repeated demonstration")
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    samples = prepare(args.train, args.reader, args.cache)
    dev = prepare(args.dev, args.reader, args.cache)
    print("train,dev", len(samples), len(dev), flush=True)
    bank = associations(samples)
    x, valid, yes = training = tensors(samples, bank)
    validation = tensors(dev, bank)
    valid_cases = torch.where(yes.any(1))[0]
    if not len(valid_cases):
        raise ValueError("No positive pointing candidates in the training split")
    net = nn.Sequential(
        nn.Linear(x.shape[-1], 48),
        nn.ReLU(),
        nn.Linear(48, 24),
        nn.ReLU(),
        nn.Linear(24, 1),
    )
    opt = optimizer(args.optimizer, net.parameters(), args.lr)
    report = {
        "optimizer": args.optimizer,
        "train": [p.name for p in args.train],
        "development": [p.name for p in args.dev],
        "reader": hashlib.sha256(args.reader.read_bytes()).hexdigest(),
        "parameters": sum(p.numel() for p in net.parameters()),
        "train_labels": len(samples),
        "dev_labels": len(dev),
        "reader_version": reader_version(args.reader),
        "scope": "Synthetic RGB demonstrations. Development split selected the epoch. Labels give click or scroll target regions, never a closed-loop success.",
        "seed": args.seed,
        "lr": args.lr,
        "epochs": args.epochs,
        "scores": [],
    }
    best = (-1, -1)
    for epoch in range(args.epochs + 1):
        if epoch:
            for idx in valid_cases[torch.randperm(len(valid_cases))].split(32):
                pred = net(x[idx])[:, :, 0]
                # A screen can contain multiple valid pointing positions. Maximise
                # probability mass within the whole box, not just its centre.
                main = pred.masked_fill(~valid[idx], -1e4).logsumexp(1)
                right = pred.masked_fill(~yes[idx], -1e4).logsumexp(1)
                loss = (main - right).mean() + 0.00003 * pred.square().mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
        if epoch % 4 and epoch != args.epochs:
            continue
        fit, train_stats = evaluate(net, training, samples)
        correct, dev_stats = evaluate(net, validation, dev)
        report["scores"].append([epoch, fit, correct])
        if (correct, fit) > best:
            best = (correct, fit)
            chosen = serialize(net)
            chosen = {k: v.copy() for k, v in chosen.items()}
            report.update(best=epoch, seen=train_stats, dev=dev_stats)
            print(epoch, train_stats, dev_stats, flush=True)
    args.out.mkdir(exist_ok=True, parents=True)
    np.savez(
        args.out / "sight.npz",
        **chosen,
        bank=np.frombuffer(
            json.dumps(bank, ensure_ascii=False, sort_keys=True).encode(), "B"
        ),
    )
    with torch.no_grad():
        for j, m in enumerate(net[::2]):
            m.weight.copy_(torch.from_numpy(chosen[f"w{j}"].T))
            m.bias.copy_(torch.from_numpy(chosen[f"b{j}"]))
        xx = validation[0][0]
        assert np.allclose(logits(xx.numpy(), chosen), net(xx).numpy()[:, 0], atol=2e-5)
    evaluate(net, validation, dev, True)
    report["seconds"] = round(time.perf_counter() - start, 3)
    report["sha256"] = hashlib.sha256((args.out / "sight.npz").read_bytes()).hexdigest()
    (args.out / "report.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--train", nargs="+", type=Path, required=True)
    p.add_argument("--dev", nargs="+", type=Path, required=True)
    p.add_argument("--reader", type=Path, default=Path("models/display.onnx"))
    p.add_argument("--cache", type=Path, default=Path("runs/office-cache"))
    p.add_argument("--out", type=Path, default=Path("runs/point"))
    p.add_argument("--optimizer", default="shira")
    p.add_argument("--lr", type=float, default=0.009)
    p.add_argument("--epochs", type=int, default=92)
    p.add_argument("--seed", type=int, default=2689)
    train(p.parse_args())
