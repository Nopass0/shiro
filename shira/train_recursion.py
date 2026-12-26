"""A tiny recurrent grid experiment. Only the synthetic generator below is used."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

SEED = 29761
STOP_SEED = 29762
HALT_THRESHOLD = 0.99
HALT_DIM = 3
HALT_WIDTH = 8
DIRECTIONS = ((-1, 0), (0, 1), (1, 0), (0, -1))
SEEN = (1, 2, 4, 8, 3, 6, 12, 9)
COMBINED = (5, 10, 7, 11, 13, 14, 15)
D = 4
HIDDEN = 16
ENCODER = 8
STEPS = 8
SIDE = 7
VERSION = 1


@dataclass(frozen=True)
class Cases:
    examples: np.ndarray
    question: np.ndarray
    answer: np.ndarray
    rules: np.ndarray
    depth: np.ndarray
    distance: np.ndarray


def _slices(side, dy, dx):
    a = (slice(max(0, -dy), side - max(0, dy)), slice(max(0, -dx), side - max(0, dx)))
    b = (slice(max(0, dy), side - max(0, -dy)), slice(max(0, dx), side - max(0, -dx)))
    return a, b


def _truth(inputs, rules):
    """Ground truth renderer. Only the generator calls this function."""
    side = inputs.shape[1]
    marked = inputs == 2
    allowed = inputs != 1
    distance = np.where(marked, 0, -1).astype(np.int16)
    depth = np.zeros(len(inputs), np.int32)
    moves = [
        (_slices(side, *offset), (rules & (1 << i))[:, None, None] != 0)
        for i, offset in enumerate(DIRECTIONS)
    ]
    for hop in range(1, side * side + 1):
        step = marked.copy()
        for ((y, x), (v, u)), enabled in moves:
            step[:, v, u] |= marked[:, y, x] & enabled
        step &= allowed
        changed = (step != marked).any(axis=(1, 2))
        if not changed.any():
            break
        distance[step & ~marked] = hop
        depth += changed
        marked = step
    answer = np.where(marked & (inputs == 0), 3, inputs).astype(np.uint8)
    return answer, depth, distance


def generate(rng, rules, side=SIDE, *, multi=True):
    """Two demonstrations and one query per experiment. Every direction is
    observable in at least one example. Questions need not expose every edge.
    """
    rules = np.asarray(rules, np.int32)
    batch = len(rules)
    if (
        not 4 <= side <= 18
        or rules.ndim != 1
        or not batch
        or not np.all((rules > 0) & (rules < 16))
    ):
        raise ValueError("Expected a nonempty batch of four-bit rule masks")
    inputs = (
        rng.random((batch, 3, side, side)) < rng.uniform(0.16, 0.36, (batch, 3, 1, 1))
    ).astype(np.uint8)
    rows, cols = rng.integers(1, side - 1, (2, batch, 2))
    ix = np.arange(batch)
    for i in (0, 1):
        inputs[ix, i, rows[:, i], cols[:, i]] = 2
    for dy, dx in DIRECTIONS:
        first = inputs[ix, 0, rows[:, 0] + dy, cols[:, 0] + dx]
        ids = ix[first == 1]
        inputs[ids, 1, rows[ids, 1] + dy, cols[ids, 1] + dx] = 0
    y, x = rng.integers(0, side, (2, batch))
    inputs[ix, 2, y, x] = 2
    if multi:
        ids = ix[rng.random(batch) < 0.30]
        y, x = rng.integers(0, side, (2, len(ids)))
        inputs[ids, 2, y, x] = 2
    outputs, depth, distance = _truth(
        inputs.reshape(-1, side, side), np.repeat(rules, 3)
    )
    answers = outputs.reshape(batch, 3, side, side)
    examples = np.stack((inputs[:, :2], answers[:, :2]), axis=-1)
    return Cases(
        examples,
        inputs[:, 2].copy(),
        answers[:, 2].copy(),
        rules,
        depth.reshape(batch, 3)[:, 2].copy(),
        distance.reshape(batch, 3, side, side)[:, 2].copy(),
    )


def evidence(examples):
    """Generic directional co-occurrences. No program ID or query label."""
    batch, _, side, _, _ = examples.shape
    offsets = np.arange(batch, dtype=np.int32)[:, None, None, None] * 12
    rows = []
    for dy, dx in DIRECTIONS:
        (y, x), (v, u) = _slices(side, dy, dx)
        # Each source colour (0..2) can face each observed result colour
        # (0..3). Aggregate both demonstrations and all cells of each colour.
        group = examples[:, :, y, x, 0] * 4 + examples[:, :, v, u, 1]
        counts = np.bincount((group + offsets).ravel(), minlength=batch * 12).reshape(
            batch, 3, 4
        )
        rows.append(
            (counts / np.maximum(1, counts.sum(-1, keepdims=True))).reshape(batch, 12)
        )
    return np.stack(rows, axis=1).astype(np.float32)


def _torch_network():
    import torch
    from torch import nn
    from torch.nn import functional as F

    class TinyGrid(nn.Module):
        def __init__(self):
            super().__init__()
            self.support = nn.Sequential(
                nn.Linear(12, ENCODER), nn.Tanh(), nn.Linear(ENCODER, D)
            )
            self.shared = nn.Sequential(
                nn.Linear(3 + 3 * D, HIDDEN), nn.SiLU(), nn.Linear(HIDDEN, D)
            )
            self.answer = nn.Linear(D, 1)

        def block(self, x, y, z, messages):
            return self.shared(torch.cat((x, y, z, messages), -1)).sigmoid()

        def forward(self, facts, query, steps=STEPS):
            gates = self.support(facts).sigmoid()[:, :, None, None, :]
            source = (query == 2).float()
            x = torch.stack((source, (query == 1).float(), torch.ones_like(source)), -1)
            blank = torch.zeros_like(x)
            z = source[..., None].expand(-1, -1, -1, D)
            y = torch.zeros_like(z)
            mute = torch.zeros_like(z)
            logits = []
            latent = []
            for _ in range(steps):
                padded = F.pad(z, (0, 0, 1, 1, 1, 1))
                adjacent = torch.stack(
                    (
                        padded[:, 2:, 1:-1],
                        padded[:, 1:-1, :-2],
                        padded[:, :-2, 1:-1],
                        padded[:, 1:-1, 2:],
                    ),
                    1,
                )
                incoming = (gates * adjacent).amax(1)
                raw = self.shared(torch.cat((x, y, z, incoming), -1))
                latent.append(raw)
                z = raw.sigmoid()
                y = self.block(blank, y, z, mute)
                logits.append(self.answer(y).squeeze(-1))
            return torch.stack(logits), torch.stack(latent)

    return TinyGrid()


def _accuracy(logits, label, query):
    predicted = (logits > 0) & (query[None] == 0)
    exact = (predicted == (label == 3)[None]).all(axis=(2, 3))
    return exact


def train(*, updates=1200, batch=32, seed=SEED, supervise=True):
    import torch
    from torch.nn import functional as F

    torch.set_num_threads(1)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = _torch_network()
    opt = torch.optim.AdamW(net.parameters(), lr=0.014, weight_decay=0.0005)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, updates, eta_min=0.001)
    weights = torch.tensor([0.03, 0.05, 0.08, 0.11, 0.14, 0.16, 0.19, 0.24]).view(
        STEPS, 1, 1, 1
    )
    start = time.perf_counter()
    for step in range(1, updates + 1):
        data = generate(rng, rng.choice(SEEN, batch))
        features = torch.from_numpy(evidence(data.examples))
        query = torch.from_numpy(data.question)
        target = torch.from_numpy((data.answer >= 2).astype(np.float32))
        logits, latent = net(features, query)
        hops = torch.from_numpy(data.distance)[None]
        teacher = (
            (hops >= 0) & (hops <= torch.arange(1, STEPS + 1)[:, None, None, None])
        ).float()
        losses = F.binary_cross_entropy_with_logits(
            logits,
            target[None].expand_as(logits),
            reduction="none",
            pos_weight=torch.tensor(2.5),
        )
        loss = (losses * weights).sum(0).mean()
        if supervise:
            trace = F.binary_cross_entropy_with_logits(
                latent,
                teacher[..., None].expand_as(latent),
                pos_weight=torch.tensor(2.5),
            )
            loss = loss + trace * 0.7
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        schedule.step()
        if step == 1 or step % 100 == 0 or step == updates:
            acc = _accuracy(logits.detach().numpy(), data.answer, data.question)
            print(
                f"step {step:4d} loss {loss.item():.4f} exact {acc.mean(axis=1).round(2)} {time.perf_counter() - start:.1f}s",
                flush=True,
            )
    return net.eval()


def _sigmoid(x):
    return 1 / (1 + np.exp(-np.clip(x, -40.0, 40.0)))


def _observe(logits, empty, prior):
    """Readiness is learned from stability and uncertainty, never from the reference."""
    p = _sigmoid(logits) * empty
    delta = np.abs(p - prior)
    margin = np.abs(2 * p - 1)
    changed = ((p > 0.5) != (prior > 0.5)).any(axis=(1, 2))
    features = np.stack(
        (
            changed.astype(np.float32),
            delta.max((1, 2)),
            margin.min((1, 2)),
        ),
        axis=-1,
    )
    return features, p


def _train_stop(net):
    import torch
    from torch import nn

    torch.manual_seed(STOP_SEED)
    rng = np.random.default_rng(STOP_SEED)
    x, y = [], []
    with torch.no_grad():
        for _ in range(32):
            cases = generate(rng, rng.choice(SEEN, 64))
            logits, _ = net(
                torch.from_numpy(evidence(cases.examples)),
                torch.from_numpy(cases.question),
            )
            scores = logits.numpy()
            prev = np.zeros_like(scores[0])
            complete = _accuracy(scores, cases.answer, cases.question)
            for z, ok in zip(scores, complete, strict=True):
                features, prev = _observe(z, cases.question == 0, prev)
                x.append(features)
                y.append(ok.astype(np.float32))
    rows, labels = (
        torch.from_numpy(np.concatenate(x)),
        torch.from_numpy(np.concatenate(y)),
    )
    model = nn.Sequential(
        nn.Linear(HALT_DIM, HALT_WIDTH), nn.Tanh(), nn.Linear(HALT_WIDTH, 1)
    )
    opt = torch.optim.AdamW(model.parameters(), lr=0.04)
    for _ in range(400):
        out = model(rows).squeeze(-1)
        loss = nn.functional.binary_cross_entropy_with_logits(out, labels)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    return model.eval()


def weights(net, stop):
    values = {"version": np.array(VERSION, np.int32)}
    for prefix, model in (("", net), ("halt.", stop)):
        for key, param in model.named_parameters():
            values[prefix + key] = np.ascontiguousarray(param.detach().numpy().T)
    return values


class Recursor:
    """Small NumPy implementation of the tied latent and answer update."""

    def __init__(self, path):
        self.params = {}
        pairs = {
            "support.0": (12, ENCODER),
            "support.2": (ENCODER, D),
            "shared.0": (3 + 3 * D, HIDDEN),
            "shared.2": (HIDDEN, D),
            "answer": (D, 1),
            "halt.0": (HALT_DIM, HALT_WIDTH),
            "halt.2": (HALT_WIDTH, 1),
        }
        with np.load(path, allow_pickle=False) as src:
            if src["version"].item() != VERSION:
                raise ValueError("Unexpected model version")
            for name, (n, h) in pairs.items():
                w, b = src[name + ".weight"], src[name + ".bias"]
                if (
                    w.shape != (n, h)
                    or b.shape != (h,)
                    or w.dtype != np.float32
                    or b.dtype != np.float32
                    or not np.isfinite(w).all()
                    or not np.isfinite(b).all()
                ):
                    raise ValueError("Unexpected recursion parameter")
                self.params[name] = (w, b)
        self.size = sum(w.size + b.size for w, b in self.params.values())

    def affine(self, x, name):
        w, b = self.params[name]
        return x @ w + b

    def block(self, x, y, z, messages):
        h = self.affine(np.concatenate((x, y, z, messages), -1), "shared.0")
        return _sigmoid(self.affine(h * _sigmoid(h), "shared.2"))

    def readiness(self, features):
        h = np.tanh(self.affine(features, "halt.0"))
        return _sigmoid(self.affine(h, "halt.2"))[:, 0]

    def iterate(self, examples, question, limit):
        """Yield one answer field per iteration. Batch dimensions are explicit."""
        context = np.tanh(self.affine(evidence(examples), "support.0"))
        gates = _sigmoid(self.affine(context, "support.2"))[:, :, None, None, :]
        seed = (question == 2).astype(np.float32)
        x = np.stack((seed, (question == 1).astype(np.float32), np.ones_like(seed)), -1)
        no_query = np.zeros_like(x)
        z = np.repeat(seed[..., None], D, -1)
        y = np.zeros_like(z)
        mute = np.zeros_like(z)
        b, h, w = question.shape
        padded = np.zeros((b, h + 2, w + 2, D), np.float32)
        # A cell sends its learned latent features in the four cardinal
        # directions. Max pooling leaves both role and motion weights shared.
        for _ in range(limit):
            padded[:, 1:-1, 1:-1] = z
            incoming = np.maximum(
                np.maximum(
                    padded[:, 2:, 1:-1] * gates[:, 0],
                    padded[:, 1:-1, :-2] * gates[:, 1],
                ),
                np.maximum(
                    padded[:, :-2, 1:-1] * gates[:, 2],
                    padded[:, 1:-1, 2:] * gates[:, 3],
                ),
            )
            z = self.block(x, y, z, incoming)
            y = self.block(no_query, y, z, mute)
            yield self.affine(y, "answer")[..., 0]

    def predict(self, examples, question, limit=STEPS, adaptive=False):
        """Single task. Return grid, steps, readiness, acceptance and head evaluations."""
        if (
            not isinstance(question, np.ndarray)
            or question.ndim != 2
            or question.shape[0] != question.shape[1]
            or not 4 <= question.shape[0] <= 18
        ):
            raise ValueError("Expected a square synthetic grid")
        if (
            not isinstance(examples, np.ndarray)
            or examples.shape != (2, *question.shape, 2)
            or examples.dtype != np.uint8
            or question.dtype != np.uint8
            or examples[..., 0].max() > 2
            or examples[..., 1].max() > 3
            or question.max() > 2
            or type(limit) is not int
            or not 1 <= limit <= 64
        ):
            raise ValueError("Invalid synthetic task or iteration count")
        empty = question[None] == 0
        prior_logits = None
        checks_run = 0
        prior_mask = np.zeros_like(empty)
        for step, z in enumerate(
            self.iterate(examples[None], question[None], limit), 1
        ):
            # While a provisional answer still changes, the safety condition
            # precludes a halt. Avoid an unnecessary confidence evaluation.
            evaluate = step == limit
            if adaptive and not evaluate:
                mask = (z > 0) & empty
                evaluate = np.array_equal(mask, prior_mask)
                prior_mask = mask
            if evaluate:
                prev = (
                    np.zeros_like(empty, dtype=np.float32)
                    if prior_logits is None
                    else _sigmoid(prior_logits) * empty
                )
                checks, _ = _observe(z, empty, prev)
                checks_run += 1
                score = float(self.readiness(checks)[0])
                ready = score >= HALT_THRESHOLD and checks[0, 0] == 0
                if ready or step == limit:
                    return (
                        np.where(empty[0] & (z[0] > 0), 3, question).astype(np.uint8),
                        step,
                        score,
                        bool(ready),
                        checks_run,
                    )
            prior_logits = z
        raise RuntimeError("No inference steps")


def verify(net, stop, path):
    import torch

    sample = generate(np.random.default_rng(29763), np.tile(SEEN, 4))
    runtime = Recursor(path)
    with torch.no_grad():
        y, _ = net(
            torch.from_numpy(evidence(sample.examples)),
            torch.from_numpy(sample.question),
        )
        converted = np.stack(
            list(runtime.iterate(sample.examples, sample.question, STEPS))
        )
        error = np.max(np.abs(converted - y.numpy()))
        if error > 1e-4 or not np.array_equal(converted > 0, y.numpy() > 0):
            raise ValueError("Runtime and training models disagree")
        empty = sample.question == 0
        confidence, _ = _observe(converted[-1], empty, _sigmoid(converted[-2]) * empty)
        expected = stop(torch.from_numpy(confidence)).sigmoid().numpy().ravel()
        if not np.allclose(runtime.readiness(confidence), expected, atol=1e-5):
            raise ValueError("Readiness scores changed during export")
    return round(float(error), 8)


def export(path, updates=1200, batch=32, supervise=True):
    start = time.perf_counter()
    cpu = time.process_time()
    net = train(updates=updates, batch=batch, supervise=supervise)
    stop = _train_stop(net)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **weights(net, stop))
    error = verify(net, stop, path)
    return {
        "seed": SEED,
        "batch": batch,
        "updates": updates,
        "grid_cases": updates * batch,
        "halt_cases": 2048,
        "trace_supervision": supervise,
        "n": Recursor(path).size,
        "seconds": round(time.perf_counter() - start, 3),
        "cpu_seconds": round(time.process_time() - cpu, 3),
        "max_logit_difference": error,
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--updates", type=int, default=1200)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument(
        "--out", type=Path, default=Path("runs/recursion/recursion.npz")
    )
    parser.add_argument(
        "--control", type=Path, help="Also train final-answer supervision alone"
    )
    args = parser.parse_args()
    if args.updates < 1 or args.batch < 1 or args.out == args.control:
        parser.error("Check the training size and output paths")
    result = {"model": export(args.out, args.updates, args.batch)}
    if args.control is not None:
        result["control"] = export(args.control, args.updates, args.batch, False)
    text = json.dumps(result, indent=2) + "\n"
    args.out.with_suffix(".json").write_text(text, "utf8")
    print(text, end="")


if __name__ == "__main__":
    main()
