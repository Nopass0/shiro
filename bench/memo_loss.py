"""Train a span extractor with matched missing-fact pairs.

Evidence is the log-odds of all valid, contiguous token ranges against
one null span. Only training requires a pair or the extra criterion.
"""

from __future__ import annotations

import random

import torch
from torch.nn import functional as F

from bench.memo_pairs import items, pairs
from bench.short_notes import generate
from bench.span_data import training
from shira.span_reader import MAX_PIECE, windows


def evidence(logits, mask, width=MAX_PIECE):
    if (
        logits.ndim != 3
        or logits.shape[-1] != 2
        or mask.shape != logits.shape[:2]
        or width < 1
    ):
        raise ValueError("expected B,T,2 logits and B,T context mask")
    # The window contains a single contiguous run of context tokens.
    null = logits[:, 0].sum(dim=-1)
    values = logits.masked_fill(~mask.bool().unsqueeze(-1), -torch.inf)
    starts = values[:, :, 0, None]
    ends = F.pad(values[:, :, 1], (0, width - 1), value=-torch.inf)
    ranges = starts + ends.unfold(1, width, 1)
    return torch.logsumexp(ranges.flatten(1), dim=1) - null


def objective(logits, tgt, mask, paired, weight, margin=4.0):
    base = F.cross_entropy(logits, tgt)
    if weight == 0 or paired == 0:
        return base
    scores = evidence(logits[: 2 * paired], mask[: 2 * paired]).view(paired, 2)
    # A small label-independent term discourages a tie even before exact
    # boundaries have been learned. Negatives can still contain many dates.
    gap = scores[:, 0] - scores[:, 1]
    return base + weight * (2 * paired / len(tgt)) * F.softplus(margin - gap).mean()


def samples(rows, tok, count, short, replay, seed):
    if not 0 <= replay <= len(rows) or count < 1 or short < 0:
        raise ValueError("invalid pair or replay size")
    mixed = random.Random(seed).sample(rows, replay)
    mixed.extend(generate(short, seed=seed + 4510))
    fill = training(mixed, tok)
    paired = []
    for positive, negative in pairs(count):
        question = positive.question
        yes = windows(tok, question, positive.context)
        no = windows(tok, question, negative.context)
        if len(yes) != 1 or len(no) != 1:
            continue
        targets = yes[0].targets(positive.answers)
        if len(targets) == 1:
            paired.append(((yes[0], targets[0]), (no[0], (0, 0))))
    if len(paired) < count * 0.95:
        raise ValueError("paired examples did not fit in the context window")
    dev = items(pairs(320, dev=True)) + generate(360, dev=True, seed=4553)
    return paired, fill, dev


def batches(twins, extras, size, seed):
    if size < 2 or size % 2:
        raise ValueError("use even batches")
    rng = random.Random(seed)
    # Interleave adjacent lengths. Keep siblings in one mini-batch in the
    # two study arms so that the gradient is the only intended difference.
    rest = list(extras)
    rng.shuffle(rest)
    rest.sort(key=lambda p: len(p[0].ids))
    groups = [(True, list(p)) for p in twins] + [
        (False, rest[i : i + 2]) for i in range(0, len(rest), 2)
    ]
    rng.shuffle(groups)
    groups.sort(key=lambda g: max(len(r[0].ids) for r in g[1]) // 8)
    chunk = size // 2
    parts = [groups[i : i + chunk] for i in range(0, len(groups), chunk)]
    rng.shuffle(parts)
    for group in parts:
        data = [a for _, p in sorted(group, key=lambda g: not g[0]) for a in p]
        yield data, sum(t for t, _ in group)
