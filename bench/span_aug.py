"""Augment only a training partition with near-miss questions and missing fields."""

from __future__ import annotations

import random
from collections import defaultdict

from bench.span_data import Example, normalized


def negative_examples(rows, count, seed):
    if not 0 <= count <= len(rows) or len(rows) < 2:
        raise ValueError("request at most one negative per training document")
    rng = random.Random(seed)

    def words(text):
        return {s[:5] for s in normalized(text) if len(s) > 3}

    keys = [words(row.question) for row in rows]
    topics = defaultdict(list)
    for i, key in enumerate(keys):
        for stem in sorted(key):
            topics[stem].append(i)
    made = []
    indices = list(range(len(rows)))
    rng.shuffle(indices)
    for i in indices:
        if len(made) >= count:
            break
        row = rows[i]
        # Never use an answer-free annotation simply because one literal
        # position was removed. Keep the original context intact and cross
        # it only with a different document and a question whose reference
        # strings are all absent. Some negatives can still be ambiguous.
        text = " " + " ".join(normalized(row.context)) + " "
        options = set(rng.sample(indices, k=min(50, len(indices))))
        for k in sorted(keys[i]):
            pool = topics[k]
            options.update(rng.sample(pool, k=min(18, len(pool))))
        scored = []
        for j in sorted(options):
            if (
                i == j
                or rows[j].document == row.document
                or rows[j].context == row.context
                or keys[j] == keys[i]
            ):
                continue
            score = len(keys[i] & keys[j]) / max(1, len(keys[i] | keys[j]))
            scored.append((score, rng.random(), j))
        for _, _, j in sorted(scored, reverse=True):
            other = rows[j]
            if not other.answers or any(
                " " + " ".join(normalized(ref)) + " " in text
                for ref in other.expected()
            ):
                continue
            made.append(
                Example(
                    "contrast-" + row.key, row.document, other.question, row.context, ()
                )
            )
            break
    if len(made) != count:
        raise ValueError("not enough eligible training examples")
    return made
