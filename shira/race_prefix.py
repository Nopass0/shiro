"""Exact CTC for a fixed lexicon with shared prefixes and per-frame scaling."""

from functools import lru_cache

import numpy as np


@lru_cache(maxsize=2)
def trie(names, alphabet):
    blank = len(alphabet)
    # node zero is the empty prefix. Empty-prefix letter mass is always zero.
    ids = {"": 0}
    last = [blank]
    offset = [0]
    for word in names:
        for i, c in enumerate(word, 1):
            prefix = word[:i]
            if prefix in ids:
                continue
            parent = ids[prefix[:-1]]
            letter = alphabet.index(c)
            offset.append(2 * parent + int(letter == last[parent]))
            ids[prefix] = len(last)
            last.append(letter)
    return (
        np.array(last, dtype=np.intp),
        np.array(offset, dtype=np.intp),
        np.array([ids[n] for n in names], dtype=np.intp),
    )


def marginal(logp, names, alphabet):
    """Return compensated log probabilities for all nonempty hypotheses.

    A uniform row shift cancels from every path, and prevents overflow of
    exponentiated logits. A low-scoring whole bank falls back to log space.
    Return None to request the log-domain algorithm on ambiguous underflow.
    """
    letter, parent, ends = trie(names, alphabet)
    maxima = np.max(logp, axis=1)
    if not np.isfinite(maxima).all() or len(logp) > 125:
        return None
    scale = float(maxima.sum(dtype=np.float64))
    emission = np.exp(np.subtract(logp, maxima[:, None], dtype=np.float64))
    acc = np.zeros((len(letter), 2), np.float64)
    flat = acc.reshape(-1)
    # Even indices carry total mass, odd indices only trailing-blank mass.
    total, blanks = acc.T
    total[0] = blanks[0] = 1
    letters = np.zeros_like(total)
    for row in emission:
        # Appending a repeated letter requires a blank in the parent path.
        letters += flat[parent]
        letters[0] = 0
        letters *= row[letter]
        np.multiply(total, row[-1], out=blanks)
        np.add(blanks, letters, out=total)
    masses = total[ends]
    if masses.max(initial=0.0) < 1.0e-250:
        return None
    # Below this point all scores are safely outside the 40 nat margin.
    with np.errstate(divide="ignore"):
        return (np.log(masses) + scale).astype(np.float32)
