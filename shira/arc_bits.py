"""Bit-parallel, exact descriptor for the ARC search-order MLP.

One bit in each byte holds occupancy. Each shift is masked to the board.
The row/column population counts fit uint8 because ARC sides are at most 30.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np


@lru_cache(maxsize=192)
def _limits(h, w):
    # A 1 in each byte. Keep only existing neighbor destinations.
    row = int.from_bytes(b"\1" * w, "little")
    all_bits = int.from_bytes(b"\1" * (h * w), "little")
    north = all_bits ^ row
    west = all_bits ^ (all_bits // row)
    east = west >> 8
    return all_bits, north, west, east


def _profile(fg, colors):
    h, w = fg.shape
    n = h * w
    all_bits, north, west, east = _limits(h, w)
    z = int.from_bytes(fg.tobytes(), "little")
    size = z.bit_count()
    active = max(1, size)
    above = (z << (8 * w)) & all_bits
    below = z >> (8 * w)
    left = (z << 8) & west
    right = (z >> 8) & east
    vertical = above | below
    horizontal = left | right
    diag = ((vertical << 8) & west) | ((vertical >> 8) & east)
    four = above & below & left & right
    at_least_three = ((above & below) & horizontal) | ((left & right) & vertical)
    rows = fg.sum(1, dtype=np.uint8).tobytes()
    cols = fg.sum(0, dtype=np.uint8).tobytes()
    bins = sorted(colors)
    return (
        h / 30,
        w / 30,
        h == w,
        size / n,
        min(active, 20) / 20,
        (len(bins) - bins.count(0)) / 9,
        bins[-1] / active,
        bins[-2] / active,
        max(0, len(rows.strip(b"\0")) - 1) / h,
        max(0, len(cols.strip(b"\0")) - 1) / w,
        bins.count(1) / 9,
        (four & ~z).bit_count() / n,
        (z & ~(vertical | horizontal)).bit_count() / active,
        (z & ~diag).bit_count() / active,
        (z & ~(diag | vertical | horizontal)).bit_count() / active,
        (z & at_least_three).bit_count() / active,
        rows[0] / w,
        rows[-1] / w,
        rows.count(0) / h,
        rows.count(1) / h,
        rows.count(w) / h,
        max(rows) / w,
        ((z ^ left) & west).bit_count() / n,
        (z ^ int.from_bytes(fg[::-1].tobytes(), "little")).bit_count() / n,
        cols[0] / h,
        cols[-1] / h,
        cols.count(0) / w,
        cols.count(1) / w,
        cols.count(h) / w,
        max(cols) / h,
        ((z ^ above) & north).bit_count() / n,
        (z ^ int.from_bytes(fg[:, ::-1].tobytes(), "little")).bit_count() / n,
    )


def describe(pairs):
    batch = []
    for x, y in pairs:
        if x.shape != y.shape or x.ndim != 2 or not all(1 <= s <= 30 for s in x.shape):
            raise ValueError("route requires fixed ARC canvas")
        cx = np.bincount(x.ravel(), minlength=10).tolist()
        cy = np.bincount(y.ravel(), minlength=10).tolist()
        bg = cx.index(max(cx))
        fx = x != bg
        fy = y != bg
        changed = x != y
        size = int(np.count_nonzero(changed))
        edits = max(1, size)
        extra = (
            cy[bg] == cx[bg],
            (cy[bg] - cx[bg]) / x.size,
            cx == cy,
            sum(a > 0 and not b for a, b in zip(cy, cx, strict=True)) / 9,
            sum(a > 0 and not b for a, b in zip(cx, cy, strict=True)) / 9,
            np.count_nonzero(changed & ~fx) / edits,
            np.count_nonzero(changed & ~fy) / edits,
            np.count_nonzero(x[:, ::-1] == y) / x.size,
            np.count_nonzero(x[::-1] == y) / x.size,
            size == 0,
        )
        cx[bg] = 0
        cy[bg] = 0
        batch.append(
            _profile(fx, cx) + _profile(fy, cy) + _profile(changed, (0, size)) + extra
        )
    stack = np.array(batch, "f")
    return np.concatenate([stack.mean(0, dtype="d"), np.ptp(stack, axis=0)]).astype("f")
