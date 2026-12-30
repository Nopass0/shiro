"""A tiny, permutation-invariant prior on the order of geometric operators."""

from __future__ import annotations

import hashlib
import io
from pathlib import Path

import numpy as np

from . import arc_bits

NAMES = (
    "span",
    "wave",
    "move",
    "mirrors",
    "patch",
    "containers",
    "endpoints",
    "stripe",
)
MODEL = "arc_route.npz"
PIN = "9251deddefacf8320b5b8410becc47f77358358294e23a1575f034dd6b572e57"


def _profile(x, bg):
    fg = x != bg
    h, w = x.shape
    hv = []
    for m in (fg, fg.T):
        changes = np.count_nonzero(m[:, 1:] != m[:, :-1])
        counts = m.sum(1)
        hv.extend(
            (
                m[0].mean(),
                m[-1].mean(),
                np.mean(counts == 0),
                np.mean(counts == 1),
                np.mean(counts == m.shape[1]),
                counts.max() / m.shape[1],
                changes / m.size,
                np.mean(m != m[::-1]),
            )
        )
    pad = np.pad(fg, 1).astype("i1")
    cross = pad[1:-1, :-2] + pad[1:-1, 2:] + pad[:-2, 1:-1] + pad[2:, 1:-1]
    diag = pad[:-2, :-2] + pad[2:, 2:] + pad[:-2, 2:] + pad[2:, :-2]
    active = max(1, fg.sum())
    bins = np.sort(np.bincount(x[fg].ravel(), minlength=10))
    r, c = np.nonzero(fg)
    return np.array(
        [
            h / 30,
            w / 30,
            h == w,
            fg.mean(),
            min(active, 20) / 20,
            (bins > 0).sum() / 9,
            bins[-1] / active,
            bins[-2] / active,
            np.ptp(r) / h if r.size else 0,
            np.ptp(c) / w if c.size else 0,
            (bins == 1).sum() / 9,
            np.mean((cross == 4) & ~fg),
            ((cross == 0) & fg).sum() / active,
            ((diag == 0) & fg).sum() / active,
            ((cross + diag == 0) & fg).sum() / active,
            ((cross >= 3) & fg).sum() / active,
            *hv,
        ],
        "f",
    )


FEATURES = 2 * (32 * 3 + 10)


def describe(pairs):
    rows = []
    for x, y in pairs:
        if x.shape != y.shape:
            raise ValueError("route requires fixed canvas")
        bg = int(np.argmax(np.bincount(x.ravel(), minlength=10)))
        changed = x != y
        cy = np.bincount(y.ravel(), minlength=10)
        cx = np.bincount(x.ravel(), minlength=10)
        edits = max(1, changed.sum())
        rows.append(
            np.concatenate(
                [
                    _profile(x, bg),
                    _profile(y, bg),
                    _profile(changed.astype("i1"), 0),
                    np.array(
                        [
                            cy[bg] == cx[bg],
                            (cy[bg] - cx[bg]) / x.size,
                            np.array_equal(cx, cy),
                            np.count_nonzero((cy > 0) & (cx == 0)) / 9,
                            np.count_nonzero((cx > 0) & (cy == 0)) / 9,
                            (changed & (x == bg)).sum() / edits,
                            (changed & (y == bg)).sum() / edits,
                            np.mean(x[:, ::-1] == y),
                            np.mean(x[::-1] == y),
                            int(changed.sum() == 0),
                        ],
                        "f",
                    ),
                ]
            )
        )
    stack = np.stack(rows).astype("f")
    # Average in double precision so permutations cannot change the
    # order of equal-priority families at ordinary input sizes.
    return np.concatenate([stack.mean(0, dtype="d"), np.ptp(stack, axis=0)]).astype("f")


class Route:
    @classmethod
    def read(cls, folder):
        if folder is None or not PIN:
            return None
        path = Path(folder) / MODEL
        try:
            with path.open("rb") as f:
                data = f.read(48001)
            if len(data) > 48000 or hashlib.sha256(data).hexdigest() != PIN:
                return None
            return cls(io.BytesIO(data))
        except (ValueError, OSError, KeyError):
            return None

    def __init__(self, path):
        with np.load(path, allow_pickle=False) as data:
            self.mu, self.inv, self.w, self.b, self.out, self.bias = (
                data[k].copy() for k in ("mu", "inv", "w", "b", "out", "bias")
            )
        for z, shape in zip(
            vars(self).values(),
            ((FEATURES,), (FEATURES,), (32, FEATURES), (32,), (8, 32), (8,)),
            strict=True,
        ):
            if (
                z.dtype != np.dtype("<f4")
                or z.shape != shape
                or not np.isfinite(z).all()
            ):
                raise ValueError("route shape")

    def predict(self, x):
        f = np.clip((x - self.mu) * self.inv, -4.0, 4.0)
        h = np.tanh(np.einsum("...k,jk->...j", f, self.w) + self.b)
        logits = np.einsum("...k,jk->...j", h, self.out) + self.bias
        return np.argsort(-logits, axis=-1, kind="stable")

    def order(self, search):
        if not search.same:
            return [8]
        return self.predict(
            arc_bits.describe(
                (g.a, y) for g, y in zip(search.observed, search.ys, strict=True)
            )
        ).tolist()
