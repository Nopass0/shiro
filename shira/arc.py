"""Bounded program induction over small integer grids, with optional CPU ranking.

The only observations are the demonstrated input/output pairs and a new input.
No task ID, file lookup, test label or executable user code enters the search.
"""

from __future__ import annotations

import io
import math
import time
import zipfile
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

MAX_SIDE = 30
MODEL = "arc.npz"
VERSION = 1
FAMILIES = (
    "palette",
    "geometry",
    "scale",
    "tile",
    "stamp",
    "sample",
    "crop",
    "objects",
    "panel",
    "cells",
    "line",
    "box",
    "holes",
    "motion",
    "symmetry",
    "period",
    "local",
    "count",
    "compose",
    "constant",
)
FAMILY_INDEX = {k: i for i, k in enumerate(FAMILIES)}
SYMMETRIES = (
    "Сохранить расположение",
    "Повернуть влево",
    "Повернуть на 180°",
    "Повернуть вправо",
    "Отразить слева направо",
    "Поменять строки и столбцы",
    "Отразить сверху вниз",
    "Отразить по второй диагонали",
)
FULL = (slice(None), slice(None))
CROSS = ((-1, 0), (1, 0), (0, -1), (0, 1))
EIGHT = CROSS + ((-1, -1), (-1, 1), (1, -1), (1, 1))


def _grid(value):
    if isinstance(value, np.ndarray):
        if value.ndim != 2 or not all(1 <= n <= MAX_SIDE for n in value.shape):
            raise ValueError
        if value.dtype.kind not in "iu" or value.min() < 0 or value.max() > 9:
            raise ValueError
        return np.array(value, dtype=np.uint8, order="C", copy=True)
    if not isinstance(value, (list, tuple)) or not 1 <= len(value) <= MAX_SIDE:
        raise ValueError
    if not isinstance(value[0], (list, tuple)) or not 1 <= len(value[0]) <= MAX_SIDE:
        raise ValueError
    width = len(value[0])
    for row in value:
        if not isinstance(row, (list, tuple)) or len(row) != width:
            raise ValueError
        if any(type(v) is not int or not 0 <= v <= 9 for v in row):
            raise ValueError
    return np.array(value, np.uint8)


def _validated(train, query):
    if not isinstance(train, (list, tuple)) or not 1 <= len(train) <= 20:
        raise ValueError
    xs = []
    ys = []
    for pair in train:
        if not isinstance(pair, dict):
            raise TypeError
        xs.append(_grid(pair.get("input")))
        ys.append(_grid(pair.get("output")))
    return xs, ys, _grid(query)


def _d4(x, code):
    if code == 0:
        return x
    if code == 1:
        return x.T[::-1]
    if code == 2:
        return x[::-1, ::-1]
    if code == 3:
        return x[::-1].T
    if code == 4:
        return x[:, ::-1]
    if code == 5:
        return x.T
    if code == 6:
        return x[::-1]
    return x[::-1, ::-1].T


def _bounds(mask):
    r, c = np.nonzero(mask)
    if r.size == 0:
        return None
    return int(r.min()), int(c.min()), int(r.max()) + 1, int(c.max()) + 1


def _rect(bounds):
    top, left, bottom, right = bounds
    return slice(top, bottom), slice(left, right)


def _counts(a):
    return np.bincount(a.ravel(), minlength=10)


def _mode(a):
    return int(np.argmax(_counts(a)))


def _runs(flags):
    """Half-open index intervals where a predicate is true."""
    changes = []
    active = False
    for i, value in enumerate(flags.tolist()):
        if value != active:
            changes.append(i)
            active = value
    if active:
        changes.append(len(flags))
    return list(zip(changes[::2], changes[1::2], strict=True))


@dataclass(slots=True)
class _Piece:
    area: int
    top: int
    left: int
    bottom: int
    right: int
    colors: int
    color: int
    border: bool
    mask: np.ndarray
    crop: np.ndarray

    @property
    def height(self):
        return self.bottom - self.top

    @property
    def width(self):
        return self.right - self.left

    @property
    def box(self):
        return self.height * self.width

    @property
    def rect(self):
        return slice(self.top, self.bottom), slice(self.left, self.right)


def _pieces(a, bg, diagonal, mono):
    """Components in raster order with a one-byte sentinel around the board.

    Internal ARC labels are 0..15. A sentinel lets the flood use flat offsets
    without testing four bounds or creating NumPy scalars at every neighbor.
    """
    h, w = a.shape
    stride = w + 2
    cells = bytearray(b"\xff") * ((h + 2) * stride)
    raw = a.astype(np.uint8, copy=False).tobytes()
    for start in range(0, h * w, w):
        i = (start // w + 1) * stride + 1
        cells[i : i + w] = raw[start : start + w]
    offsets = (-stride, stride, -1, 1)
    if diagonal:
        offsets += (-stride - 1, -stride + 1, stride - 1, stride + 1)
    objects = []
    for i, color in enumerate(cells):
        if color == 255 or color == bg:
            continue
        cells[i] = 255
        queue = [i]
        top, left = divmod(i, stride)
        right = left
        bottom = top
        palette = 1 << color
        for pos in queue:
            row, col = divmod(pos, stride)
            if row < top:
                top = row
            elif row > bottom:
                bottom = row
            if col < left:
                left = col
            elif col > right:
                right = col
            for d in offsets:
                index = pos + d
                c = cells[index]
                if c == 255 or c == bg or (mono and c != color):
                    continue
                queue.append(index)
                cells[index] = 255
                if not mono:
                    palette |= 1 << c
        # top and left become zero-based. Bottom and right are exclusive.
        top -= 1
        left -= 1
        crop = a[top:bottom, left:right]
        if len(queue) == crop.size:
            mask = np.ones(crop.shape, bool)
        else:
            mask = np.zeros(crop.shape, bool)
            for pos in queue:
                row, col = divmod(pos, stride)
                mask[row - top - 1, col - left - 1] = True
        objects.append(
            _Piece(
                len(queue),
                top,
                left,
                bottom,
                right,
                palette.bit_count(),
                color,
                top == 0 or left == 0 or bottom == h or right == w,
                mask,
                crop,
            )
        )
    return objects


class _View:
    """Shared per-grid facts. Cache only during a single call."""

    __slots__ = ("a", "bg", "cache", "colors", "counts", "edge", "freq", "h", "w")

    def __init__(self, a):
        self.a = a
        self.h, self.w = a.shape
        self.counts = _counts(a)
        self.colors = tuple(np.flatnonzero(self.counts).tolist())
        self.freq = tuple(sorted(self.colors, key=lambda c: (-self.counts[c], c)))
        self.bg = self.freq[0]
        self.edge = _mode(np.concatenate((a[0], a[-1], a[1:-1, 0], a[1:-1, -1])))
        self.cache = {}

    def parts(self, bg, diagonal=False, mono=True):
        key = ("parts", bg, diagonal, mono)
        if key not in self.cache:
            self.cache[key] = _pieces(self.a, bg, diagonal, mono)
        return self.cache[key]

    def get(self, key, fn):
        if key not in self.cache:
            self.cache[key] = fn()
        return self.cache[key]


@dataclass(slots=True)
class _Hypothesis:
    output: np.ndarray
    rule: str
    family: str
    cost: float
    changed: int
    unseen: int
    support: set[str] = field(default_factory=set)
    variants: int = 0
    heuristic: float = 0.0
    confidence: float = 0.0
    score: float = 0.0


class _Stop(Exception):
    def __init__(self, cancelled):
        self.cancelled = cancelled


class _Search:
    def __init__(self, xs, ys, query, deadline, cancel):
        self.observed = [_View(x) for x in xs]
        self.query = _View(query)
        self.ys = ys
        self.raw_y = tuple(y.tobytes() for y in ys)
        self.first = self.observed[0]
        self.views = [*self.observed, self.query]
        self.out = ys[0]
        self.same = all(x.shape == y.shape for x, y in zip(xs, ys, strict=True))
        self.fixed = all(y.shape == ys[0].shape for y in ys)
        self.deadline = deadline
        self.cancel = cancel
        self.checked = 0
        self.found = {}
        self.complete = True
        self.cancelled = False
        self.secondary = False
        self.programs = False
        self.fourth = None

    def guard(self):
        if self.cancel():
            raise _Stop(True)
        if time.perf_counter() >= self.deadline:
            raise _Stop(False)

    def backgrounds(self, all_colors=False):
        """Equivalent training and query roles are evaluated just once."""
        roles = [
            ("фон", lambda g: g.bg),
            ("нулевой цвет", lambda g: 0),
            ("край", lambda g: g.edge),
        ]
        if all_colors:
            roles.extend(
                [
                    ("редкий цвет", lambda g: g.freq[-1]),
                    ("второй по частоте", lambda g: g.freq[min(len(g.freq) - 1, 1)]),
                ]
            )
            shared = set(self.first.colors)
            for g in self.views[1:]:
                shared.intersection_update(g.colors)
            roles.extend((f"цвет {c}", lambda g, c=c: c) for c in sorted(shared))
        seen = set()
        for name, role in roles:
            values = tuple(role(g) for g in self.views)
            if values in seen:
                continue
            seen.add(values)
            yield name, role

    def test(self, family, name, fn, cost=1.0, *, paint=True, strict=False):
        """Infer one consistent optional color substitution on all demonstrations.

        The query is transformed only after the rule exactly matches every target.
        A partial match never enters the output set.
        """
        self.checked += 1
        self.guard()
        mapping = [-1] * 16 if paint else None
        for g, y, expected in zip(self.observed, self.ys, self.raw_y, strict=True):
            if g is not self.first:
                self.guard()
            pred = fn(g)
            if pred is None or pred.shape != y.shape:
                return
            if not paint:
                if not np.array_equal(pred, y):
                    return
                continue
            # Most rejected candidates contradict the first few color pairs.
            # Checking a byte stream avoids allocating lookup arrays for them.
            if pred.dtype.itemsize > 1:
                pred = pred.astype(np.uint8)
            for label, ink in zip(pred.tobytes(), expected, strict=True):
                if label > 15:
                    return
                previous = mapping[label]
                if previous != ink:
                    if previous != -1:
                        return
                    mapping[label] = ink
        z = fn(self.query)
        if z is None or z.ndim != 2 or not all(1 <= s <= MAX_SIDE for s in z.shape):
            return
        if z.min() < 0 or z.max() > (15 if paint else 9):
            return
        changes = unseen = 0
        if mapping is not None:
            mapping = np.asarray(mapping, dtype=np.int16)
            available = mapping >= 0
            changes = int(np.count_nonzero(available & (mapping != np.arange(16))))
            if changes or strict or z.max() > 9:
                missing = ~available & (np.bincount(z.ravel(), minlength=16) > 0)
                unseen = int(np.count_nonzero(missing))
                if (strict and unseen) or missing[10:].any():
                    return
            if changes:
                table = np.where(available, mapping, np.arange(16)).astype(np.uint8)
                z = table[z.astype(np.uint8, copy=False)]
                if not strict:
                    name = (
                        "Заменить цвета"
                        if family == "palette"
                        else name + " и заменить цвета"
                    )
                    cost += 0.50 + 0.16 * changes
        z = np.ascontiguousarray(z, dtype=np.uint8)
        key = (z.shape, z.tobytes())
        hyp = self.found.get(key)
        if hyp is None:
            hyp = _Hypothesis(z, name, family, float(cost), changes, unseen)
            self.found[key] = hyp
        elif cost + unseen < hyp.cost + hyp.unseen:
            hyp.rule = name
            hyp.family = family
            hyp.cost = float(cost)
            hyp.changed = changes
            hyp.unseen = unseen
        hyp.support.add(family)
        hyp.variants += 1

    def orientations(self, family, name, fn, cost=1.0, *, turns=True):
        """Compose a crop or a panel with a dihedral transform."""
        first = fn(self.first)
        if first is None:
            return
        for code in range(8 if turns else 1):
            if (first.shape[::-1] if code % 2 else first.shape) != self.out.shape:
                continue

            def transformed(g, code=code):
                a = first if g is self.first else fn(g)
                return None if a is None else _d4(a, code)

            desc = name if code == 0 else name + " и " + SYMMETRIES[code].lower()
            self.test(family, desc, transformed, cost + (0.95 if code else 0.0))

    def run(self, *, base_only=False, programs=True, flow=False, route=None):
        try:
            self.guard()
            for group in _BASE_GROUPS if base_only else _GROUPS:
                group(self)
                self.guard()
            if programs and not base_only and not self.found:
                from .arc_programs import learn

                self.programs = True
                learn(self)
                self.guard()
                if (
                    flow
                    and not self.found
                    and len(self.observed) >= 2
                    and sum(y.size for y in self.ys) <= 6000
                ):
                    from .arc_flow import explore

                    self.fourth = explore(
                        self, route.order(self) if route is not None else None
                    )
                    self.guard()
        except _Stop as stop:
            self.complete = False
            self.cancelled = stop.cancelled
            if stop.cancelled:
                self.found.clear()
        return list(self.found.values())


def _palette(s):
    if not s.same:
        return
    s.test("palette", SYMMETRIES[0], lambda g: g.a, 0.25)
    for selector, desc in (
        (0, "по убыванию частоты"),
        (1, "по возрастанию частоты"),
        (2, "по номеру"),
    ):

        def labels(g, selector=selector):
            colors = (g.freq, tuple(reversed(g.freq)), g.colors)[selector]
            table = np.zeros(10, np.uint8)
            table[list(colors)] = np.arange(len(colors), dtype=np.uint8)
            return table[g.a]

        s.test("palette", "Перекрасить " + desc, labels, 1.5, strict=True)
    for name, role in s.backgrounds():

        def swap(g, role=role):
            rest = [i for i in g.freq if i != role(g)]
            if len(rest) != 2:
                return None
            a, b = rest
            table = np.arange(10, dtype=np.uint8)
            table[a] = b
            table[b] = a
            return table[g.a]

        s.test(
            "palette", "Поменять два цвета, сохранив " + name, swap, 1.2, paint=False
        )

        def invert(g, role=role):
            if len(g.colors) != 2 or role(g) not in g.colors:
                return None
            return np.where(g.a == role(g), sum(g.colors) - role(g), role(g)).astype(
                np.uint8
            )

        s.test("palette", "Поменять местами фон и рисунок", invert, 1.1, paint=False)


def _expand(a, ny, nx, kind, bg=0):
    if ny < 1 or nx < 1 or a.shape[0] * ny > MAX_SIDE or a.shape[1] * nx > MAX_SIDE:
        return None
    if kind == 0:
        return np.repeat(np.repeat(a, ny, axis=0), nx, axis=1)
    if kind == 1:
        return np.tile(a, (ny, nx))
    if kind in (2, 3, 4):
        if (ny, nx) != a.shape:
            return None
        mask = a != bg
        blocks = np.where(
            (mask if kind != 4 else ~mask)[:, :, None, None],
            a[None, None, :, :] if kind != 3 else a[:, :, None, None],
            bg,
        )
        if kind == 3:
            blocks = np.where(mask[None, None, :, :], blocks, bg)
        return blocks.transpose(0, 2, 1, 3).reshape(ny * ny, nx * nx).astype(np.uint8)
    rows = []
    for i in range(ny):
        pieces = []
        for j in range(nx):
            if kind == 5:
                b = a[:: (-1 if i % 2 else 1), :: (-1 if j % 2 else 1)]
            elif kind == 6:
                b = _d4(a, 2 * ((i + j) % 2))
            elif kind == 7:
                b = a if (i + j) % 2 == 0 else np.full_like(a, bg)
            else:
                if a.shape[0] != a.shape[1]:
                    return None
                b = _d4(a, (i + j) % 4)
            pieces.append(b)
        rows.append(np.hstack(pieces))
    return np.vstack(rows)


def _geometry(s):
    h, w = s.out.shape
    for code, name in enumerate(SYMMETRIES):
        a = _d4(s.first.a, code)
        y, x = a.shape
        if (y, x) == (h, w):
            if code:
                s.test("geometry", name, lambda g, c=code: _d4(g.a, c), 1.0)
            continue
        if h % y or w % x:
            continue
        ny, nx = h // y, w // x
        for i, action in enumerate(
            (
                "Увеличить клетки",
                "Повторить рисунок",
                "Повторить рисунок по его маске",
                "Заполнить клетки силуэтом",
                "Повторить рисунок по пустым клеткам",
                "Состыковать зеркальные копии",
                "Чередовать повороты на 180°",
                "Разложить копии в шахматном порядке",
                "Чередовать повороты на 90°",
            )
        ):
            if i in (2, 3, 4) and (ny, nx) != (y, x):
                continue
            if code and i > 1:
                continue
            family = "scale" if i == 0 else "stamp" if i in (2, 3, 4) else "tile"
            cost = (1.15 if i <= 1 else 2.0) + 0.8 * bool(code)
            for bg in (0, None) if i in (2, 3, 4, 7) else (0,):

                def expand(g, code=code, i=i, bg=bg, ny=ny, nx=nx):
                    b = _d4(g.a, code)
                    fy, fx = b.shape if i in (2, 3, 4) else (ny, nx)
                    return _expand(b, fy, fx, i, g.bg if bg is None else bg)

                label = action if not code else name + " и " + action.lower()
                s.test(family, label, expand, cost)
        if (ny, nx) == a.shape and not code:
            for k, action in enumerate(
                ("Увеличить в размер рисунка", "Выложить мозаику по размерам рисунка")
            ):
                s.test(
                    "scale" if k == 0 else "tile",
                    action,
                    lambda g, k=k: _expand(g.a, g.h, g.w, k),
                    1.8,
                )
    # Reflection about a shared edge (middle row or column appears once).
    if (
        h in (s.first.h, 2 * s.first.h - 1)
        and w in (s.first.w, 2 * s.first.w - 1)
        and not s.same
    ):
        vertical = h != s.first.h
        horizontal = w != s.first.w
        for code in (0, 2, 4, 6):

            def reflect(g, code=code):
                b = _d4(g.a, code)
                if horizontal:
                    b = np.hstack((b, b[:, -2::-1]))
                if vertical:
                    b = np.vstack((b, b[-2::-1]))
                return b

            s.test("geometry", "Продолжить зеркально от края", reflect, 2.2)


def _shrink(s):
    h, w = s.out.shape
    y, x = s.first.a.shape
    if (h, w) == (y, x) or y % h or x % w:
        return
    fy, fx = y // h, x // w

    def cells(g):
        if g.h % fy or g.w % fx:
            return None
        return (
            g.a.reshape(g.h // fy, fy, g.w // fx, fx)
            .transpose(0, 2, 1, 3)
            .reshape(g.h // fy, g.w // fx, -1)
        )

    for iy in sorted({0, fy - 1, fy // 2}):
        for ix in sorted({0, fx - 1, fx // 2}):
            s.test(
                "sample",
                "Взять по одной клетке из каждого блока",
                lambda g, iy=iy, ix=ix: g.a[iy::fy, ix::fx],
                1.5,
            )
    for i, name in enumerate(
        (
            "частый цвет",
            "редкий цвет",
            "самый большой номер",
            "наименьший номер",
            "число заполненных клеток",
            "число разных цветов",
        )
    ):

        def pool(g, i=i):
            a = cells(g)
            if a is None:
                return None
            if i == 2:
                return a.max(axis=2)
            if i == 3:
                return a.min(axis=2)
            if i == 4:
                return np.minimum(9, (a != 0).sum(axis=2)).astype(np.uint8)
            result = np.empty(a.shape[:2], np.uint8)
            for idx in np.ndindex(*result.shape):
                b = _counts(a[idx])
                if i == 5:
                    result[idx] = min(9, np.count_nonzero(b))
                elif i == 0:
                    result[idx] = b.argmax()
                else:
                    result[idx] = np.where(b > 0, b, a.shape[2] + 1).argmin()
            return result

        s.test("sample", "В каждом блоке выбрать " + name, pool, 2.2)


def _crop(s):
    if s.same:
        return
    oh, ow = s.out.shape
    for label, role in s.backgrounds(all_colors=True):
        for invert in (False, True):

            def clipped(g, role=role, invert=invert, pad=0):
                mask = (g.a == role(g)) if invert else (g.a != role(g))
                box = _bounds(mask)
                if box is None:
                    return None
                t, l, b, r = box
                t, l, b, r = (
                    max(0, t - pad),
                    max(0, l - pad),
                    min(g.h, b + pad),
                    min(g.w, r + pad),
                )
                if t >= b or l >= r:
                    return None
                return g.a[t:b, l:r]

            name = (
                ("Обрезать по границам цвета" if invert else "Обрезать фон")
                + " ("
                + label
                + ")"
            )
            s.orientations("crop", name, clipped, 1.65)
            for pad, desc in ((-1, "Снять рамку"), (1, "Оставить рамку")):
                s.test(
                    "crop",
                    desc + " вокруг области",
                    lambda g, pad=pad, f=clipped: f(g, pad=pad),
                    2.4,
                )

        def occupied(g, role=role):
            mask = g.a != role(g)
            return g.a[np.ix_(mask.any(axis=1), mask.any(axis=0))]

        s.test("crop", "Удалить пустые строки и столбцы", occupied, 2.0)
    for axis in (-1, 0, 1):

        def compressed(g, axis=axis):
            a = g.a
            if axis != 1:
                a = a[np.r_[True, (a[1:] != a[:-1]).any(axis=1)]]
            if axis != 0:
                a = a[:, np.r_[True, (a[:, 1:] != a[:, :-1]).any(axis=0)]]
            return a

        s.test("crop", "Сжать повторяющиеся полосы", compressed, 1.85)
    for margin in range(1, 5):
        s.test(
            "crop",
            "Удалить внешние слои",
            lambda g, m=margin: g.a[m:-m, m:-m],
            1.6 + margin * 0.15,
        )
    if s.fixed and oh <= s.first.h and ow <= s.first.w:
        for y in (0, 1, 2):
            for x in (0, 1, 2):

                def window(g, y=y, x=x):
                    if oh > g.h or ow > g.w:
                        return None
                    top, left = (g.h - oh) * y // 2, (g.w - ow) * x // 2
                    return g.a[top : top + oh, left : left + ow]

                s.test("crop", "Вырезать прямоугольник относительно края", window, 3.7)


def _split(a, axis, n, sep):
    b = a.T if axis else a
    sz, rest = divmod(len(b) - (n - 1) * sep, n)
    if sz < 1 or rest:
        return None
    pieces = [b[(sz + sep) * i : (sz + sep) * i + sz] for i in range(n)]
    return [p.T for p in pieces] if axis else pieces


def _panel_rules(s, fn, n, label):
    for index in range(n):

        def at(g, i=index):
            p = fn(g)
            return None if p is None else p[i]

        s.orientations("panel", f"Взять часть {index + 1}", at, 2.1, turns=False)
    for bg_name, role in s.backgrounds():
        for most in (False, True):

            def occupied(g, role=role, most=most):
                panels = fn(g)
                if panels is None:
                    return None
                return (max if most else min)(
                    panels, key=lambda x: int(np.count_nonzero(x != role(g)))
                )

            s.test(
                "panel",
                "Выбрать самую заполненную часть"
                if most
                else "Выбрать самую пустую часть",
                occupied,
                2.1,
            )
        for rev in (False, True):

            def overlay(g, role=role, rev=rev):
                panels = fn(g)
                if panels is None:
                    return None
                if rev:
                    panels = panels[::-1]
                a = panels[0].copy()
                for p in panels[1:]:
                    mask = p != role(g)
                    a[mask] = p[mask]
                return a

            s.test("panel", "Наложить части в заданном порядке", overlay, 1.9)
        if n <= 3:
            for code in range(8) if n == 2 and bg_name == "фон" else (0,):

                def binary(g, role=role, code=code):
                    parts = fn(g)
                    if parts is None:
                        return None
                    a = (parts[0] != role(g)).astype(np.uint8)
                    for i, b in enumerate(parts[1:], 1):
                        b = _d4(b, code)
                        if b.shape != a.shape:
                            return None
                        a += (b != role(g)).astype(np.uint8) << i
                    return a

                s.test(
                    "panel",
                    "Сопоставить маски частей " + label,
                    binary,
                    2.0 + bool(code),
                    strict=True,
                )
        if n == 2:
            for action, desc in enumerate(
                (
                    "пересечение",
                    "объединение",
                    "различия",
                    "пустые клетки",
                    "левый остаток",
                    "правый остаток",
                )
            ):

                def combine(g, role=role, action=action):
                    pair = fn(g)
                    if pair is None:
                        return None
                    a, b = (p != role(g) for p in pair)
                    if action == 0:
                        return a & b
                    if action == 1:
                        return a | b
                    if action == 2:
                        return a ^ b
                    if action == 3:
                        return ~(a | b)
                    if action == 4:
                        return a & ~b
                    return ~a & b

                s.test(
                    "panel",
                    "Сопоставить части и выделить " + desc,
                    combine,
                    1.6,
                    strict=True,
                )


def _panels(s):
    h, w = s.out.shape
    for axis in (0, 1):
        if s.first.a.shape[1 - axis] != s.out.shape[1 - axis]:
            continue
        for n in range(2, 6):
            gap = s.first.a.shape[axis] - n * s.out.shape[axis]
            if gap < 0 or gap % (n - 1):
                continue
            sep = gap // (n - 1)
            if sep > 3:
                continue

            def split(g, axis=axis, n=n, sep=sep):
                return g.get(("split", axis, n, sep), lambda: _split(g.a, axis, n, sep))

            _panel_rules(s, split, n, "по вертикали" if axis == 0 else "по горизонтали")
    for sy in (0, 1):
        for sx in (0, 1):
            if (2 * h + sy, 2 * w + sx) != s.first.a.shape:
                continue

            def quarters(g, sy=sy, sx=sx):
                y, ry = divmod(g.h - sy, 2)
                x, rx = divmod(g.w - sx, 2)
                if ry or rx or not y or not x:
                    return None
                return [g.a[:y, :x], g.a[:y, -x:], g.a[-y:, :x], g.a[-y:, -x:]]

            _panel_rules(s, quarters, 4, "по углам")


def _shape_key(mask):
    return min((b.shape, b.tobytes()) for b in (_d4(mask, i) for i in range(8)))


def _holes(mask):
    """Four-connected flood of every border void with one bit per byte."""
    from .arc_bits import _limits

    h, w = mask.shape
    if h <= 2 or w <= 2:
        return np.zeros_like(mask, bool)
    all_bits, north, west, east = _limits(h, w)
    empty = all_bits ^ int.from_bytes(mask.astype(bool, copy=False).tobytes(), "little")
    step = 8 * w
    interior = west & east & north & (all_bits >> step)
    reachable = empty & ~interior
    while True:
        expanded = (
            ((reachable << 8) & west)
            | ((reachable >> 8) & east)
            | (reachable << step)
            | (reachable >> step)
        )
        following = reachable | (expanded & empty)
        if following == reachable:
            break
        reachable = following
    return (
        np.frombuffer((empty ^ reachable).to_bytes(h * w, "little"), dtype=bool)
        .reshape(h, w)
        .copy()
    )


FEATURES = (
    "площади",
    "площади рамки",
    "высоте",
    "ширине",
    "заполнению",
    "числу цветов",
    "частоте формы",
    "частоте цвета",
    "частоте размера",
    "числу пробелов",
    "близости к границе",
    "вертикали",
    "горизонтали",
    "числу внутренних клеток",
    "вытянутости",
    "сплошности",
    "смещению от центра",
)


class _Objects:
    def __init__(self, g, bg, diag, mono):
        self.parts = g.parts(bg, diag, mono)
        self.index = np.zeros_like(g.a, dtype=np.int16)
        self.props = ()
        self.bg = bg
        self.masks = {}
        if not 1 <= len(self.parts) <= 96:
            return
        areas = Counter(p.area for p in self.parts)
        colors = Counter(p.color for p in self.parts)
        shapes = [_shape_key(p.mask) for p in self.parts]
        counts = Counter(shapes)
        attributes = []
        for i, (p, signature) in enumerate(zip(self.parts, shapes, strict=True)):
            self.index[p.rect][p.mask] = 1 + i
            holes = int(_holes(p.mask).sum()) if min(p.height, p.width) > 2 else 0
            attributes.append(
                (
                    p.area,
                    p.box,
                    p.height,
                    p.width,
                    p.area / p.box,
                    p.colors,
                    counts[signature],
                    colors[p.color],
                    areas[p.area],
                    p.box - p.area,
                    int(p.border),
                    p.top,
                    p.left,
                    holes,
                    p.width - p.height,
                    int(p.area == p.box),
                    abs(p.top + p.bottom - g.h) + abs(p.left + p.right - g.w),
                )
            )
        self.props = tuple(np.array(row) for row in zip(*attributes, strict=True))

    def best(self, i, high):
        if not self.props:
            return None
        values = self.props[i]
        return self.parts[int(values.argmax() if high else values.argmin())]

    def selected(self, i, high):
        if not self.props:
            return None
        if (i, high) not in self.masks:
            values = self.props[i]
            target = values.max() if high else values.min()
            chosen = np.empty(len(values) + 1, bool)
            chosen[0] = False
            chosen[1:] = values == target
            self.masks[i, high] = chosen[self.index]
        return self.masks[i, high]


def _objects(s):
    # Multiple segmentations are useful when touching strokes change color.
    for label, role in s.backgrounds():
        for diag, mono in ((False, True), (True, True), (False, False), (True, False)):
            if not mono and all(len(g.colors) <= 2 for g in s.views):
                continue

            def collection(g, role=role, diag=diag, mono=mono):
                s.guard()
                bg = role(g)
                return g.get(
                    ("group", bg, diag, mono), lambda: _Objects(g, bg, diag, mono)
                )

            group = collection(s.first)
            if not group.props:
                continue
            cost = 1.75 + 0.25 * diag + 0.2 * (not mono) + 0.22 * (label != "фон")
            if not s.same:
                _object_crops(s, collection, cost)
            else:
                _object_masks(s, collection, cost)


def _object_crops(s, collection, cost):
    group = collection(s.first)
    processed = set()
    for i, feature in enumerate(FEATURES):
        for high in (True, False):
            selected = group.best(i, high)
            if sorted((selected.height, selected.width)) != sorted(s.out.shape):
                continue
            refs = [collection(g).best(i, high) for g in s.views]
            if any(p is None for p in refs):
                continue
            key = tuple(id(p) for p in refs)
            if key in processed:
                continue
            processed.add(key)
            name = (
                "Выбрать "
                + ("первый" if high else "последний")
                + " объект в порядке убывания по "
                + feature
            )
            for isolate in (False, True):

                def crop(g, i=i, high=high, isolate=isolate):
                    objects = collection(g)
                    p = objects.best(i, high)
                    if p is None:
                        return None
                    if not isolate:
                        return p.crop
                    return np.where(p.mask, p.crop, objects.bg).astype(np.uint8)

                s.orientations("objects", name, crop, cost + 0.12 * isolate + 0.04 * i)
    # Arrange detected colors by position, area or original order.
    oh, ow = s.out.shape
    if oh * ow == len(group.parts) and min(oh, ow) == 1:
        for k in (0, 2, 3, 11, 12):
            for desc in (True, False):

                def row(g, k=k, desc=desc):
                    objects = collection(g)
                    if not objects.props:
                        return None
                    idx = sorted(
                        range(len(objects.parts)),
                        key=lambda j: objects.props[k][j],
                        reverse=desc,
                    )
                    line = np.array([objects.parts[n].color for n in idx], np.uint8)
                    return line.reshape(1, -1) if oh == 1 else line.reshape(-1, 1)

                s.test(
                    "count", "Собрать цвета объектов по " + FEATURES[k], row, cost + 0.7
                )


def _object_masks(s, collection, cost):
    group = collection(s.first)
    seen = set()
    for i, feature in enumerate(FEATURES):
        if i not in (4, 11, 12, 14, 16) and group.props[i].max() <= 14:

            def classes(g, i=i):
                objects = collection(g)
                if not objects.props:
                    return None
                x = objects.props[i]
                if x.max() > 14:
                    return None
                table = np.empty(len(x) + 1, np.uint8)
                table[0] = 0
                table[1:] = x + 1
                return table[objects.index]

            s.test(
                "objects",
                "Раскрасить объекты по " + feature,
                classes,
                cost + 0.65,
                strict=True,
            )
        if len(group.parts) == 1:
            continue
        for high in (False, True):
            # Skip redundant selection vectors, including on the query.
            values = group.props[i]
            if values.min() == values.max() and len(group.parts) > 1:
                continue
            if any(not collection(g).props for g in s.views):
                continue
            key = tuple(
                (p == (p.max() if high else p.min())).tobytes()
                for p in (collection(g).props[i] for g in s.views)
            )
            if key in seen:
                continue
            seen.add(key)
            threshold = "максимальным" if high else "минимальным"
            for action, verb in enumerate(("Оставить", "Убрать", "Перекрасить")):

                def mask(g, i=i, high=high, action=action):
                    objects = collection(g)
                    selected = objects.selected(i, high)
                    if selected is None:
                        return None
                    if action == 2:
                        return np.where(selected, 10, g.a)
                    return np.where(
                        selected if not action else ~selected, g.a, objects.bg
                    ).astype(np.uint8)

                s.test(
                    "objects",
                    verb + " объекты с " + threshold + " значением по " + feature,
                    mask,
                    cost + 0.4 + 0.05 * i,
                )
    for code in (1, 2, 3, 4, 6):

        def turn(g, code=code):
            objects = collection(g)
            if not objects.props:
                return None
            out = np.full_like(g.a, objects.bg)
            for p in objects.parts:
                a = _d4(p.crop, code)
                if a.shape != p.crop.shape:
                    return None
                out[p.rect][_d4(p.mask, code)] = a[_d4(p.mask, code)]
            return out

        s.test("objects", SYMMETRIES[code] + " каждый объект", turn, cost + 0.7)


def _fences(a, color):
    rows = _runs(~np.all(a == color, axis=1))
    cols = _runs(~np.all(a == color, axis=0))
    if not rows or not cols or len(rows) * len(cols) < 2:
        return None
    return [[a[r:b, c:d] for c, d in cols] for r, b in rows]


def _cells(s):
    first = s.first
    lines = {
        int(row[0]) for a in (first.a, first.a.T) for row in a if np.all(row == row[0])
    }
    for color in sorted(lines):

        def cells(g, color=color):
            return g.get(("fence", color), lambda: _fences(g.a, color))

        parts = cells(first)
        if not parts:
            continue
        h, w = len(parts), len(parts[0])
        if (h, w) == s.out.shape:
            for k, desc in enumerate(
                (
                    "частый цвет",
                    "заметный цвет",
                    "занятость",
                    "число цветов",
                    "число точек",
                    "цвет в центре",
                    "различие с фоном",
                )
            ):

                def summaries(g, k=k):
                    group = cells(g)
                    if not group:
                        return None
                    out = np.empty((len(group), len(group[0])), np.uint8)
                    for i, row in enumerate(group):
                        for j, a in enumerate(row):
                            counts = _counts(a)
                            if k == 0:
                                v = counts.argmax()
                            elif k == 1:
                                counts[0] = 0
                                v = counts.argmax()
                            elif k == 2:
                                v = int(a.any())
                            elif k == 3:
                                v = min(9, np.count_nonzero(counts))
                            elif k == 4:
                                v = min(9, np.count_nonzero(a))
                            elif k == 5:
                                v = a[a.shape[0] // 2, a.shape[1] // 2]
                            else:
                                v = int(a.min() != a.max())
                            out[i, j] = v
                    return out

                s.test(
                    "cells",
                    "Свести каждый отсек к одной клетке (" + desc + ")",
                    summaries,
                    2.2,
                )
        if s.out.shape == parts[0][0].shape and h * w <= 16:

            def flat(g, h=h, w=w):
                grid = cells(g)
                if not grid:
                    return None
                result = [a for row in grid for a in row]
                if len(result) != h * w or any(
                    a.shape != result[0].shape for a in result
                ):
                    return None
                return result

            _panel_rules(s, flat, h * w, "по разделителям")
            for k in (0, 1, 2):

                def odd(g, k=k):
                    cells_flat = flat(g)
                    if not cells_flat:
                        return None
                    signatures = [
                        a.tobytes()
                        if k == 0
                        else _shape_key(a != 0)
                        if k == 1
                        else tuple(_counts(a))
                        for a in cells_flat
                    ]
                    counts = Counter(signatures)
                    return cells_flat[
                        min(range(len(signatures)), key=lambda i: counts[signatures[i]])
                    ]

                s.test("cells", "Выбрать отличающийся отсек", odd, 2.1)
        if s.same:
            for mode in (0, 1, 2):

                def paint(g, mode=mode, color=color):
                    a = g.a.copy()
                    grid = _fences(a, color)
                    if not grid:
                        return None
                    for row in grid:
                        for part in row:
                            value = int(part.max()) if mode == 0 else _mode(part)
                            if mode == 2:
                                counts = _counts(part)
                                counts[0] = 0
                                value = int(counts.argmax())
                            part[:] = value
                    return a

                s.test("cells", "Залить отсеки их цветами", paint, 2.7)


def _marked(g, mask, label=10):
    return np.where(mask, label, g.a).astype(np.uint8)


def _line_images(g, bg):
    """For every direction, first non-background pixel visible from each cell."""
    a = g.a
    images = []
    for dy, dx in EIGHT:
        if dy == 0:
            b = a if dx > 0 else a[:, ::-1]
            index = np.maximum.accumulate(np.where(b != bg, np.arange(g.w), -1), axis=1)
            out = np.take_along_axis(b, index, axis=1)
            out[index < 0] = bg
            if dx < 0:
                out = out[:, ::-1]
        else:
            out = a.copy()
            steps = range(1, g.h) if dy > 0 else range(g.h - 2, -1, -1)
            start = max(0, dx)
            end = g.w + min(0, dx)
            for y in steps:
                line = out[y, start:end]
                np.copyto(line, out[y - dy, start - dx : end - dx], where=line == bg)
        images.append(out)
    return images


def _visible(g, bg):
    return g.get(("rays", bg), lambda: _line_images(g, bg))


def _stroke(g, bg, pairs, mode):
    rays = _visible(g, bg)
    out = g.a.copy()
    used = np.zeros_like(out, bool)
    for left, right in pairs:
        a, b = rays[left], rays[right]
        if mode in (0, 1, 2, 3):
            hit = (a != bg) & (b != bg)
            if mode != 3:
                hit &= a == b
            value = a if mode in (0, 2) else 10
        else:
            hit = (a != bg) | (b != bg)
            value = np.where(a != bg, a, b) if mode != 5 else 10
        hit &= g.a == bg
        known = used & hit
        np.copyto(out, np.asarray(value, dtype=np.uint8), where=hit)
        if mode in (2, 6):
            out[known] = 10
        used |= hit
    return out


def _lines(s):
    if not s.same:
        return
    vertical, horizontal, d1, d2 = (0, 1), (2, 3), (4, 7), (5, 6)
    for _, role in s.backgrounds():
        bg = role(s.first)
        if not np.any((s.first.a == bg) & (s.out != bg)):
            continue
        for pair, name in [
            ((horizontal,), "по горизонтали"),
            ((vertical,), "по вертикали"),
            ((horizontal, vertical), "по строкам и столбцам"),
            ((vertical, horizontal), "по столбцам и строкам"),
            ((d1, d2), "по диагоналям"),
            ((horizontal, vertical, d1, d2), "во всех направлениях"),
        ]:
            for mode, label in enumerate(
                (
                    "Соединить одинаковые цвета",
                    "Закрасить просветы",
                    "Отметить пересечения",
                    "Соединить пары",
                    "Продлить линии",
                    "Отметить лучи",
                    "Продлить с отметкой пересечений",
                )
            ):
                if len(pair) == 1 and mode in (2, 6):
                    continue
                s.test(
                    "line",
                    label + " " + name,
                    lambda g, p=pair, m=mode, role=role: _stroke(g, role(g), p, m),
                    2.0 + 0.12 * len(pair),
                )
        for i, way in enumerate(
            (
                "вверх",
                "вниз",
                "влево",
                "вправо",
                "влево вверх",
                "вправо вверх",
                "влево вниз",
                "вправо вниз",
            )
        ):
            s.test(
                "line",
                "Продлить лучи " + way,
                lambda g, i=i, role=role: _visible(g, role(g))[i],
                2.15,
            )
        # Only a subset of colors can be projected along either grid axis.
        if len(s.first.colors) <= 5:
            for color in s.first.colors:
                if color == bg:
                    continue
                for axis in (0, 1):

                    def project(g, axis=axis, color=color, role=role):
                        mask = (g.a == color).any(axis=axis, keepdims=True)
                        return _marked(g, mask & (g.a == role(g)), color)

                    s.test("line", "Продлить выбранный цвет вдоль оси", project, 2.45)
        directions = {}
        for g, y in zip(s.observed, s.ys, strict=True):
            s.guard()
            for c in g.colors:
                if c == role(g):
                    continue
                coords = g.a == c
                changed = (y == c) & (g.a == role(g))
                if not changed.any():
                    continue
                supported = []
                for axis in (0, 1):
                    hits = coords.any(axis=axis, keepdims=True)
                    if np.all(~changed | hits):
                        supported.append(axis)
                if len(supported) == 1:
                    directions[c] = supported[0]
        if len(directions) > 1:
            for rev in (False, True):

                def extend(g, directions=directions, rev=rev, role=role):
                    out = g.a.copy()
                    for axis in (0, 1) if not rev else (1, 0):
                        for color, orientation in directions.items():
                            if axis != orientation:
                                continue
                            mask = (g.a == color).any(axis=axis, keepdims=True)
                            out[mask & (g.a == role(g))] = color
                    return out

                s.test(
                    "line",
                    "Продлить каждый цвет по своей оси",
                    extend,
                    2.9,
                    paint=False,
                )


def _boxes(g, bg, groups, kind):
    if groups == "color":
        values = [(color, _bounds(g.a == color)) for color in g.colors if color != bg]
    elif groups == "all":
        box = _bounds(g.a != bg)
        if box is None:
            return None
        values = [(next(c for c in g.freq if c != bg), box)]
    else:
        parts = g.parts(bg, groups == "diagonal")
        if len(parts) > 100:
            return None
        values = [(p.color, (p.top, p.left, p.bottom, p.right)) for p in parts]
    out = g.a.copy()
    for color, (top, left, bottom, right) in values:
        b = out[top:bottom, left:right]
        if kind == 0:
            b[:] = color
        elif kind == 1:
            b[b == bg] = 10
        elif kind == 2:
            b[0] = b[-1] = color
            b[:, 0] = b[:, -1] = color
        elif kind == 3:
            b[0, 0] = b[0, -1] = b[-1, 0] = b[-1, -1] = 10
        elif kind == 4:
            b[1:-1, 1:-1] = bg
        elif kind == 5:
            b[1:-1, 1:-1] = 10
        elif kind == 6:
            for y in (top - 1, bottom):
                for x in (left - 1, right):
                    if 0 <= y < g.h and 0 <= x < g.w:
                        out[y, x] = color
        elif kind == 7:
            if min(b.shape) < 3:
                continue
            b[1:-1, 1:-1] = 10 + (b.shape[0] % 2)
        else:
            if min(b.shape) < 3:
                continue
            b[1:-1, 1:-1] = 10 + min(5, b.shape[0] - 3)
    return out


def _areas(s):
    if not s.same:
        return
    changed = s.first.a != s.out
    for _, role in s.backgrounds():
        bg = role(s.first)
        for typ in ("color", "all", "normal", "diagonal"):
            for kind, desc in enumerate(
                (
                    "Заполнить рамки",
                    "Закрасить пробелы в рамках",
                    "Достроить контур",
                    "Отметить углы",
                    "Очистить внутренность",
                    "Закрасить внутренность",
                    "Отметить внешние углы",
                    "Залить по чётности размера",
                    "Залить по размеру",
                )
            ):
                s.test(
                    "box",
                    desc,
                    lambda g, k=kind, t=typ, role=role: _boxes(g, role(g), t, k),
                    2.2 + 0.12 * kind,
                )
        if not np.any((s.first.a == bg) & changed):
            continue
        for invert in (True, False):

            def fill(g, invert=invert, role=role):
                b = role(g)
                closed = g.get(("holes", b), lambda: _holes(g.a != b))
                return _marked(g, (g.a == b) & (~closed if invert else closed))

            s.test(
                "holes",
                "Закрасить внешнюю область" if invert else "Залить замкнутые области",
                fill,
                1.65,
            )
        for diag in (False, True):
            for mono in (False, True):

                def boxes(g, diag=diag, mono=mono, role=role):
                    parts = g.parts(role(g), diag, mono)
                    out = g.a.copy()
                    for obj in parts:
                        if min(obj.height, obj.width) >= 3:
                            out[obj.rect][_holes(obj.mask)] = obj.color
                    return out

                s.test("holes", "Залить фигуры цветом контура", boxes, 2.15)
        # Fill a connected space with a distinct seed inside it.
        for c in s.first.colors:
            if c == bg:
                continue

            def flood(g, c=c, role=role):
                b = role(g)
                region = (g.a == b) | (g.a == c)
                out = g.a.copy()
                for p in _pieces(region.astype(np.uint8), 0, False, True):
                    part = out[p.rect]
                    if np.any((part == c) & p.mask):
                        part[p.mask] = c
                return out

            s.test("holes", "Распространить цвет по свободной области", flood, 2.6)


def _offset(a, dy, dx, bg):
    h, w = a.shape
    out = np.full_like(a, bg)
    if abs(dy) >= h or abs(dx) >= w:
        return out
    t, b = max(dy, 0), min(h, h + dy)
    l, r = max(dx, 0), min(w, w + dx)
    out[t:b, l:r] = a[t - dy : b - dy, l - dx : r - dx]
    return out


def _motion(s):
    if not s.same:
        return
    for _, role in s.backgrounds():
        bg = role(s.first)
        x = s.first.a
        if np.count_nonzero(x != bg) != np.count_nonzero(s.out != bg):
            continue
        src = _bounds(x != bg)
        dst = _bounds(s.out != bg)
        if src is None or dst is None:
            continue
        dy, dx = dst[0] - src[0], dst[1] - src[1]
        if dy or dx:
            s.test(
                "motion",
                f"Сдвинуть рисунок на ({dy}, {dx})",
                lambda g, dy=dy, dx=dx, role=role: _offset(g.a, dy, dx, role(g)),
                1.4,
            )
            s.test(
                "motion",
                "Циклически сдвинуть рисунок",
                lambda g, dy=dy, dx=dx: np.roll(g.a, (dy, dx), axis=(0, 1)),
                2.0,
            )
        for axis in (0, 1):
            for end in (True, False):

                def settle(g, axis=axis, end=end, role=role):
                    a = g.a if axis else g.a.T
                    flag = a == role(g)
                    order = np.argsort(~flag if end else flag, axis=1, kind="stable")
                    result = np.take_along_axis(a, order, axis=1)
                    return result if axis else result.T

                way = (
                    ("вправо" if end else "влево")
                    if axis
                    else ("вниз" if end else "вверх")
                )
                s.test("motion", "Сдвинуть клетки " + way + " до упора", settle, 1.75)
                for keep in (True, False):

                    def stack(g, axis=axis, end=end, keep=keep, role=role):
                        a = g.a if axis else g.a.T
                        b = role(g)
                        moved = np.full_like(a, b)
                        for idx, row in enumerate(a):
                            pos = np.flatnonzero(row != b)
                            if not pos.size:
                                continue
                            if keep:
                                vals = row[pos[0] : pos[-1] + 1]
                            else:
                                vals = np.sort(row[pos])
                            start = len(row) - len(vals) if end else 0
                            moved[idx, start : start + len(vals)] = vals
                        return moved if axis else moved.T

                    s.test("motion", "Прижать полосы " + way, stack, 2.25)
        # Infer a per-color displacement if every occurrence agrees.
        offsets = {}
        for g, y in zip(s.observed, s.ys, strict=True):
            for c in g.colors:
                if c == role(g):
                    continue
                before = _bounds(g.a == c)
                after = _bounds(y == c)
                if after is None:
                    continue
                offsets[c] = (after[0] - before[0], after[1] - before[1])
        if any(y or x for y, x in offsets.values()):

            def shift(g, offsets=offsets, role=role):
                b = role(g)
                out = np.full_like(g.a, b)
                for color in g.colors:
                    if color == b:
                        continue
                    dy, dx = offsets.get(color, (0, 0))
                    moved = _offset(g.a == color, dy, dx, False)
                    if np.any((out != b) & moved):
                        return None
                    out[moved] = color
                return out

            s.test(
                "motion", "Передвинуть каждый цвет на свой шаг", shift, 2.3, paint=False
            )
        for anchor, desc in (
            (lambda g: g.freq[-1], "малой фигуры"),
            (lambda g: g.freq[1] if len(g.freq) > 1 else g.bg, "крупной фигуры"),
        ):
            for kind, label in enumerate(
                (
                    "Выровнять по вертикали",
                    "Выровнять по горизонтали",
                    "Совместить центры",
                    "Сдвинуть на один шаг",
                    "Придвинуть до касания",
                )
            ):

                def align(g, anchor=anchor, role=role, kind=kind):
                    mark = anchor(g)
                    bg = role(g)
                    if mark == bg:
                        return None
                    box = _bounds(g.a == mark)
                    cy = (box[0] + box[2] - 1) / 2
                    cx = (box[1] + box[3] - 1) / 2
                    out = np.where(g.a == mark, mark, bg).astype(np.uint8)
                    for p in g.parts(bg):
                        if p.color == mark:
                            continue
                        yr = cy - (p.top + p.bottom - 1) / 2
                        xr = cx - (p.left + p.right - 1) / 2
                        dy = 0 if kind == 1 else int(yr)
                        dx = 0 if kind == 0 else int(xr)
                        if kind == 3:
                            dy, dx = int(np.sign(yr)), int(np.sign(xr))
                        if kind == 4:
                            dy = (
                                box[0] - p.bottom
                                if p.bottom <= box[0]
                                else box[2] - p.top
                                if p.top >= box[2]
                                else 0
                            )
                            dx = (
                                box[1] - p.right
                                if p.right <= box[1]
                                else box[3] - p.left
                                if p.left >= box[3]
                                else 0
                            )
                        if (
                            p.top + dy < 0
                            or p.left + dx < 0
                            or p.bottom + dy > g.h
                            or p.right + dx > g.w
                        ):
                            return None
                        out[p.top + dy : p.bottom + dy, p.left + dx : p.right + dx][
                            p.mask
                        ] = p.color
                    return out

                s.test("motion", label + " относительно " + desc, align, 2.9)


def _periodic(a, missing, diagonal=False):
    """Fit the shortest consistent periodic stencil to known cells only."""
    mask = a != missing
    if not mask.any() or mask.all():
        return None
    h, w = a.shape
    rows, cols = np.indices(a.shape)

    def complete(code, size):
        observed = code[mask]
        table = np.full(size, -1, np.int16)
        table[observed] = a[mask]
        if (table < 0).any() or np.any(table[observed] != a[mask]):
            return None
        return table[code].astype(np.uint8)

    if diagonal:
        for period in range(2, max(h, w) + 1):
            for x in (1, -1):
                b = complete((rows + x * cols) % period, period)
                if b is not None:
                    return b
        return None

    def shifts(b):
        sizes = [len(b)]
        for k in range(1, len(b)):
            x, y = b[k:], b[:-k]
            if not np.any((x != y) & (x != missing) & (y != missing)):
                sizes.append(k)
        return sizes

    ny, nx = shifts(a), shifts(a.T)
    n = int(mask.sum())
    for size, dy, dx in sorted((r * c, r, c) for r in ny for c in nx if r * c <= n):
        out = complete((rows % dy) * dx + (cols % dx), size)
        if out is not None:
            return out
    return None


def _repair(s):
    # Try both complete restoration and returning the missing rectangle alone.
    for _, role in s.backgrounds(all_colors=True):
        bg = role(s.first)
        bounds = _bounds(s.first.a == bg)
        if bounds is None:
            continue
        top, left, bottom, right = bounds
        if s.same:
            if np.any((s.first.a != bg) & (s.first.a != s.out)):
                continue
        elif (bottom - top, right - left) != s.out.shape:
            continue

        def restore(g, mode, role=role):
            b = role(g)
            a = g.a
            if mode >= 11:
                result = _periodic(a, b, mode == 12)
            else:
                if mode < 8:
                    codes = (mode,)
                else:
                    codes = ((4, 6, 2), (1, 2, 3), (4, 6, 1, 2, 3, 5, 7))[mode - 8]
                result = a.copy()
                for code in codes:
                    other = _d4(a, code)
                    if other.shape != a.shape:
                        return None
                    np.copyto(result, other, where=(result == b) & (other != b))
            if result is None:
                return None
            if s.same:
                return result
            box = _bounds(a == b)
            if box is None:
                return None
            return result[_rect(box)]

        for mode in range(1, 13):
            family = "period" if mode >= 11 else "symmetry"
            action = (
                "Продолжить повторяющийся узор"
                if mode >= 11
                else "Восстановить симметрию"
            )
            if not s.same:
                action += " и вырезать пропуск"
            s.test(
                family,
                action,
                lambda g, m=mode, fn=restore: fn(g, m),
                1.9 + 0.07 * mode,
                paint=False,
            )
    if s.same:
        return
    # A symmetric object may be represented by just one of its quadrants.
    for _, role in s.backgrounds():
        for corner in range(4):

            def quadrant(g, role=role, corner=corner):
                box = _bounds(g.a != role(g))
                if box is None:
                    return None
                a = g.a[_rect(box)]
                h, w = a.shape
                y, y2 = (h // 2, h) if corner & 2 else (0, (h + 1) // 2)
                x, x2 = (w // 2, w) if corner & 1 else (0, (w + 1) // 2)
                return a[y:y2, x:x2]

            s.orientations("crop", "Вырезать четверть фигуры", quadrant, 2.6)


def _numbers(g, bg):
    colors = [i for i in g.freq if i != bg]
    ink = g.a != bg
    return (
        int(ink.sum()),
        len(colors),
        len(g.parts(bg, False, False)),
        len(g.parts(bg, True, False)),
        len(g.parts(bg, False, True)),
        len(g.parts(bg, True, True)),
        int(g.counts[bg]),
        int(g.counts[colors[0]]) if colors else 0,
        int(g.counts[colors[-1]]) if colors else 0,
        int(ink.any(axis=0).sum()),
        int(ink.any(axis=1).sum()),
        int(_holes(ink).sum()),
        int(np.max(ink.sum(axis=0))),
        int(np.max(ink.sum(axis=1))),
    )


def _statistics(s):
    if s.same:
        return
    oh, ow = s.out.shape
    for label, role in s.backgrounds():
        if min(oh, ow) == 1:
            for k, name in enumerate(
                (
                    "по строкам",
                    "по столбцам",
                    "по номерам",
                    "по убыванию частоты",
                    "по возрастанию частоты",
                    "без повторов",
                    "по размеру групп",
                )
            ):

                def collect(g, k=k, role=role):
                    b = role(g)
                    a = g.a.T if k == 1 else g.a
                    entries = a[a != b]
                    if k == 2:
                        entries = np.sort(entries)
                    elif k in (3, 4):
                        entries = np.array(
                            [i for i in g.freq[:: 1 if k == 3 else -1] if i != b],
                            np.uint8,
                        )
                    elif k == 5:
                        entries = np.array(list(dict.fromkeys(entries)), np.uint8)
                    elif k == 6:
                        colors = [i for i in g.freq if i != b]
                        entries = np.repeat(
                            colors, [g.counts[i] for i in colors]
                        ).astype(np.uint8)
                    return entries.reshape(1, -1) if oh == 1 else entries.reshape(-1, 1)

                s.test("count", "Собрать цвета " + name, collect, 2.0 + 0.1 * k)
        if (oh, ow) == (1, 1):
            for rare in (False, True):

                def single(g, rare=rare, role=role):
                    colors = [i for i in g.freq if i != role(g)]
                    if not colors:
                        return None
                    return np.array([[colors[-1 if rare else 0]]], np.uint8)

                s.test(
                    "count",
                    "Выбрать редкий цвет" if rare else "Выбрать частый цвет",
                    single,
                    1.1,
                )

            def with_hole(g, role=role):
                for p in g.parts(role(g)):
                    if _holes(p.mask).any():
                        return np.array([[p.color]], np.uint8)
                return None

            s.test("count", "Выбрать цвет замкнутой рамки", with_hole, 2.3)
        if max(oh, ow) > 15:
            continue

        def measure(g, role=role):
            b = role(g)
            return g.get(("measures", b), lambda: _numbers(g, b))

        for i, what in enumerate(
            (
                "заполненные клетки",
                "разные цвета",
                "связные области",
                "группы с касанием",
                "одноцветные группы",
                "одноцветные фигуры",
                "пустые клетки",
                "самый частый цвет",
                "самый редкий цвет",
                "занятые столбцы",
                "занятые строки",
                "клетки внутри",
                "наибольшую высоту",
                "наибольшую ширину",
            )
        ):
            n = measure(s.first)[i]
            if n <= 0:
                continue
            if min(oh, ow) == 1 and n == max(oh, ow):

                def strip(g, i=i, measure=measure, role=role):
                    b = role(g)
                    colors = [c for c in g.freq if c != b]
                    count = measure(g)[i]
                    if not 1 <= count <= MAX_SIDE or not colors:
                        return None
                    return np.full(
                        (1, count) if oh == 1 else (count, 1), colors[0], np.uint8
                    )

                s.test("count", "Посчитать " + what + " и собрать полосу", strip, 2.0)
            if (oh, ow) == (1, 1) and n <= 15:

                def scalar(g, i=i, measure=measure):
                    value = measure(g)[i]
                    if value > 15:
                        return None
                    return np.array([[value]], np.uint8)

                s.test(
                    "count", "Определить цвет по количеству", scalar, 3.4, strict=True
                )
            if not s.fixed or n > oh * ow:
                continue
            for order in (0, 1, 2, 3):

                def sequence(g, i=i, order=order, measure=measure):
                    count = measure(g)[i]
                    if count > oh * ow:
                        return None
                    index = np.arange(oh * ow).reshape(oh, ow)
                    if order == 1:
                        index = np.arange(oh * ow).reshape(ow, oh).T
                    elif order == 2:
                        index[1::2] = index[1::2, ::-1]
                    elif order == 3:
                        line = np.zeros((oh, ow), bool)
                        idx = np.arange(min(count, oh, ow))
                        line[idx, idx] = True
                        return line
                    return index < count

                s.test(
                    "count",
                    "Посчитать " + what + " и заполнить клетки",
                    sequence,
                    2.7,
                    strict=True,
                )
        # Color histograms, in screen order or sorted by height.
        for order in (0, 1, 2):
            for vertical in (True, False):

                def bars(g, role=role, order=order, vertical=vertical):
                    b = role(g)
                    seq = (
                        g.freq
                        if order == 0
                        else g.colors
                        if order == 1
                        else tuple(dict.fromkeys(g.a.ravel()))
                    )
                    ink = [int(c) for c in seq if c != b]
                    if not ink:
                        return None
                    count = max(int(g.counts[c]) for c in ink)
                    if count > MAX_SIDE:
                        return None
                    out = np.full((count, len(ink)), b, np.uint8)
                    for j, c in enumerate(ink):
                        out[count - g.counts[c] :, j] = c
                    return out if vertical else out.T

                s.orientations(
                    "count", "Построить полосы по количеству клеток", bars, 2.7
                )


def _period_cut(s):
    if s.same:
        return

    def tile(g):
        h = next((i for i in range(1, g.h) if np.array_equal(g.a[i:], g.a[:-i])), g.h)
        w = next(
            (i for i in range(1, g.w) if np.array_equal(g.a[:, i:], g.a[:, :-i])), g.w
        )
        return g.a[:h, :w]

    s.orientations("period", "Найти минимальный фрагмент узора", tile, 2.0)
    if s.fixed:
        h, w = s.out.shape
        for k in range(4):

            def window(g, k=k):
                t = tile(g)
                y, x = t.shape
                if (y, x) == g.a.shape:
                    return None
                row = np.arange(h) + (g.h if k & 1 else 0)
                col = np.arange(w) + (g.w if k & 2 else 0)
                return t[np.ix_(row % y, col % x)]

            s.test("period", "Продолжить повторяющийся фрагмент", window, 2.8)


def _neighbors(g, bg):
    a = g.a
    padded = np.pad(a, 1, constant_values=bg)
    adjacent = np.stack(
        [padded[1 + y : 1 + y + g.h, 1 + x : 1 + x + g.w] for y, x in EIGHT]
    )
    occupied = (adjacent != bg).astype(np.int32)
    same = (adjacent == a).astype(np.int32)
    ink = (a != bg).astype(np.int32)
    center = a.astype(np.int32)
    near = occupied[:4].sum(axis=0)
    diag = occupied[4:].sum(axis=0)
    code = (
        occupied * np.array([1 << i for i in range(8)], np.int32)[:, None, None]
    ).sum(axis=0)
    neighbor_color = (adjacent * (adjacent != bg)).max(axis=0).astype(np.int32)
    ys, xs = np.indices(a.shape)
    corner = ((ys == 0) | (ys == g.h - 1)).astype(int) + ((xs == 0) | (xs == g.w - 1))
    return {
        "числу соседей": near * 2 + ink,
        "всем соседям": (near + diag) * 2 + ink,
        "соседям того же цвета": same[:4].sum(axis=0) * 2 + ink,
        "соседним цветам": center * 10 + near,
        "окружению": (near * 5 + diag) * 2 + ink,
        "границе": corner * 10 + center,
        "шаблону креста": (code % 16) * 2 + ink,
        "шаблону диагоналей": (code // 16) * 2 + ink,
        "расположению соседей": code * 2 + ink,
        "направлению и цвету": (code % 16) * 100 + neighbor_color * 10 + center,
        "диагоналям и цвету": (code // 16) * 100 + neighbor_color * 10 + center,
        "рядам и столбцам": (ink.sum(axis=0)[None, :] * 31 + ink.sum(axis=1)[:, None])
        * 2
        + ink,
        "соседним заполненным линиям": (
            ink.any(axis=0)[None, :] * 2 + ink.any(axis=1)[:, None]
        )
        * 10
        + center,
    }


def _lookup(s, name, arrays, cost, *, keep=False):
    s.guard()
    # Learn a small, deterministic local rewrite table. Avoid memorizing a
    # cell-by-cell list when neighborhoods have little observed repetition.
    values = np.concatenate([a.ravel() for a in arrays[:-1]])
    labels = np.concatenate([y.ravel() for y in s.ys]).astype(np.int16)
    if keep:
        original = np.concatenate([g.a.ravel() for g in s.observed])
        labels[original == labels] = 10
    query = arrays[-1]
    table = np.full(int(max(values.max(), query.max())) + 1, -1, np.int16)
    table[values] = labels
    if np.any(table[values] != labels):
        return
    used = np.count_nonzero(table >= 0)
    if used > max(5, 0.45 * len(values)):
        return
    predicted = table[query]
    missing = np.count_nonzero(predicted < 0)
    if missing > 0.25 * query.size:
        return
    learned = {id(g): a for g, a in zip(s.views, arrays, strict=True)}

    def apply(g):
        b = table[learned[id(g)]]
        return np.where((b < 0) | (b == 10), g.a, b).astype(np.uint8)

    s.test(
        "local",
        "Изменить клетки по " + name,
        apply,
        cost + 0.05 * used + 2 * missing / query.size,
        paint=False,
    )


def _local(s):
    if not s.same:
        return
    for _, role in s.backgrounds():
        values = []
        for g in s.views:
            s.guard()
            values.append(_neighbors(g, role(g)))
        for i, name in enumerate(values[0]):
            arrays = [d[name] for d in values]
            _lookup(s, name, arrays, 2.7 + i * 0.08)
            if i in (0, 1, 4, 6, 7, 8):
                _lookup(s, name, arrays, 2.8 + i * 0.08, keep=True)
        s.guard()
    indices = [np.indices(g.a.shape) for g in s.views]
    for mod in (2, 3, 4, 5):
        for idx, name in enumerate(
            (
                "чередованию строк",
                "чередованию столбцов",
                "наклонным полосам",
                "обратным полосам",
            )
        ):
            entries = []
            for (y, x), g in zip(indices, s.views, strict=True):
                axis = (y, x, y + x, y - x)[idx]
                entries.append((axis % mod) * 10 + g.a)
            _lookup(s, name, entries, 2.75 + 0.15 * mod)


def _invariant(s):
    if len(s.ys) > 1 and all(np.array_equal(a, s.out) for a in s.ys[1:]):
        s.test(
            "constant",
            "Воспроизвести одинаковый образец",
            lambda g: s.out,
            6.0,
            paint=False,
        )


def _self_stamp(a, bg, selector, invert):
    mask = a != selector if invert else a == selector
    if max(a.shape) > 5:
        return None
    blocks = np.where(mask[:, :, None, None], a[None, None, :, :], bg)
    h, w = a.shape
    return blocks.transpose(0, 2, 1, 3).reshape(h * h, w * w).astype(np.uint8)


def _block_program(s):
    """Induce a different transformation for each block of an expanded grid."""
    h, w = s.first.a.shape
    oh, ow = s.out.shape
    rows, ry = divmod(oh, h)
    cols, rx = divmod(ow, w)
    if rx or ry or not 1 < rows * cols <= 16:
        return
    if any(
        y.shape != (g.h * rows, g.w * cols)
        for g, y in zip(s.observed, s.ys, strict=True)
    ):
        return
    codes = []
    for i in range(rows):
        for j in range(cols):
            choices = []
            for code in range(10):
                success = True
                for g, y in zip(s.observed, s.ys, strict=True):
                    part = y[g.h * i : g.h * (i + 1), g.w * j : g.w * (j + 1)]
                    if code == 8:
                        matches = not part.any()
                    elif code == 9:
                        matches = np.all(part == g.bg)
                    else:
                        matches = np.array_equal(_d4(g.a, code), part)
                    if not matches:
                        success = False
                        break
                if success:
                    choices.append(code)
            if not choices:
                return
            codes.append(choices[0])

    def apply(g):
        if g.h * rows > 30 or g.w * cols > 30:
            return None
        out = np.zeros((g.h * rows, g.w * cols), np.uint8)
        for i, code in enumerate(codes):
            y, x = divmod(i, cols)
            if code == 8:
                continue
            part = np.full_like(g.a, g.bg) if code == 9 else _d4(g.a, code)
            if part.shape != g.a.shape:
                return None
            out[g.h * y : g.h * (y + 1), g.w * x : g.w * (x + 1)] = part
        return out

    s.test(
        "compose",
        "Собрать мозаику из поворотов и отражений",
        apply,
        2 + 0.2 * len(codes),
        paint=False,
    )


def _expand_extra(s):
    h, w = s.first.a.shape
    oh, ow = s.out.shape
    if not s.same and min(oh - h, ow - w) >= 0:
        _block_program(s)
        if (h * h, w * w) == (oh, ow):
            for _, role in s.backgrounds(all_colors=True):
                for invert in (True, False):
                    s.test(
                        "stamp",
                        "Разместить копии на клетках выбранного цвета",
                        lambda g, r=role, k=invert: _self_stamp(g.a, 0, r(g), k),
                        2.35,
                    )
        for code in (2, 4, 6):
            if oh % h or ow % w:
                continue
            ny, nx = oh // h, ow // w
            for kind in (5, 6):
                s.test(
                    "tile",
                    "Развернуть зеркальную мозаику",
                    lambda g, c=code, fy=ny, fx=nx, k=kind: _expand(
                        _d4(g.a, c), fy, fx, k
                    ),
                    2.4,
                )
        for axis in (0, 1):
            if s.out.shape[1 - axis] != s.first.a.shape[1 - axis]:
                continue
            m = s.first.a.shape[axis]
            if m <= 1:
                continue
            steps, rest = divmod(s.out.shape[axis] - 1, m - 1)
            if not rest and 2 <= steps <= 8:

                def wave(g, axis=axis, steps=steps):
                    a = g.a.T if axis else g.a
                    pieces = [a]
                    for i in range(1, steps):
                        pieces.append(a[-2::-1] if i % 2 else a[1:])
                    out = np.vstack(pieces)
                    return out.T if axis else out

                s.test("tile", "Повторить отражения с общим краем", wave, 2.2)
        if oh == 2 * h and ow == 2 * w:
            for dy, dx in EIGHT:

                def diagonal(g, dy=dy, dx=dx):
                    if max(g.h, g.w) > 15:
                        return None
                    out = np.zeros((2 * g.h, 2 * g.w), np.uint8)
                    for r, c in zip(*np.nonzero(g.a), strict=True):
                        color = g.a[r, c]
                        while 0 <= r < len(out) and 0 <= c < out.shape[1]:
                            out[r, c] = color
                            r, c = r + dy, c + dx
                    return out

                s.test("line", "Удвоить поле и продлить лучи", diagonal, 2.65)
        # Varying-size matrices of complete copies, controlled by a count.
        for i in (0, 1, 2, 6):

            def repeat(g, i=i):
                count = _numbers(g, 0)[i]
                if count < 1 or count * max(g.h, g.w) > MAX_SIDE:
                    return None
                out = np.zeros((g.h * count, g.w * count), np.uint8)
                n = min(count**2, int(np.count_nonzero(g.a)))
                for k in range(n):
                    r, c = divmod(k, count)
                    out[r * g.h : r * g.h + g.h, c * g.w : c * g.w + g.w] = g.a
                return out

            s.test("tile", "Выложить копии по числу клеток", repeat, 3.2)
    if s.same and h <= 25 and w <= 25:
        for _, role in s.backgrounds():

            def fill(g, role=role):
                b = role(g)
                bb = _bounds(g.a != b)
                if bb is None:
                    return None
                a = g.a[_rect(bb)]
                return _self_stamp(a, b, b, True)

            s.test("stamp", "Обрезать фон и повторить фигуру по её маске", fill, 2.5)


def _shapes_extra(s):
    if s.same:
        return
    h, w = s.out.shape
    for _, role in s.backgrounds():

        def trimmed(g, role=role):
            box = _bounds(g.a != role(g))
            if box is None:
                return None
            a = g.a[_rect(box)]
            x = a[np.r_[True, (a[1:] != a[:-1]).any(axis=1)]]
            return x[:, np.r_[True, (x[:, 1:] != x[:, :-1]).any(axis=0)]]

        s.orientations("compose", "Обрезать фон и сжать полосы", trimmed, 2.5)
        for mode in (0, 1, 2):

            def colorful(g, mode=mode, role=role):
                b = role(g)
                parts = g.parts(b, True, False)
                if not parts:
                    return None
                chosen = max(parts, key=lambda p: (p.colors, p.area))
                cropped = chosen.crop.copy()
                if mode == 0:
                    cropped[chosen.mask] = _mode(chosen.crop[chosen.mask])
                elif mode == 1:
                    colors = sorted(
                        set(chosen.crop[chosen.mask]), key=lambda c: g.counts[c]
                    )
                    if not colors:
                        return None
                    cropped[chosen.mask] = int(colors[0])
                else:
                    cropped[~chosen.mask] = b
                return cropped

            s.test("objects", "Выделить разноцветную фигуру", colorful, 2.6)
        if not s.fixed:
            continue
        if h * w <= 120:
            for compact in (False, True):

                def pack(g, role=role, compact=compact):
                    b = role(g)
                    parts = g.parts(b, compact, False)
                    if not 2 <= len(parts) <= 6 or sum(p.area for p in parts) != h * w:
                        return None
                    if any(p.height > h or p.width > w for p in parts):
                        return None
                    out = np.full((h, w), b, np.uint8)
                    parts = sorted(parts, key=lambda p: -p.area)
                    visits = 0

                    # Pass the recursive function explicitly. Closing over itself
                    # would keep the crop, masks and partial board until a GC.
                    def place(index, descend):
                        nonlocal visits
                        if index == len(parts):
                            return True
                        p = parts[index]
                        for y in range(h - p.height + 1):
                            for x in range(w - p.width + 1):
                                visits += 1
                                if visits > 256:
                                    return False
                                piece = out[y : y + p.height, x : x + p.width]
                                if np.any(piece[p.mask] != b):
                                    continue
                                piece[p.mask] = p.crop[p.mask]
                                if descend(index + 1, descend):
                                    return True
                                piece[p.mask] = b
                        return False

                    return out if place(0, place) else None

                s.orientations(
                    "compose", "Собрать прямоугольник без зазоров", pack, 3.0
                )
    # A single shape can act as a mask on a separate color.
    for label, role in s.backgrounds(all_colors=True):
        for diff in (False, True):

            def cut(g, role=role, diff=diff):
                c = role(g)
                bb = _bounds(g.a == c)
                if bb is None:
                    return None
                patch = g.a[_rect(bb)]
                if diff:
                    return np.where(patch == c, 0, patch)
                return patch == c

            s.test("crop", "Вырезать силуэт (" + label + ")", cut, 2.75)


def _self_copy(s):
    if not s.same:
        return
    for _, role in s.backgrounds():
        # Copy a dense template around isolated markers of one color.
        for diag in (True, False):
            for kind in range(4):

                def stamp(g, role=role, diag=diag, kind=kind):
                    bg = role(g)
                    objects = g.parts(bg, diag, False)
                    if not objects:
                        return None
                    p = max(objects, key=lambda a: a.area)
                    if p.area <= 1 or len(objects) > 128:
                        return None
                    out = g.a.copy()
                    for seed in objects:
                        if seed.area != 1:
                            continue
                        start = seed.top - p.height // 2
                        left = seed.left - p.width // 2
                        for j, k in zip(*np.nonzero(p.mask), strict=True):
                            y, x = start + j, left + k
                            if 0 <= y < g.h and 0 <= x < g.w:
                                if kind == 1 and (y, x) == (seed.top, seed.left):
                                    continue
                                out[y, x] = (
                                    seed.color
                                    if kind == 2
                                    or (
                                        kind == 3
                                        and p.crop[j, k]
                                        == p.crop[p.height // 2, p.width // 2]
                                    )
                                    else p.crop[j, k]
                                )
                    return out

                s.test(
                    "stamp",
                    "Скопировать образец на одиночные метки",
                    stamp,
                    2.6 + 0.1 * kind,
                )
        for direction in (0, 1):

            def transfer(g, role=role, direction=direction):
                b = role(g)
                foreground = [c for c in g.freq if c != b]
                if len(foreground) != 2:
                    return None
                marker, shape = foreground[:: 1 if direction else -1]
                return np.where(g.a == shape, marker, b).astype(np.uint8)

            s.test(
                "palette",
                "Заменить цвет фигуры цветом метки",
                transfer,
                1.95,
                paint=False,
            )
        # Crop and replicate a pattern at the nearest copies of an anchor pixel.
        for diag in (False, True):

            def patch(g, role=role, diag=diag):
                bg = role(g)
                objects = g.parts(bg, diag, False)
                if len(objects) > 128:
                    return None
                out = g.a.copy()
                for marker in objects:
                    if marker.area != 1:
                        continue
                    templates = [
                        p
                        for p in objects
                        if p.area > 1 and np.count_nonzero(p.crop == marker.color) == 1
                    ]
                    if not templates:
                        return None
                    p = max(templates, key=lambda q: q.area)
                    y, x = np.argwhere(p.crop == marker.color)[0]
                    for j, k in zip(*np.nonzero(p.mask), strict=True):
                        dy, dx = marker.top + j - y, marker.left + k - x
                        if 0 <= dy < g.h and 0 <= dx < g.w:
                            out[dy, dx] = p.crop[j, k]
                return out

            s.test("stamp", "Повторить образец вокруг опорной клетки", patch, 2.8)
        for code in range(1, 8):

            def mirror(g, code=code, role=role):
                bg = role(g)
                bb = _bounds(g.a != bg)
                if bb is None:
                    return None
                out = g.a.copy()
                b = out[_rect(bb)]
                other = _d4(b, code).copy()
                if b.shape != other.shape:
                    return None
                b[(b == bg) & (other != bg)] = 10
                return out

            s.test(
                "symmetry",
                "Дорисовать недостающую часть в границах фигуры",
                mirror,
                2.75,
            )


def _stripes(s):
    if not s.same:
        return
    for _, role in s.backgrounds():
        if not np.any((s.first.a == role(s.first)) & (s.first.a != s.out)):
            continue
        for axis in (0, 1, 2):
            for style in (0, 1, 2):

                def repeat(g, role=role, axis=axis, style=style):
                    b = role(g)
                    out = g.a.copy()
                    for k in (0, 1) if axis == 2 else (axis,):
                        src = g.a if k == 0 else g.a.T
                        dst = out if k == 0 else out.T
                        for row, target in zip(src, dst, strict=True):
                            seen = np.flatnonzero(row != b)
                            if len(seen) == 0:
                                continue
                            if style == 2:
                                start = int(seen[0])
                                base = np.array([row[start], 10], np.uint8)
                                target[start:] = np.resize(base, len(row) - start)
                                continue
                            if len(seen) < 2:
                                continue
                            first, last = seen[0], seen[-1]
                            base = row[first : last + 1]
                            if style == 1:
                                size = next(
                                    (
                                        n
                                        for n in range(1, len(base))
                                        if np.array_equal(base[n:], base[:-n])
                                    ),
                                    len(base),
                                )
                                base = base[:size]
                            target[:] = base[(np.arange(len(row)) - first) % len(base)]
                    return out

                s.test(
                    "period",
                    "Продолжить цветной фрагмент вдоль полос",
                    repeat,
                    2.55 + 0.2 * style,
                )
        for axis in (0, 1):

            def connect(g, role=role, axis=axis):
                bg = role(g)
                a = g.a.T if axis else g.a
                out = a.copy()
                rows = np.flatnonzero((a != bg).any(axis=1))
                for j, y in enumerate(rows):
                    seen = np.flatnonzero(a[y] != bg)
                    start = int(seen[-1])
                    length = len(rows) - j
                    corner = a.shape[1] - length
                    if start > corner:
                        return None
                    out[y, start : corner + 1] = a[y, start]
                    out[y:, corner] = a[y, start]
                return out.T if axis else out

            s.test("line", "Вести метки к краю с поворотом", connect, 3.15)
        for kind, desc in enumerate(("рамку", "внутреннюю область", "внешнюю рамку")):

            def complete(g, role=role, kind=kind):
                b = role(g)
                out = g.a.copy()
                for c in g.colors:
                    if c == b:
                        continue
                    top, left, bottom, right = _bounds(g.a == c)
                    if kind == 2:
                        top -= 1
                        left -= 1
                        bottom += 1
                        right += 1
                        if top < 0 or left < 0 or bottom > g.h or right > g.w:
                            return None
                    rect = out[top:bottom, left:right]
                    if kind == 1:
                        rect[1:-1, 1:-1] = 10
                    else:
                        for edge in (rect[0], rect[-1], rect[:, 0], rect[:, -1]):
                            edge[edge == b] = 10
                return out

            s.test("box", "Дорисовать " + desc, complete, 2.4)


def _component_rules(s):
    if not s.same:
        return
    for _, role in s.backgrounds():
        b = role(s.first)
        if np.array_equal(s.first.a == b, s.out == b):
            for diag in (False, True):
                for i, label in enumerate(
                    (
                        "площади",
                        "высоте",
                        "ширине",
                        "положению сверху",
                        "положению слева",
                    )
                ):

                    def order(g, role=role, i=i, diag=diag):
                        pieces = g.parts(role(g), diag, True)
                        if not 2 <= len(pieces) <= 15:
                            return None
                        sizes = [
                            (p.area, p.height, p.width, p.top, p.left)[i]
                            for p in pieces
                        ]
                        ranks = {n: j for j, n in enumerate(sorted(set(sizes)), 1)}
                        out = np.zeros_like(g.a)
                        for p, n in zip(pieces, sizes, strict=True):
                            out[p.rect][p.mask] = ranks[n]
                        return out

                    s.test(
                        "objects",
                        "Упорядочить по " + label + " и присвоить цвета",
                        order,
                        2.3 + 0.08 * i,
                        strict=True,
                    )

                def copy(g, role=role, diag=diag):
                    parts = g.parts(role(g), diag, False)
                    if not 2 <= len(parts) <= 48:
                        return None
                    templates = {}
                    for p in parts:
                        if p.colors > 1:
                            templates[p.mask.shape, p.mask.tobytes()] = p
                    if not templates:
                        return None
                    out = g.a.copy()
                    for p in parts:
                        q = templates.get((p.mask.shape, p.mask.tobytes()))
                        if q is not None and p.colors == 1:
                            out[p.rect][p.mask] = q.crop[p.mask]
                    return out

                s.test("objects", "Перенести раскраску на одинаковые фигуры", copy, 2.4)
        if not np.any((s.first.a == b) & (s.out != b)):
            continue
        # Grow colored seeds until they hit a wall.
        for wall in s.first.colors:
            if wall == b:
                continue
            for diag in (False, True):

                def flood(g, role=role, wall=wall, diag=diag):
                    bg = role(g)
                    if wall not in g.colors or bg == wall:
                        return None
                    out = g.a.copy()
                    for p in g.parts(wall, diag, False):
                        inside = p.crop[p.mask]
                        seeds = inside[inside != bg]
                        if seeds.size and np.all(seeds == seeds[0]):
                            out[p.rect][p.mask] = seeds[0]
                    return out

                s.test(
                    "holes",
                    "Заполнить области от меток до стенок",
                    flood,
                    2.6 + 0.2 * diag,
                )
        for axis in (0, 1):
            for direction in (1, -1):

                def turn(g, role=role, axis=axis, direction=direction):
                    bg = role(g)
                    source = (g.a.T if axis else g.a)[:, ::direction]
                    out = source.copy()
                    points = np.argwhere(source != bg)
                    for y, x in points:
                        out[y, x:] = source[y, x]
                        out[y:, -1] = source[y, x]
                    return out[:, ::direction].T if axis else out[:, ::direction]

                s.test("line", "Провести лучи и повернуть на краю", turn, 2.7)


def _paths(s):
    if not s.same:
        return
    # Constant and nearly empty canvases also carry information in their size.
    if len(s.first.colors) > 2 or min(s.first.a.shape) < 2:
        return

    def spiral(g):
        a = np.zeros_like(g.a)
        y = x = 0
        dy, dx = 0, 1

        def valid(y, x):
            return 0 <= y < g.h and 0 <= x < g.w

        while True:
            a[y, x] = 1
            for _ in range(2):
                if (
                    valid(y + dy, x + dx)
                    and not a[y + dy, x + dx]
                    and (
                        not valid(y + 2 * dy, x + 2 * dx)
                        or not a[y + 2 * dy, x + 2 * dx]
                    )
                ):
                    y, x = y + dy, x + dx
                    break
                dy, dx = dx, -dy
            else:
                break
        return a

    s.orientations("line", "Проложить спираль от края", spiral, 3.4)
    for axis in (0, 1):

        def reflect(g, axis=axis):
            a = g.a.T if axis else g.a
            h, w = a.shape
            if w < 2 or np.count_nonzero(a != g.bg) != 1:
                return None
            r, c = np.argwhere(a != g.bg)[0]
            cols = (np.arange(h) - r + c) % (2 * w - 2)
            out = np.zeros_like(a)
            out[np.arange(h), np.minimum(cols, 2 * w - 2 - cols)] = 1
            return out.T if axis else out

        s.test("line", "Отразить диагональный луч между краями", reflect, 2.85)


def _pixel_predicates(g, bg, palette):
    """Reuse the same immutable predicate matrix in tree and sparse search."""
    return g.get(
        ("predicates", bg, tuple(palette)), lambda: _make_predicates(g, bg, palette)
    )


def _make_predicates(g, bg, palette):
    a = g.a
    ink = a != bg
    rows, cols = np.indices(a.shape)
    facts = [ink, *[a == c for c in palette]]
    for axis, indices, size in ((1, rows, g.h), (0, cols, g.w)):
        count = ink.sum(axis=axis, keepdims=True)
        facts.extend(
            [
                indices % 2 == 0,
                count > 0,
                count > 1,
                count > 2,
                indices == 0,
                indices == size - 1,
                2 * indices == size - 1,
            ]
        )
    facts.extend([(rows + cols) % 2 == 0, rows == cols, rows + cols == g.h - 1])
    for c in palette:
        shape = a == c
        facts.extend([shape.any(axis=i, keepdims=True) for i in (0, 1)])
    padded = np.pad(a, 1, constant_values=bg)
    adjacent = np.stack(
        [padded[1 + y : 1 + y + g.h, 1 + x : 1 + x + g.w] for y, x in EIGHT]
    )
    occupied = adjacent != bg
    rays = _visible(g, bg)
    for i, neighbor in enumerate(adjacent):
        facts.extend([neighbor != bg, neighbor == a, rays[i] != bg])
        if i < 4:
            facts.extend([neighbor == c for c in palette])
            facts.extend([rays[i] == c for c in palette])
    for near in (occupied[:4], occupied[4:], occupied, adjacent[:4] == a):
        count = near.sum(axis=0)
        facts.extend(count > n for n in range(len(near)))
    for u, v in ((0, 1), (2, 3), (4, 7), (5, 6)):
        facts.extend([rays[u] == rays[v], occupied[u] & occupied[v]])
    return np.array(
        [np.broadcast_to(fact, a.shape).ravel() for fact in facts], dtype=bool
    )


def _splits(t):
    return 0 if isinstance(t, int) else 1 + _splits(t[1]) + _splits(t[2])


def _select_leaf(t, facts):
    if isinstance(t, int):
        return t
    return np.where(facts[t[0]], _select_leaf(t[2], facts), _select_leaf(t[1], facts))


def _induce_tree(s):
    # Restrict learned classifiers to small exact trees with branches independently
    # supported by at least two demonstrations. No query color is a training label.
    if not s.same or s.found or len(s.ys) < 2 or sum(y.size for y in s.ys) > 6500:
        return
    palette = sorted({c for g in s.observed for c in g.colors})
    origin = np.concatenate([np.full(y.size, i, np.uint8) for i, y in enumerate(s.ys)])
    original = np.concatenate([g.a.ravel() for g in s.observed])
    target = np.concatenate([y.ravel() for y in s.ys])
    for _, role in s.backgrounds():
        features = {}
        for g in s.views:
            s.guard()
            features[id(g)] = _pixel_predicates(g, role(g), palette)
        inputs = np.concatenate([features[id(g)] for g in s.observed], axis=1)
        for keep in (True, False):
            actions = np.where(original == target, 10, target) if keep else target
            onehot = np.eye(11, dtype=np.float32)[actions]

            # Avoid a self-referential closure keeping the search and earlier
            # masks alive across requests until the cyclic collector runs.
            def fit(
                descend, indices, depth, actions=actions, inputs=inputs, onehot=onehot
            ):
                s.guard()
                if len(indices) < 2 or origin[indices[0]] == origin[indices[-1]]:
                    return None
                labels = actions[indices]
                if np.all(labels == labels[0]):
                    return int(labels[0])
                if depth >= 4:
                    return None
                matrix = np.ascontiguousarray(inputs[:, indices], np.float32)
                values = onehot[indices]
                positives = matrix @ values
                negatives = values.sum(0) - positives

                def separation(counts):
                    n = counts.sum(axis=1)
                    return np.where(
                        n >= 2, (counts**2).sum(axis=1) / np.maximum(n, 1), -1e6
                    )

                scores = separation(positives) + separation(negatives)
                # Exclude inadmissible predicates before maximizing the split.
                # A rare color from just one example can otherwise win and
                # hide a general rule with evidence from several examples.
                starts = np.r_[0, np.flatnonzero(np.diff(origin[indices])) + 1]
                sizes = np.diff(np.r_[starts, len(indices)])
                counts = np.add.reduceat(matrix, starts, axis=1)
                scores[
                    ((counts > 0).sum(axis=1) < 2) | ((counts < sizes).sum(axis=1) < 2)
                ] = -1.0
                choice = int(scores.argmax())
                if scores[choice] < 0:
                    return None
                took = inputs[choice, indices]
                left = descend(descend, indices[~took], depth + 1)
                if left is None:
                    return None
                right = descend(descend, indices[took], depth + 1)
                if right is None:
                    return None
                return (choice, left, right)

            tree = fit(fit, np.arange(len(actions)), 0)
            if not isinstance(tree, tuple):
                continue
            n = _splits(tree)
            if n > 6:
                continue

            def apply(g, tree=tree, features=features):
                action = _select_leaf(tree, features[id(g)]).reshape(g.a.shape)
                return np.where(action == 10, g.a, action).astype(np.uint8)

            s.test(
                "local",
                f"Выбрать цвет по дереву условий ({n})",
                apply,
                4.0 + 0.25 * n,
                paint=False,
            )


_BASE_GROUPS = (
    _palette,
    _geometry,
    _panels,
    _crop,
    _shrink,
    _repair,
    _period_cut,
    _local,
    _lines,
    _motion,
    _cells,
    _objects,
    _areas,
    _statistics,
    _invariant,
    _expand_extra,
    _shapes_extra,
    _self_copy,
    _stripes,
    _component_rules,
    _paths,
    _induce_tree,
)


def _extended(search):
    # Preserve the original ranking and cost when the first pass was sufficient.
    if not search.found:
        from .arc_rules import extend

        search.secondary = True
        extend(search)


_GROUPS = (*_BASE_GROUPS, _extended)


def _relationship(x, y):
    """Observable statistics of one proposed input/output relationship."""
    a = x.a
    cy = _counts(y) > 0
    cx = x.counts > 0
    same = y.shape == a.shape
    return np.array(
        [
            same,
            y.shape == a.shape[::-1],
            y.shape[0] / (a.shape[0] + y.shape[0]),
            y.shape[1] / (a.shape[1] + y.shape[1]),
            y.size / (a.size + y.size),
            cy.sum() / 10,
            (cy & ~cx).sum() / 10,
            (cx & ~cy).sum() / 10,
            np.array_equal(cx, cy),
            float(np.count_nonzero(y) / y.size),
            float(np.mean(y != a)) if same else 1.0,
            float(np.mean((y != 0) != (a != 0))) if same else 1.0,
            _mode(y) == x.bg,
            bool(np.all(y == y[::-1])),
            bool(np.all(y == y[:, ::-1])),
            bool(np.array_equal(y, y.T)),
        ],
        np.float32,
    )


N_FEATURES = 2 * len(FAMILIES) + 16 * 2 + 15
HIDDEN = 24


def _features(s, hypotheses):
    if not hypotheses:
        return np.empty((0, N_FEATURES), np.float32)
    contexts = np.stack(
        [_relationship(g, y) for g, y in zip(s.observed, s.ys, strict=True)]
    )
    lo, hi = contexts.min(axis=0), contexts.max(axis=0)
    seen_in = {i for g in s.observed for i in g.colors}
    seen_out = {i for y in s.ys for i in np.flatnonzero(_counts(y))}
    rows = []
    for hyp in hypotheses:
        primary = np.zeros(len(FAMILIES), np.float32)
        support = np.zeros(len(FAMILIES), np.float32)
        primary[FAMILY_INDEX[hyp.family]] = 1
        for fam in hyp.support:
            support[FAMILY_INDEX[fam]] = 1
        rel = _relationship(s.query, hyp.output)
        deviation = np.maximum(0, np.maximum(lo - rel, rel - hi))
        new_colors = set(np.flatnonzero(_counts(hyp.output))) - seen_out
        novel = len(new_colors - set(s.query.colors))
        mismatch = s.fixed and hyp.output.shape != s.out.shape
        unseen_in = len(set(s.query.colors) - seen_in)
        support_weight = math.log1p(len(hyp.support))
        votes = math.log1p(hyp.variants)
        hyp.heuristic = (
            1.6
            - 0.45 * hyp.cost
            + 0.36 * support_weight
            + 0.09 * votes
            - 0.38 * hyp.unseen
            - 0.65 * mismatch
            - 0.4 * novel
            - 0.13 * float(deviation.sum())
        )
        scalar = np.array(
            [
                min(1, len(s.ys) / 5),
                s.same,
                s.fixed,
                mismatch,
                min(hyp.cost, 8) / 8,
                hyp.changed / 10,
                hyp.unseen / 10,
                unseen_in / 10,
                len(new_colors) / 10,
                novel / 10,
                min(votes / 6, 1),
                min(support_weight / 3, 1),
                min(math.log1p(len(hypotheses)) / 4, 1),
                min(float(np.mean([y.size for y in s.ys])) / 400, 1),
                min(s.query.a.size / 400, 1),
            ],
            np.float32,
        )
        rows.append(np.concatenate((primary, support, rel, deviation, scalar)))
    return np.stack(rows)


_SHAPES = {"w1": (N_FEATURES, HIDDEN), "b1": (HIDDEN,), "w2": (HIDDEN,), "b2": (1,)}


def _load_ranker(models):
    if models is None:
        return None
    path = Path(models) / MODEL
    try:
        if not path.is_file() or path.stat().st_size > 64 * 1024:
            return None
        # The exporter writes five uncompressed .npy records. Read fixed shapes
        # from bounded buffers instead of allocating from unchecked array headers.
        shapes = {"version": (), **_SHAPES}
        parameters = {}
        with zipfile.ZipFile(path) as archive:
            if len(archive.infolist()) != len(shapes):
                return None
            for key, expected in shapes.items():
                entry = archive.getinfo(key + ".npy")
                if entry.compress_type != zipfile.ZIP_STORED or entry.file_size > 16384:
                    return None
                buf = io.BytesIO(archive.read(entry))
                if np.lib.format.read_magic(buf) != (1, 0):
                    return None
                shape, fortran, dtype = np.lib.format.read_array_header_1_0(buf)
                if (
                    shape != expected
                    or fortran
                    or dtype != np.dtype("<i4" if key == "version" else "<f4")
                ):
                    return None
                a = np.frombuffer(buf.read(), dtype=dtype).reshape(expected)
                if key != "version":
                    parameters[key] = a
                elif int(a.item()) != VERSION:
                    return None
        if any(
            x.shape != _SHAPES[k] or not np.isfinite(x).all() or np.max(abs(x)) > 100
            for k, x in parameters.items()
        ):
            return None
        return parameters
    except (
        OSError,
        ValueError,
        TypeError,
        KeyError,
        EOFError,
        OverflowError,
        RuntimeError,
        zipfile.BadZipFile,
        SyntaxError,
    ):
        return None


def _logits(parameters, x):
    hidden = np.tanh(x @ parameters["w1"] + parameters["b1"])
    return hidden @ parameters["w2"] + parameters["b2"]


def _rank(s, hypotheses, model):
    rows = _features(s, hypotheses)
    if not len(hypotheses):
        return []
    neural = _logits(model, rows) if model is not None else np.zeros(len(rows))
    for hyp, value in zip(hypotheses, neural, strict=True):
        extra = float(np.clip(value, -5.0, 5.0))
        hyp.score = hyp.heuristic + 0.65 * extra
    hypotheses.sort(key=lambda h: h.score, reverse=True)
    votes = np.array([h.score for h in hypotheses], np.float64)
    support = np.exp(votes - votes.max())
    support /= support.sum()
    evidence = 0.78 if len(s.ys) == 1 else min(1.0, 0.88 + 0.035 * len(s.ys))
    for hyp, portion in zip(hypotheses, support, strict=True):
        estimate = 1 / (1 + math.exp(-hyp.score))
        hyp.confidence = round(
            float(min(0.99, evidence * (0.70 * estimate + 0.30 * portion))), 3
        )
    return hypotheses


class Solver:
    """Fit bounded programs to demonstrations, then return distinct exact candidates."""

    def __init__(self, models=None, *, learned=True):
        from .arc_route import Route

        self.model = _load_ranker(models) if learned else None
        self.route = Route.read(models) if learned else None

    def solve(self, train, input, budget_ms=750, limit=3, cancel=lambda: False):
        """Input is a grid. Do not pass the hidden reference answer to this method."""
        start = time.perf_counter()
        result = {
            "ok": True,
            "status": "unknown",
            "hypotheses": [],
            "checked": 0,
            "complete": False,
            "ranker": self.model is not None,
            "matched": 0,
            "total": 0,
            "rule": "",
            "confidence": 0.0,
            "output": None,
        }

        def finish():
            result["elapsed_ms"] = round(1000 * (time.perf_counter() - start), 3)
            return result

        try:
            if not callable(cancel) or type(limit) is not int or not 1 <= limit <= 5:
                raise ValueError
            if type(budget_ms) not in (int, float) or not 0 < budget_ms <= 10_000:
                raise ValueError
            xs, ys, query = _validated(train, input)
        except (TypeError, ValueError, OverflowError):
            result.update(
                ok=False,
                status="error",
                message="Проверь примеры, размеры и цвета сеток.",
            )
            return finish()
        result["total"] = len(xs)
        search = _Search(xs, ys, query, start + budget_ms / 1000, cancel)
        candidates = search.run(flow=True, route=self.route)
        result.update(
            checked=search.checked, complete=search.complete, fourth=search.fourth
        )
        if search.cancelled or cancel():
            result.update(status="cancelled", complete=False)
            return finish()
        for hyp in _rank(search, candidates, self.model)[:limit]:
            result["hypotheses"].append(
                {
                    "output": hyp.output.tolist(),
                    "rule": hyp.rule,
                    "confidence": hyp.confidence,
                    "matched": len(xs),
                    "total": len(xs),
                    "family": hyp.family,
                    "variants": hyp.variants,
                    "families": len(hyp.support),
                }
            )
        if result["hypotheses"]:
            result.update(result["hypotheses"][0])
            result["status"] = "solved"
        return finish()
