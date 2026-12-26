"""Second-pass induction for grids where the compact grammar abstained.

Every hypothesis is passed to the same full-demonstration verifier as in arc.
No task IDs, corpus, reference answers or persistent state are available here.
"""

from __future__ import annotations

from collections import Counter
from itertools import pairwise

import numpy as np

from .arc import (
    EIGHT,
    MAX_SIDE,
    _bounds,
    _counts,
    _d4,
    _mode,
    _pieces,
    _rect,
    _runs,
)


def _trim(a, bg):
    bounds = _bounds(a != bg)
    return None if bounds is None else a[_rect(bounds)]


def _resize(a, ny, nx):
    if (
        a is None
        or min(ny, nx) < 1
        or a.shape[0] * ny > MAX_SIDE
        or a.shape[1] * nx > MAX_SIDE
    ):
        return None
    return a.repeat(ny, 0).repeat(nx, 1)


def _summary(g, bg):
    """Scalar, geometric and connected-component counts used as parameters."""
    colors = [c for c in g.freq if c != bg]
    parts = g.parts(bg, False, False)
    return (
        len(colors),
        int(g.a.size - g.counts[bg]),
        len(parts),
        len(g.parts(bg, True, False)),
        len(g.parts(bg, False, True)),
        len(g.parts(bg, True, True)),
        int(g.counts[bg]),
        max((p.area for p in parts), default=0),
        int(g.counts[colors[0]]) if colors else 0,
        int(g.counts[colors[-1]]) if colors else 0,
        max(g.a.shape),
        min(g.a.shape),
        len(g.colors),
    )


def _tally(s):
    if s.same:
        return
    for _, role in s.backgrounds():

        def features(g, role=role):
            bg = role(g)
            return g.get(("summary", bg), lambda: _summary(g, bg))

        for k, n in enumerate(features(s.first)):
            if n < 1 or n > MAX_SIDE:
                continue
            if (n * s.first.h, n * s.first.w) == s.out.shape:

                def scale(g, k=k, features=features):
                    factor = features(g)[k]
                    return _resize(g.a, factor, factor)

                s.test(
                    "scale",
                    "Выбрать масштаб по количеству элементов",
                    scale,
                    2.6 + 0.04 * k,
                )
            if (n, n) == s.out.shape:
                for sign in (1, -1):

                    def diagonal(g, k=k, sign=sign, features=features, role=role):
                        count = features(g)[k]
                        if not 1 <= count <= MAX_SIDE:
                            return None
                        bg = role(g)
                        colors = [c for c in g.freq if c != bg]
                        if not colors:
                            return None
                        board = np.full((count, count), bg, np.uint8)
                        np.fill_diagonal(board, colors[0])
                        return board[:, ::sign]

                    s.test(
                        "count",
                        "Построить диагональ по числу элементов",
                        diagonal,
                        2.7 + 0.04 * k,
                    )

        # Count components satisfying equality constraints, with a stable color
        # selector, then render a counter in a fixed rectangle.
        if s.fixed and s.out.size <= 64 and len(s.ys) >= 2:
            h, w = s.out.shape
            y, x = np.indices((h, w))
            index = np.arange(h * w).reshape(h, w)
            snakes = index.copy()
            snakes[1::2] = snakes[1::2, ::-1]
            checker = np.where(
                (x + y) % 2 == 0,
                np.cumsum(((x + y) % 2 == 0).ravel()).reshape(h, w) - 1,
                h * w,
            )
            orderings = (index, snakes, checker)
            for diag in (False, True):
                for color in (None, *s.first.colors):
                    if color == role(s.first):
                        continue
                    parts = s.first.parts(role(s.first), diag)
                    allowed = [p for p in parts if color is None or p.color == color]
                    if not allowed:
                        continue
                    for size in (None, *sorted({p.area for p in allowed})[:6]):
                        count = sum(size is None or p.area == size for p in allowed)
                        for order in orderings:
                            if (
                                not 1 <= count <= h * w
                                or np.count_nonzero(order < count) != count
                            ):
                                continue
                            ink = s.out[order < count]
                            if ink.min() != ink.max():
                                continue

                            def meter(
                                g,
                                role=role,
                                color=color,
                                diag=diag,
                                size=size,
                                order=order,
                            ):
                                n = sum(
                                    (color is None or p.color == color)
                                    and (size is None or p.area == size)
                                    for p in g.parts(role(g), diag)
                                )
                                if np.count_nonzero(order < n) != n:
                                    return None
                                return order < n

                            s.test(
                                "count",
                                "Посчитать фигуры и отметить клетки по порядку",
                                meter,
                                3.1
                                + 0.18 * diag
                                + 0.18 * (color is not None)
                                + 0.12 * (size is not None),
                                strict=True,
                            )

        for diag in (False, True):
            for attribute in ("area", "height", "width"):
                for axis in (0, 1):

                    def bars(g, role=role, diag=diag, attribute=attribute, axis=axis):
                        parts = g.parts(role(g), diag)
                        if not parts:
                            return None
                        n = max(getattr(p, attribute) for p in parts)
                        if not 1 <= n <= MAX_SIDE:
                            return None
                        chosen = [p for p in parts if getattr(p, attribute) == n]
                        if len(chosen) > MAX_SIDE:
                            return None
                        ordered = sorted(
                            chosen, key=lambda p: p.top if axis else p.left
                        )
                        a = np.array([p.color for p in ordered], np.uint8)
                        return np.tile(a, (n, 1)).T if axis else np.tile(a, (n, 1))

                    s.test(
                        "count", "Расположить крупнейшие фигуры по порядку", bars, 3.0
                    )

        if s.fixed and s.out.size <= 64:
            for order in (0, 1):
                for snake in (True, False):

                    def sequence(g, role=role, order=order, snake=snake):
                        bg = role(g)
                        a = g.a.T if order else g.a
                        cells = a[a != bg]
                        if len(cells) > s.out.size:
                            return None
                        board = np.full_like(s.out, bg)
                        board.flat[: len(cells)] = cells
                        if snake:
                            board[1::2] = board[1::2, ::-1]
                        return board

                    s.test(
                        "count",
                        "Перенести цвета по порядку в новую сетку",
                        sequence,
                        2.8,
                    )

    if min(s.out.shape) == 1:

        def stripe(g):
            # Dominant direction of separation of color centroids.
            if len(g.colors) < 2:
                return None
            centers = np.array([np.argwhere(g.a == c).mean(0) for c in g.colors])
            axis = int(np.ptp(centers, axis=0).argmax())
            order = np.argsort(centers[:, axis], kind="stable")
            colors = np.asarray(g.colors, np.uint8)[order]
            return colors[None, :] if axis else colors[:, None]

        s.test("count", "Сжать цветные полосы в один ряд", stripe, 2.65)


def _patches(a, ny, nx):
    h, w = a.shape
    if h % ny or w % nx:
        return None
    return a.reshape(ny, h // ny, nx, w // nx).transpose(0, 2, 1, 3)


def _panels(s):
    """Select a panel by intrinsic structure, or superimpose corresponding cells."""
    if s.same:
        return
    h, w = s.out.shape
    ny, nx = s.first.h // h, s.first.w // w
    if ny * nx < 2 or ny * nx > 25:
        return
    source = _patches(s.first.a, ny, nx)
    if source is None or source.shape[-2:] != (h, w):
        return

    def panels(g):
        return _patches(g.a, ny, nx)

    for code in (1, 2, 4, 5, 6, 7):
        for want in (True, False):

            def exceptional(g, code=code, want=want):
                pieces = panels(g)
                if pieces is None:
                    return None
                found = [
                    a
                    for line in pieces
                    for a in line
                    if np.array_equal(a, _d4(a, code)) == want
                ]
                return found[0] if len(found) == 1 else None

            s.test("panel", "Выбрать фрагмент по симметрии", exceptional, 2.85)
    for _, role in s.backgrounds():
        for reverse in (False, True):

            def overlap(g, role=role, reverse=reverse):
                bg = role(g)
                pieces = panels(g)
                if pieces is None:
                    return None
                blocks = pieces.reshape(ny * nx, *pieces.shape[2:])
                if reverse:
                    blocks = blocks[::-1]
                board = np.full_like(blocks[0], bg)
                for part in blocks:
                    take = (board == bg) & (part != bg)
                    board[take] = part[take]
                return board

            s.test("panel", "Совместить рисунки по порядку", overlap, 2.65)


def _fragments(g, bg):
    groups = []
    for c in g.colors:
        if c != bg:
            bounds = _bounds(g.a == c)
            crop = g.a[_rect(bounds)]
            groups.append(np.where(crop == c, c, bg).astype(np.uint8))
    return groups


def _centered(parts, bg):
    if not parts:
        return None
    h, w = np.max([p.shape for p in parts], axis=0)
    board = np.full((h, w), bg, np.uint8)
    for part in sorted(parts, key=lambda p: -p.size):
        y, x = (h - part.shape[0]) // 2, (w - part.shape[1]) // 2
        region = board[y : y + part.shape[0], x : x + part.shape[1]]
        mask = part != bg
        region[mask] = part[mask]
    return board


def _compose(s):
    if s.same:
        return
    h, w = s.out.shape
    for _, role in s.backgrounds():
        for groups in (True, False):

            def overlay(g, role=role, groups=groups):
                bg = role(g)
                if groups:
                    pieces = _fragments(g, bg)
                else:
                    parts = g.parts(bg, False, False)
                    if not 1 <= len(parts) <= 12:
                        return None
                    pieces = [
                        np.where(p.mask, p.crop, bg).astype(np.uint8) for p in parts
                    ]
                return _centered(pieces, bg)

            s.test("compose", "Совместить центры цветных фрагментов", overlay, 2.7)

        def clip(g, role=role):
            return _trim(g.a, role(g))

        piece = clip(s.first)
        if piece is not None:
            for code in (0, 5):
                a = _d4(piece, code)
                ny, ry = divmod(h, a.shape[0])
                nx, rx = divmod(w, a.shape[1])
                if not ry and not rx and ny * nx > 1:

                    def enlarge(g, code=code, ny=ny, nx=nx, clip=clip):
                        image = clip(g)
                        if image is not None:
                            return _resize(_d4(image, code), ny, nx)
                        return None

                    s.test(
                        "compose",
                        "Обрезать фон и увеличить рисунок",
                        enlarge,
                        2.7 + 0.2 * bool(code),
                    )

            def swap(g, clip=clip, role=role):
                a = clip(g)
                if a is None:
                    return None
                colors = [c for c in g.colors if c != role(g)]
                if len(colors) != 2:
                    return None
                l, r = colors
                return np.where(a == l, r, np.where(a == r, l, a)).astype(np.uint8)

            s.test("compose", "Обрезать поля и обменять два цвета", swap, 2.7)

        if s.fixed and h * w > 1:

            def joint(g, role=role):
                if g.h < h or g.w < w:
                    return None
                bg = role(g)
                a = g.a
                regions = [
                    u[:, v]
                    for u in (a[:h], a[-h:])
                    for v in (slice(None, w), slice(-w, None))
                ]
                return _centered(regions, bg)

            s.test("compose", "Наложить угловые фрагменты", joint, 3.2)

        # Split the board into a palette and a stencil. The template may
        # occupy either side, independent of background and color numbering.
        for axis in (None, 0, 1):
            for reverse in (False, True, None):

                def product(g, role=role, axis=axis, reverse=reverse):
                    if axis is None:
                        axis = g.h > g.w
                    a = g.a.T if axis else g.a
                    if a.shape[1] % 2:
                        return None
                    bg = role(g)
                    x, y = np.hsplit(a, 2)
                    if reverse or (
                        reverse is None
                        and np.count_nonzero(_counts(x)) < np.count_nonzero(_counts(y))
                    ):
                        x, y = y, x
                    if x.shape[0] ** 2 > MAX_SIDE or x.shape[1] ** 2 > MAX_SIDE:
                        return None
                    mask = y != bg
                    out = np.where(
                        mask[None, :, None, :], x[:, None, :, None], bg
                    ).reshape(x.shape[0] ** 2, x.shape[1] ** 2)
                    return out.T if axis else out

                s.test("stamp", "Раскрасить трафарет по второй половине", product, 2.9)

    for _, role in s.backgrounds(True):
        for py, px in ((-1, -1), (1, 1), (1, 0), (0, 1), (-1, 0), (0, -1)):

            def crop(g, role=role, py=py, px=px):
                bb = _bounds(g.a == role(g))
                if bb is None:
                    return None
                y, x, v, u = bb
                y, x, v, u = y - py, x - px, v + py, u + px
                if not 0 <= y < v <= g.h or not 0 <= x < u <= g.w:
                    return None
                return g.a[y:v, x:u]

            image = crop(s.first)
            if image is not None and sorted(image.shape) == sorted(s.out.shape):
                s.orientations("crop", "Вырезать фрагмент по рамке", crop, 2.85)


def _changes(s, role):
    return all(
        np.all(g.a[g.a != y] == role(g)) for g, y in zip(s.observed, s.ys, strict=True)
    )


def _elbow(g, bg, reverse):
    points = np.argwhere(g.a != bg)
    if len(points) != 2:
        return None
    points = sorted(points, key=lambda p: g.a[tuple(p)], reverse=reverse)
    (y, x), (v, u) = points
    a = g.a.copy()
    a[min(y, v) : max(y, v) + 1, x] = 10
    a[v, min(x, u) : max(x, u) + 1] = 10
    a[y, x], a[v, u] = g.a[y, x], g.a[v, u]
    return a


def _segment(g, bg, axis, mode):
    a = g.a.T if axis else g.a
    out = a.copy()
    h, w = a.shape
    for i in range(h):
        occupied = np.flatnonzero(a[i] != bg).tolist()
        for j, k in pairwise(occupied):
            if k <= j + 1:
                continue
            left, right = a[i, j], a[i, k]
            if mode == 0:
                if left == right:
                    continue
                loc = np.arange(j + 1, k) * 2
                out[i, j + 1 : k] = np.where(
                    loc < j + k, left, np.where(loc > j + k, right, 10)
                )
            elif mode == 2 and left != right:
                if g.counts[left] < g.counts[right]:
                    out[i, j + 1 : k] = left
                elif g.counts[left] > g.counts[right]:
                    out[i, j + 1 : k] = right
            elif mode == 3:
                if left != right:
                    continue
                if j > 0 and k + 1 < w and a[i, j - 1] == left == a[i, k + 1]:
                    out[i, j + 1 : k] = 10
            elif mode == 4:
                if left != right:
                    continue
                for r in (i - 1, i + 1):
                    if 0 <= r < h and a[r, j] == left == a[r, k]:
                        out[i, j + 1 : k] = 10
    return out.T if axis else out


def _boxes(g, bg, kind, diagonal=False):
    data = g.parts(bg, diagonal)
    if not data or len(data) > 64:
        return None
    out = g.a.copy()
    for p in data:
        y, x, v, u = p.top, p.left, p.bottom, p.right
        if kind == 0 and (p.area < 2 or p.area != p.box):
            continue
        if kind == 1 and p.area != 2:
            continue
        if kind == 2 and (p.area < 2 or not p.mask[0, 0]):
            continue
        if kind <= 2:
            out[max(0, y - 1) : min(v + 1, g.h), max(0, x - 1) : min(u + 1, g.w)] = 10
        elif kind == 3:
            if p.height < 3 or p.width < 3 or p.height % 2 != 1 or p.width % 2 != 1:
                continue
            out[(y + v) // 2, :] = 10
            out[:, (x + u) // 2] = 10
        elif kind == 4:
            if p.height < 3 or p.width < 3:
                continue
            out[y + 1 : v - 1, x + 1 : u - 1] = 10
            for i in range(y + 1, v - 1):
                if g.a[i, x] == bg:
                    out[i, : x + 1] = 10
                if g.a[i, u - 1] == bg:
                    out[i, u - 1 :] = 10
            for j in range(x + 1, u - 1):
                if g.a[y, j] == bg:
                    out[: y + 1, j] = 10
                if g.a[v - 1, j] == bg:
                    out[v - 1 :, j] = 10
        elif kind == 5:
            out[y:v, x:u] = 10
        elif kind == 6:
            out[y + 1 : v - 1, x + 1 : u - 1] = 10
    return np.where(g.a == bg, out, g.a)


def _relation(g, bg, kind):
    bounds = _bounds(g.a != bg)
    if bounds is None:
        return None
    y, x, v, u = bounds
    a = g.a.copy()
    if kind == 0:
        if (v - y) % 2 == 0 or (u - x) % 2 == 0:
            return None
        i, j = (y + v) // 2, (x + u) // 2
        a[max(0, i - 1) : i + 2, j] = 10
        a[i, max(0, j - 1) : j + 2] = 10
    elif kind == 1:
        a[y + 1 : v - 1, x + 1 : u - 1] = 10
    elif kind == 2:
        a[y:v, x] = a[y:v, u - 1] = 10
        a[y, x:u] = a[v - 1, x:u] = 10
    elif kind == 3:
        if min(v - y, u - x) < 3:
            return None
        a[y + 1 : v - 1, x + 1] = a[y + 1 : v - 1, u - 2] = 10
        a[y + 1, x + 1 : u - 1] = a[v - 2, x + 1 : u - 1] = 10
    elif kind == 4:
        a[(y + v) // 2, :] = 10
        a[:, (x + u) // 2] = 10
    return np.where(g.a == bg, a, g.a)


def _gaps(g, bg, axis, kind):
    parts = g.parts(bg, False)
    if len(parts) < 2 or len(parts) > 24:
        return None
    out = g.a.copy()
    for p in parts:
        for q in parts:
            if p is q:
                continue
            if axis:
                y, v = p.bottom, q.top
                x, u = max(p.left, q.left), min(p.right, q.right)
            else:
                x, u = p.right, q.left
                y, v = max(p.top, q.top), min(p.bottom, q.bottom)
            if v <= y or u <= x:
                continue
            if kind == 0 and p.color != q.color:
                continue
            if kind == 1 and p.color == q.color:
                continue
            if kind == 2:
                if axis:
                    x += 1
                    u -= 1
                else:
                    y += 1
                    v -= 1
            if kind == 3:
                if p.color == q.color:
                    continue
                if axis:
                    y, v = min(p.top, q.top), max(p.bottom, q.bottom)
                else:
                    x, u = min(p.left, q.left), max(p.right, q.right)
            out[y:v, x:u] = 10
    return np.where(g.a == bg, out, g.a)


def _closed(s):
    if not s.same:
        return
    for _, role in s.backgrounds():
        if not _changes(s, role):
            continue
        count = int(s.first.a.size - s.first.counts[role(s.first)])
        if count == 2:
            for reverse in (True, False):
                s.test(
                    "line",
                    "Соединить две точки с одним поворотом",
                    lambda g, r=role, k=reverse: _elbow(g, r(g), k),
                    2.4,
                )
        for axis in (0, 1):
            for kind in (0, 2, 3, 4):
                s.test(
                    "line",
                    "Заполнить просвет между соседними цветами",
                    lambda g, r=role, a=axis, k=kind: _segment(g, r(g), a, k),
                    2.8,
                )
            for kind in range(4):
                s.test(
                    "box",
                    "Соединить проекции фигур",
                    lambda g, r=role, a=axis, k=kind: _gaps(g, r(g), a, k),
                    2.95,
                )
        for kind in range(7):
            for diagonal in (False, True):
                s.test(
                    "box",
                    "Дорисовать границы отдельных фигур",
                    lambda g, r=role, k=kind, d=diagonal: _boxes(g, r(g), k, d),
                    3.15,
                )
        for kind in range(5):
            if kind == 3 and min(s.first.a.shape) < 3:
                continue
            s.test(
                "box",
                "Использовать центр или края общей рамки",
                lambda g, r=role, k=kind: _relation(g, r(g), k),
                2.85,
            )


def _rays(g, bg, axis, choice):
    """Use colors on opposite sides of a barrier to select inward/outward rays."""
    a = g.a.T if axis else g.a
    bars = np.flatnonzero(np.all(a == a[:, :1], 1) & (a[:, 0] != bg))
    if len(bars) != 1:
        return None
    pivot = bars[0]
    out = a.copy()
    for y, x in zip(*np.nonzero(a != bg), strict=True):
        if y == pivot:
            continue
        color = a[y, x]
        drive = choice(color)
        if drive < 0:
            continue
        i = pivot if drive else 0 if y < pivot else len(a) - 1
        out[min(y, i) : max(y, i) + 1, x] = color
    answer = np.where(a == bg, out, a)
    return answer.T if axis else answer


def _barrier(s):
    if not s.same:
        return
    for _, role in s.backgrounds():
        if not _changes(s, role):
            continue
        for axis in (0, 1):
            colors = set(s.first.colors) - {role(s.first)}
            if len(colors) > 5:
                continue
            a = s.first.a.T if axis else s.first.a
            bars = np.flatnonzero(np.all(a == a[:, :1], 1) & (a[:, 0] != role(s.first)))
            if len(bars) != 1:
                continue
            colors.discard(int(a[bars[0], 0]))
            for c in (*sorted(colors), None):
                for invert in (False, True):
                    s.test(
                        "line",
                        "Направить лучи к перегородке или от неё",
                        lambda g, r=role, a=axis, c=c, i=invert: _rays(
                            g, r(g), a, lambda v: (v == c) != i
                        ),
                        2.95,
                    )


def _stripes(s):
    if not s.same:
        return
    for axis in (0, 1):

        def denoise(g, axis=axis):
            a = g.a.T if axis else g.a
            modes = np.array([_mode(row) for row in a], np.uint8)
            result = np.broadcast_to(modes[:, None], a.shape)
            return result.T if axis else result

        s.test("line", "Восстановить полосы по преобладающим цветам", denoise, 2.25)
        for _, role in s.backgrounds():
            for flip in (False, True):

                def transfer(g, role=role, axis=axis, flip=flip):
                    a = g.a.T if axis else g.a
                    colors = a[:, -1 if flip else 0]
                    if not np.any(colors != role(g)):
                        return None
                    out = np.where(a == role(g), a, colors[:, None])
                    return out.T if axis else out

                s.test("line", "Взять цвет каждой полосы с края", transfer, 2.7)

            def repeat(g, role=role, axis=axis):
                a = g.a.T if axis else g.a
                bg = role(g)
                out = a.copy()
                n = 0
                for i, line in enumerate(a):
                    pos = np.flatnonzero(line != bg)
                    if not len(pos):
                        continue
                    if pos[0] != 0:
                        return None
                    width = int(pos[-1]) + 1
                    if width == a.shape[1]:
                        continue
                    out[i] = np.resize(line[:width], a.shape[1])
                    n += 1
                if not n:
                    return None
                return out.T if axis else out

            s.test("period", "Продолжить неполные строки повторением", repeat, 2.9)

            def scatter(g, role=role, axis=axis):
                a = g.a.T if axis else g.a
                if len(a) < 3 or not np.all(a[2:] == role(g)):
                    return None
                out = a.copy()
                out[2:] = np.resize(a[0], len(a) - 2)[:, None]
                return out.T if axis else out

            s.test("period", "Заменить пустые строки очередными цветами", scatter, 3.05)

    def rings(g):
        a = g.a
        seq = list(dict.fromkeys(a.ravel()))
        if len(seq) < 2:
            return None
        table = np.arange(10, dtype=np.uint8)
        table[seq] = seq[::-1]
        return table[a]

    s.test("palette", "Обратить порядок появления цветов", rings, 2.55)

    def weave(g):
        rows, cols = np.indices(g.a.shape)
        return np.where((rows + cols) % 2 == 0, g.a[0, 0], g.a[-1, -1])

    s.test("period", "Сплести цвета противоположных углов", weave, 2.5)


def _crosswalk(s):
    """Infer a small symbol map only when repeated observations constrain it."""
    if not s.fixed or s.out.size > 25 or len(s.observed) < 4:
        return
    for _, role in s.backgrounds():
        for mode in range(4):

            def key(g, role=role, mode=mode):
                colors = tuple(c for c in g.colors if c != role(g))
                return (
                    colors,
                    len(g.colors),
                    g.freq[-1],
                    int(np.count_nonzero(g.a != role(g))),
                )[mode]

            mapping = {}
            counts = Counter()
            valid = True
            for g, y in zip(s.observed, s.ys, strict=True):
                marker = key(g)
                if marker in mapping and not np.array_equal(mapping[marker], y):
                    valid = False
                    break
                mapping[marker] = y
                counts[marker] += 1
            if not valid or not 2 <= len(mapping) <= 4 or max(counts.values()) < 2:
                continue

            def lookup(g, mapping=mapping, key=key):
                return mapping.get(key(g))

            s.test(
                "local",
                "Применить повторяющийся символ по палитре",
                lookup,
                4.0,
                paint=False,
            )


def _pool(g, bg, action, mode):
    a = action(g, bg, 0, mode)
    b = action(g, bg, 1, mode)
    if a is None or b is None:
        return None
    x = (a != g.a) & (b != g.a)
    if np.any(a[x] != b[x]):
        return None
    return np.where(a != g.a, a, b)


def _translate_stripes(g, bg, axis):
    a = g.a.T if axis else g.a
    complete = np.flatnonzero(np.all(a != bg, axis=1))
    if len(complete) != 1:
        return None
    example = a[complete[0]]
    used = set(example)
    board = a.copy()
    for i, line in enumerate(a):
        present = line != bg
        if not present.any():
            continue
        table = dict(zip(example[present], line[present], strict=True))
        if set(table) != used:
            return None
        board[i] = [table[c] for c in example]
        if not np.array_equal(board[i, present], line[present]):
            return None
    return board.T if axis else board


def _axis_transfer(s):
    if not s.same:
        return

    def best(g):
        options = []
        for axis in (0, 1):
            a = g.a.T if axis else g.a
            rows = np.array([_mode(row) for row in a], np.uint8)
            out = np.broadcast_to(rows[:, None], a.shape)
            options.append(out.T if axis else out)
        return min(options, key=lambda b: np.count_nonzero(g.a != b))

    s.test("line", "Определить направление полос по согласованности цветов", best, 2.55)
    for _, role in s.backgrounds():
        if not _changes(s, role):
            continue
        for axis in (0, 1):
            s.test(
                "line",
                "Перенести узор полной полосы в остальные",
                lambda g, r=role, a=axis: _translate_stripes(g, r(g), a),
                2.95,
            )
        for f, k in ((_segment, 0), (_segment, 2), (_gaps, 2), (_gaps, 1)):
            s.test(
                "line",
                "Протянуть связи в обоих направлениях",
                lambda g, r=role, fn=f, m=k: _pool(g, r(g), fn, m),
                3.1,
            )


def _largest(a, bg, minimum=1):
    """Maximal-area rectangles in a binary mask, by a monotone histogram stack."""
    heights = np.zeros(a.shape[1] + 1, np.int32)
    best = 0
    candidates = []
    for row, mask in enumerate(a == bg, 1):
        heights[:-1] = (heights[:-1] + 1) * mask
        stack = []
        for col, height in enumerate(heights.tolist()):
            start = col
            while stack and stack[-1][1] > height:
                start, h = stack.pop()
                if min(col - start, h) < minimum:
                    continue
                area = (col - start) * h
                if area > best:
                    candidates = []
                    best = area
                if area == best:
                    candidates.append((row - h, start, row, col))
            if height and (not stack or stack[-1][1] < height):
                stack.append((start, height))
    return best, candidates


def _squares(a, bg, side, disjoint=False):
    if min(a.shape) < side:
        return np.zeros_like(a, bool)
    # An integral image locates each empty square, including overlapping ones.
    counts = np.pad((a != bg).cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    empty = (
        counts[side:, side:] + counts[:-side, :-side]
        == counts[side:, :-side] + counts[:-side, side:]
    )
    ys, xs = np.nonzero(empty)
    if disjoint:
        taken = np.zeros_like(a, bool)
        for y, x in zip(ys.tolist(), xs.tolist(), strict=True):
            patch = taken[y : y + side, x : x + side]
            if not patch.any():
                patch[:] = True
        return taken
    covered = np.zeros_like(counts)
    for dy, dx, value in ((0, 0, 1), (side, side, 1), (side, 0, -1), (0, side, -1)):
        covered[ys + dy, xs + dx] += value
    return covered.cumsum(0).cumsum(1)[:-1, :-1] > 0


def _spaces(s):
    if not s.same:
        return

    def keep(g):
        if len(g.colors) < 2:
            return None
        values = [(c, *_largest(g.a, c)) for c in g.colors if c != g.bg]
        color, size, options = max(values, key=lambda row: row[1])
        if size < 3:
            return None
        out = np.full_like(g.a, g.bg)
        for candidate in options:
            out[_rect(candidate)] = color
        return out

    s.test("objects", "Оставить крупнейший сплошной прямоугольник", keep, 2.8)
    for _, role in s.backgrounds(True):
        if not _changes(s, role):
            continue

        for minimum in (1, 2):

            def rectangle(g, role=role, minimum=minimum):
                bg = role(g)
                size, options = _largest(g.a, bg, minimum)
                if size < 2:
                    return None
                out = g.a.copy()
                for candidate in options:
                    out[_rect(candidate)] = 10
                return out

            s.test("box", "Заполнить крупнейший пустой прямоугольник", rectangle, 2.65)
        for side in range(2, min(7, *s.first.a.shape) + 1):
            for disjoint in (False, True):

                def square(g, side=side, role=role, disjoint=disjoint):
                    mask = _squares(g.a, role(g), side, disjoint)
                    return np.where(mask, 10, g.a)

                s.test(
                    "box",
                    f"Заполнить пустые квадраты со стороной {side}",
                    square,
                    2.7 + 0.05 * side + 0.1 * disjoint,
                )
        for diagonal in (False, True):

            def enclosed(g, role=role, diagonal=diagonal):
                bg = role(g)
                labels = (g.a == bg).astype(np.uint8)
                out = g.a.copy()
                for p in _pieces(labels, 0, diagonal, True):
                    if not p.border:
                        out[p.rect][p.mask] = 10
                return out

            s.test("holes", "Закрасить замкнутые области", enclosed, 2.8)


def _frame(g, bg, kind):
    """Find four corners from row pairs, bounded even on noisy inputs."""
    point = g.a != bg
    if np.count_nonzero(point) > 96:
        return None
    out = g.a.copy()
    count = 0
    for y in range(g.h - 2):
        if point[y].sum() < 2:
            continue
        for v in range(y + 2, g.h):
            cols = np.flatnonzero(point[y] & point[v] & (g.a[y] == g.a[v])).tolist()
            for x, u in pairwise(cols):
                if u < x + 2 or g.a[y, x] != g.a[y, u]:
                    continue
                window = point[y : v + 1, x : u + 1]
                if kind == 0 and np.count_nonzero(window) > 4:
                    continue
                if kind == 1:
                    out[y, x : u + 1] = out[v, x : u + 1] = 10
                    out[y : v + 1, x] = out[y : v + 1, u] = 10
                else:
                    out[y + 1 : v, x + 1 : u] = 10
                count += 1
    return np.where(point, g.a, out) if count else None


def _corners(s):
    if not s.same:
        return
    for _, role in s.backgrounds():
        if not _changes(s, role):
            continue
        for k in range(3):
            s.test(
                "box",
                "Найти прямоугольники по четырём углам",
                lambda g, r=role, k=k: _frame(g, r(g), k),
                3.0 + 0.15 * k,
            )

        def diagonal(g, role=role):
            bg = role(g)
            groups = g.parts(bg, False, True)
            if not 2 <= len(groups) <= 40:
                return None
            out = g.a.copy()
            for p in groups:
                if p.area == 1:
                    continue
                for i, j, dy, dx in (
                    (p.top, p.left, -1, -1),
                    (p.top, p.right - 1, -1, 1),
                    (p.bottom - 1, p.left, 1, -1),
                    (p.bottom - 1, p.right - 1, 1, 1),
                ):
                    y, x = i + dy, j + dx
                    if (
                        0 <= y < g.h
                        and 0 <= x < g.w
                        and g.a[y, x] == p.color == g.a[i, j]
                    ):
                        while 0 <= y < g.h and 0 <= x < g.w:
                            out[y, x] = p.color
                            y, x = y + dy, x + dx
            return np.where(g.a == bg, out, g.a)

        s.test("line", "Продлить диагонали из отмеченных углов", diagonal, 3.0)


def _grid_spans(g, bar):
    rows = _runs(~np.all(g.a == bar, axis=1))
    cols = _runs(~np.all(g.a == bar, axis=0))
    n = len(rows) * len(cols)
    if n < 2 or n > 144:
        return ()
    return tuple(tuple((slice(y, v), slice(x, u)) for x, u in cols) for y, v in rows)


def _grids(s):
    for _, role in s.backgrounds(True):

        def regions(g, role=role):
            bar = role(g)
            return g.get(("cells-extended", bar), lambda: _grid_spans(g, bar))

        boxes = regions(s.first)
        if not boxes:
            continue
        if not s.same:

            def diagonal_blocks(g, regions=regions):
                parts = regions(g)
                if not parts:
                    return None
                squares = [g.a[r] for row in parts for r in row]
                if not all(sq.shape == squares[0].shape for sq in squares):
                    return None
                return np.asarray(
                    [[_mode(g.a[r]) for r in row] for row in parts], np.uint8
                )

            s.orientations(
                "cells",
                "Сжать разделённые блоки по основному цвету",
                diagonal_blocks,
                2.8,
            )
            continue
        for reverse in (False, True):

            def label(g, role=role, regions=regions, reverse=reverse):
                parts = regions(g)
                if not parts or len(parts) != len(parts[0]) or len(parts) > 6:
                    return None
                out = g.a.copy()
                for i, row in enumerate(parts):
                    out[row[-1 - i if reverse else i]] = 10 + i
                return out

            s.test("cells", "Пронумеровать блоки на диагонали", label, 2.9)

        def triad(g, regions=regions):
            parts = regions(g)
            if not parts or min(len(parts), len(parts[0])) < 3:
                return None
            out = g.a.copy()
            out[parts[0][0]] = 10
            out[parts[len(parts) // 2][len(parts[0]) // 2]] = 11
            out[parts[-1][-1]] = 12
            return out

        s.test("cells", "Выделить угловые блоки и центр", triad, 3.05)
        for _, base in s.backgrounds():
            if base(s.first) == role(s.first):
                continue
            for criterion in (0, 1):

                def choose(g, base=base, regions=regions, criterion=criterion):
                    tiles = regions(g)
                    if not tiles:
                        return None
                    bg = base(g)
                    out = g.a.copy()
                    groups = []
                    for row in tiles:
                        for patch in row:
                            a = g.a[patch]
                            colors = a[a != bg]
                            size = (
                                len(colors)
                                if criterion == 0
                                else np.count_nonzero(_counts(colors))
                            )
                            groups.append((patch, size, colors))
                            out[patch] = bg
                    best = max(item[1] for item in groups)
                    if best == 0:
                        return None
                    for patch, score, colors in groups:
                        if score == best:
                            out[patch] = _mode(colors)
                    return out

                s.test(
                    "cells", "Заполнить блоки с наибольшим числом меток", choose, 3.1
                )


def _stencil(g, bg, seeds, operations):
    out = g.a.copy()
    y, x = np.nonzero(seeds)
    colors = [c for c in g.freq if c != bg]
    for dy, dx, action in operations:
        yi, xi = y + dy, x + dx
        active = (yi >= 0) & (yi < g.h) & (xi >= 0) & (xi < g.w)
        v, u = yi[active], xi[active]
        color = action
        if action == -1:
            color = g.a[y[active], x[active]]
        if action in (-2, -3):
            if not colors:
                return None
            color = colors[0 if action == -2 else -1]
        overlap = (g.a[v, u] == bg) & (out[v, u] != bg)
        if np.any(overlap & (out[v, u] != color)):
            return None
        out[v, u] = color
    return np.where(g.a == bg, out, g.a)


def _fit_stencil(s, role, seeds):
    """Sparse offsets around movable landmarks learned on multiple examples.

    For each possible displacement, every visible destination must agree with
    one action. Cover all edited cells with a short list of those displacements.
    The query and target coordinates never become model parameters.
    """
    radius = 4
    delta = np.arange(-radius, radius + 1)
    dy, dx = np.meshgrid(delta, delta, indexing="ij")
    dy, dx = dy.ravel()[:, None], dx.ravel()[:, None]
    support = np.zeros(len(dy), int)
    ok = np.ones((len(dy), 13), bool)
    covered = []
    anchor_locations = set()
    for g, target in zip(s.observed, s.ys, strict=True):
        s.guard()
        y, x = np.nonzero(seeds(g))
        if not 1 <= len(y) <= 48:
            return None
        anchor_locations.add((tuple(y.tolist()), tuple(x.tolist())))
        bg = role(g)
        palette = [c for c in g.freq if c != bg]
        if not palette:
            return None
        v, u = y + dy, x + dx
        active = (v >= 0) & (v < g.h) & (u >= 0) & (u < g.w)
        v, u = v % g.h, u % g.w
        active &= g.a[v, u] == bg
        support += active.any(1)
        dest = target[v, u]
        ok[:, 0] &= ((dest == g.a[y, x]) | ~active).all(1)
        ok[:, 1] &= ((dest == palette[0]) | ~active).all(1)
        ok[:, 2] &= ((dest == palette[-1]) | ~active).all(1)
        for c in range(10):
            ok[:, 3 + c] &= ((dest == c) | ~active).all(1) & (
                ~active.any(1) | (c != bg)
            )
        if not ok.any():
            return None
        labels = np.zeros(g.a.shape, int)
        edits = g.a != target
        labels[edits] = np.arange(1, np.count_nonzero(edits) + 1)
        projection = np.zeros((len(dy), int(edits.sum()) + 1), bool)
        np.logical_or.at(
            projection, (np.arange(len(dy))[:, None], labels[v, u]), active
        )
        covered.append(projection[:, 1:])
    if len(anchor_locations) < 2:
        return None
    valid = ok.any(1) & (support >= 2)
    if not valid.any():
        return None
    total = np.column_stack(covered)
    total[~valid] = False
    if not total.any(0).all():
        return None
    offsets = []
    penalty = (np.abs(dy[:, 0]) + np.abs(dx[:, 0])) * 0.01
    while total.any():
        s.guard()
        j = int(np.argmax(total.sum(1) - penalty))
        action = int(np.argmax(ok[j]))
        offsets.append(
            (int(dy[j, 0]), int(dx[j, 0]), -1 - action if action < 3 else action - 3)
        )
        if len(offsets) > 20:
            return None
        total[:, total[j].copy()] = False
    return offsets or None


def _stencils(s):
    if not s.same or s.found or len(s.ys) < 2:
        return
    for _, role in s.backgrounds():
        if not _changes(s, role):
            continue
        examined = set()
        for actor in [None, *(selector for _, selector in s.backgrounds(True))]:

            def seeds(g, role=role, actor=actor):
                return (
                    g.a != role(g)
                    if actor is None
                    else (g.a == actor(g)) & (actor(g) != role(g))
                )

            key = tuple(seeds(g).tobytes() for g in s.observed)
            if key in examined:
                continue
            examined.add(key)
            program = _fit_stencil(s, role, seeds)
            if program:
                s.test(
                    "stamp",
                    "Восстановить трафарет по повторяющимся меткам",
                    lambda g, r=role, f=seeds, p=program: _stencil(g, r(g), f(g), p),
                    3.2 + 0.09 * len(program),
                    paint=False,
                )


def _duplicate(g, bg, diag, erase):
    parts = g.parts(bg, diag, False)
    if not 2 <= len(parts) <= 50:
        return None
    motifs = [p for p in parts if p.colors > 1]
    if len(motifs) != 1:
        return None
    example = motifs[0]
    out = g.a.copy()
    if erase:
        out[example.rect][example.mask] = bg
    copied = False
    for p in parts:
        if p is example:
            continue
        if example.mask.shape == p.mask.shape and np.array_equal(p.mask, example.mask):
            out[p.rect][p.mask] = example.crop[p.mask]
            copied = True
    return out if copied else None


def _motif_candidates(g, bg, source, rotations, guard):
    """Match scaled partial instances, recovering a local color substitution."""
    mask = np.zeros(g.a.shape, bool)
    mask[source.rect] = source.mask
    exposed = (g.a != bg) & ~mask
    if not 1 <= exposed.sum() <= 100:
        return
    counts = _counts(source.crop[source.mask])
    outside = _counts(g.a[exposed])
    # Colors shared by a prototype and its fragments are possible landmarks.
    common = np.flatnonzero((counts > 0) & (outside > 0)).tolist()
    if not common:
        return
    known = sorted(common, key=lambda c: counts[c])
    stencil = np.where(source.mask, source.crop, bg)
    for code in range(8 if rotations else 1):
        base = _d4(stencil, code)
        for factor in range(1, min(5, g.h // len(base), g.w // base.shape[1]) + 1):
            guard()
            tile = _resize(base, factor, factor)
            h, w = tile.shape
            ref = known[0]
            if counts[ref] * factor * factor > outside[ref]:
                continue
            yc, xc = np.argwhere(tile == ref)[0].tolist()
            y0, x0 = np.nonzero(exposed & (g.a == ref))
            ink = tile != bg
            anchors = ink & np.isin(tile, known)
            # The most common paint may also occur in the scene as a target;
            # in that case use just the rare landmarks to localize the pattern.
            if np.all(anchors == ink):
                anchors = tile == ref
            count = int(anchors.sum())
            for y, x in zip((y0 - yc).tolist(), (x0 - xc).tolist(), strict=True):
                rect = (
                    slice(max(y, 0), min(y + h, g.h)),
                    slice(max(x, 0), min(x + w, g.w)),
                )
                crop = (
                    slice(max(-y, 0), min(h, g.h - y)),
                    slice(max(-x, 0), min(w, g.w - x)),
                )
                region = g.a[rect]
                part = tile[crop]
                take = ink[crop]
                keys = anchors[crop]
                if (
                    int(keys.sum()) != count
                    or np.any(mask[rect] & take)
                    or not np.array_equal(region[keys], part[keys])
                ):
                    continue
                seen = (region != bg) & take
                table = np.arange(10, dtype=np.uint8)
                table[part[seen]] = region[seen]
                if not np.array_equal(table[part[seen]], region[seen]):
                    continue
                if (
                    np.unique(table[part[take]]).size < source.colors
                    or not (take & ~seen).any()
                ):
                    continue
                yield (int(seen.sum()), factor, -code), rect, take, table[part]


def _complete(g, bg, diag, rotations, guard=lambda: None):
    parts = g.parts(bg, diag, False)
    if not 2 <= len(parts) <= 60:
        return None
    possible = [p for p in parts if p.colors >= 2 and p.area >= 3]
    if not possible:
        return None

    # Prefer a rich prototype over a solid block or a magnified partial instance.
    def quality(p):
        occupied = p.crop[p.mask]
        return (
            p.colors,
            len(np.unique(_counts(occupied)[_counts(occupied) > 0])),
            p.area / p.box < 1,
            p.area,
        )

    source = max(possible, key=quality)
    if source.area > 64:
        return None
    candidates = sorted(
        _motif_candidates(g, bg, source, rotations, guard),
        key=lambda c: c[0],
        reverse=True,
    )
    occupied = np.zeros(g.a.shape, bool)
    out = g.a.copy()
    for _, rect, ink, tiles in candidates:
        if np.any(occupied[rect] & ink):
            continue
        occupied[rect][ink] = True
        out[rect][ink] = tiles[ink]
    return out if occupied.any() else None


def _prototypes(s):
    if not s.same or s.found:
        return
    for _, role in s.backgrounds():
        if len(s.first.colors) < 3:
            continue
        for diag in (False, True):
            for erase in (True, False):
                s.test(
                    "stamp",
                    "Перенести окраску на одинаковые силуэты",
                    lambda g, r=role, d=diag, e=erase: _duplicate(g, r(g), d, e),
                    3.2,
                )
        if not _changes(s, role):
            continue
        for diag in (True, False):
            for rotate in (False, True):

                def complete(g, role=role, diag=diag, rotate=rotate):
                    bg = role(g)
                    return g.get(
                        ("complete", bg, diag, rotate),
                        lambda: _complete(g, bg, diag, rotate, s.guard),
                    )

                s.test(
                    "stamp",
                    "Достроить масштабированные фрагменты по образцу",
                    complete,
                    3.5 + rotate * 0.3 + diag * 0.1,
                    paint=False,
                )


def _multiply_panels(g, bar, bg, step):
    regions = _grid_spans(g, bar)
    if not regions or len(regions) * len(regions[0]) < 2:
        return None
    panels = [pair for row in regions for pair in row]
    full = [i for i, rect in enumerate(panels) if np.any(g.a[rect] != bg)]
    if len(full) != 1:
        return None
    index = full[0]
    out = g.a.copy()
    for j, rect in enumerate(panels):
        image = np.rot90(g.a[panels[index]], (j - index) * step)
        if out[rect].shape != image.shape:
            return None
        out[rect] = image
    return out


def _channel_copy(g, bar, bg):
    regions = _grid_spans(g, bar)
    if not regions:
        return None
    cells = [pair for row in regions for pair in row]
    if len(cells) != 2:
        return None
    cells.sort(key=lambda rect: -len(np.unique(g.a[rect])))
    patch = _trim(g.a[cells[0]], bg)
    if patch is None or patch.size < 2 or min(patch.shape) < 2:
        return None
    dest = g.a[cells[1]]
    marks = np.argwhere(dest != bg)
    if not 1 <= len(marks) <= 60:
        return None
    out = g.a.copy()
    target = out[cells[1]]
    h, w = patch.shape
    for y, x in marks:
        i, j = int(y) - h // 2, int(x) - w // 2
        if i < 0 or j < 0 or i + h > len(dest) or j + w > dest.shape[1]:
            return None
        target[i : i + h, j : j + w] = patch
    return out


def _examples(s):
    if not s.same or s.found:
        return
    for _, role in s.backgrounds(True):
        bar = role(s.first)
        spans = _grid_spans(s.first, bar)
        if not spans or len(spans) * len(spans[0]) > 12:
            continue
        for _, background in s.backgrounds():
            if background(s.first) == bar:
                continue
            for turn in (1, -1, 2, 0):
                s.test(
                    "cells",
                    "Перенести образец между секциями с поворотом",
                    lambda g, b=background, r=role, k=turn: _multiply_panels(
                        g, r(g), b(g), k
                    ),
                    3.1,
                )
            s.test(
                "stamp",
                "Разместить образец на метках соседнего поля",
                lambda g, b=background, r=role: _channel_copy(g, r(g), b(g)),
                3.1,
            )


def _grow_rows(a, bg, ratio):
    if len(a) != 1 or a.shape[1] % ratio:
        return None
    line = a[0]
    cells = np.flatnonzero(line != bg)
    if not len(cells) or cells[0] != 0 or len(cells) != cells[-1] + 1:
        return None
    height = len(line) // ratio
    mask = np.arange(len(line))[None, :] < len(cells) + np.arange(height)[:, None]
    return np.where(mask, line[0], bg).astype(np.uint8)


def _periodic(s):
    if s.same:
        return
    h, w = s.first.a.shape
    oh, ow = s.out.shape
    if oh == h + 2 and ow == w + 2:
        for corners in (True, False):

            def pad(g, corners=corners):
                if g.h + 2 > MAX_SIDE or g.w + 2 > MAX_SIDE:
                    return None
                a = np.pad(g.a, 1, mode="edge")
                if not corners:
                    a[0, 0] = a[0, -1] = a[-1, 0] = a[-1, -1] = 10
                return a

            s.test("scale", "Продлить край рисунка на одну клетку", pad, 2.55)
    for _, role in s.backgrounds():
        if h == 1 and w == ow and w % oh == 0:
            s.test(
                "count",
                "Удлинять полосу на одну клетку в каждом ряду",
                lambda g, r=role, n=w // oh: _grow_rows(g.a, r(g), n),
                2.8,
            )
        if oh % h or ow % w or oh * ow <= h * w:
            continue
        ny, nx = oh // h, ow // w
        for mode in range(5):

            def tiled(g, role=role, mode=mode, ny=ny, nx=nx):
                if ny * g.h > MAX_SIDE or nx * g.w > MAX_SIDE:
                    return None
                bg = role(g)
                a = np.tile(g.a, (ny, nx))
                ink = a != bg
                if mode < 2:
                    active = ink.any(axis=mode, keepdims=True)
                else:
                    padded = np.pad(ink, 1)
                    dy, dx = a.shape
                    steps = (EIGHT[:4], EIGHT[4:], EIGHT)[mode - 2]
                    active = np.logical_or.reduce(
                        [
                            padded[1 + i : 1 + i + dy, 1 + j : 1 + j + dx]
                            for i, j in steps
                        ]
                    )
                return np.where(active & ~ink, 10, a)

            s.test("tile", "Размножить узор и закрасить соседние клетки", tiled, 2.95)
    if h == 1 and oh == ow and w > 1:

        def diagonals(g):
            width = g.w * np.count_nonzero(g.a)
            if not 1 <= width <= MAX_SIDE:
                return None
            y, x = np.indices((width, width))
            pos = x + y - width + 1
            return np.where((pos >= 0) & (pos < g.w), g.a[0, pos % g.w], 0)

        s.test("line", "Перенести метки на параллельные диагонали", diagonals, 3.05)


def _micro(s):
    if not s.same:
        return
    for _, role in s.backgrounds():
        for axis in (0, 1):
            for end in (False, True):

                def alternating(g, role=role, axis=axis, end=end):
                    a = g.a.T if axis else g.a
                    j = np.arange(a.shape[1])
                    odd = (j + (a.shape[1] if end else 0)) % 2 == 1
                    result = np.where(odd & (a != role(g)), 10, a)
                    return result.T if axis else result

                s.test("local", "Отметить каждую вторую полосу", alternating, 2.5)

            def coordinate(g, role=role, axis=axis):
                a = g.a.T if axis else g.a
                mask = a != role(g)
                if not np.all(mask.sum(1) == 1) or a.shape[1] > 15:
                    return None
                pos = mask.argmax(1).astype(np.uint8)
                out = np.broadcast_to(pos[:, None], a.shape)
                return out.T if axis else out

            s.test(
                "line",
                "Окрасить полосу по положению метки",
                coordinate,
                2.95,
                strict=True,
            )

            def wave(g, role=role, axis=axis):
                a = g.a.T if axis else g.a
                bg = role(g)
                if np.any(a[1:] != bg):
                    return None
                out = np.broadcast_to(a[0], a.shape).copy()
                out[1::2] = bg
                for j in np.flatnonzero(a[0] != bg):
                    if j > 0:
                        out[1::2, j - 1] = a[0, j]
                    if j + 1 < a.shape[1]:
                        out[1::2, j + 1] = a[0, j]
                return out.T if axis else out

            s.test("line", "Чередовать прямые и раздвоенные линии", wave, 2.75)
    for _, role in s.backgrounds(True):

        def unique(g, role=role):
            c = role(g)
            if g.counts[c] != 1:
                return None
            y, x = np.argwhere(g.a == c)[0]
            board = np.full_like(g.a, g.bg)
            board[max(0, y - 1) : y + 2, max(0, x - 1) : x + 2] = 10
            board[y, x] = c
            return board

        s.test("objects", "Выделить одинокую метку рамкой", unique, 3.05)


def _interior(s):
    if not s.same:
        return
    for _, role in s.backgrounds():

        def objects(g, role=role):
            return [
                p
                for p in g.parts(role(g))
                if p.height >= 3 and p.width >= 3 and p.area == p.box
            ]

        if not objects(s.first):
            continue
        for attr in ("area", "width", "height"):

            def shade(g, objects=objects, attr=attr):
                parts = objects(g)
                values = sorted({getattr(p, attr) for p in parts})
                if len(values) > 6:
                    return None
                out = g.a.copy()
                for p in parts:
                    out[p.top + 1 : p.bottom - 1, p.left + 1 : p.right - 1] = (
                        10 + values.index(getattr(p, attr))
                    )
                return out

            s.test("box", "Раскрасить середины прямоугольников по размеру", shade, 2.95)
        for axis in (0, 1, None):

            def dots(g, objects=objects, axis=axis, role=role):
                out = g.a.copy()
                for p in objects(g):
                    patch = (
                        out[p.rect]
                        if axis == 0 or (axis is None and p.width >= p.height)
                        else out[p.rect].T
                    )
                    patch[1:-1:2, 1:-1:2] = role(g)
                return out

            s.test("box", "Вырезать ряд отверстий внутри прямоугольника", dots, 3.0)


def _shift_parts(g, bg, diag, dy, dx):
    parts = g.parts(bg, diag)
    if not 1 <= len(parts) <= 90:
        return None
    out = np.full_like(g.a, bg)
    for p in parts:
        y, x = p.top + p.height * dy, p.left + p.width * dx
        if y < 0 or x < 0 or y + p.height > g.h or x + p.width > g.w:
            return None
        patch = out[y : y + p.height, x : x + p.width]
        if np.any(patch[p.mask] != bg):
            return None
        patch[p.mask] = p.color
    return out


def _align_quadrants(g, bg):
    """Four pieces assemble around their inward-facing cutouts."""
    parts = g.parts(bg)
    if len(parts) != 4:
        return None
    h, w = parts[0].mask.shape
    if h * 2 > MAX_SIDE or w * 2 > MAX_SIDE or min(h, w) < 2:
        return None
    board = np.full((2 * h, 2 * w), bg, np.uint8)
    placed = set()
    for p in parts:
        if p.mask.shape != (h, w):
            return None
        corner = p.mask[:: h - 1, :: w - 1]
        if corner.sum() != 3:
            return None
        y, x = (1 - np.argwhere(~corner)[0]).tolist()
        if (y, x) in placed:
            return None
        placed.add((y, x))
        board[y * h : y * h + h, x * w : x * w + w][p.mask] = p.color
    return board


def _quadrants(g, bg):
    parts = g.parts(bg)
    if len(parts) != 5:
        return None
    target = max(parts, key=lambda p: p.area)
    if target.area != target.box or min(target.width, target.height) < 2:
        return None
    out = np.full_like(g.a, bg)
    for p in parts:
        if p is target:
            continue
        y = p.top + p.bottom >= target.top + target.bottom
        x = p.left + p.right >= target.left + target.right
        i = target.bottom - 1 if y else target.top
        j = target.right - 1 if x else target.left
        if out[i, j] != bg:
            return None
        out[i, j] = p.color
    return out


def _closest(g, bg, diag):
    parts = g.parts(bg, diag)
    if len(parts) < 2:
        return None
    markers = [p for p in parts if p.area == 1]
    others = [p for p in parts if p.area > 1]
    if len(markers) != 1 or not others:
        return None
    marker = markers[0]

    def distance(p):
        y, x = np.nonzero(p.mask)
        return np.min((y + p.top - marker.top) ** 2 + (x + p.left - marker.left) ** 2)

    p = min(others, key=distance)
    return np.where(p.mask, p.crop, bg).astype(np.uint8)


def _movement(s):
    if s.found:
        return
    for _, role in s.backgrounds():
        if not s.same:
            s.test(
                "compose",
                "Совместить четыре угловые детали",
                lambda g, r=role: _align_quadrants(g, r(g)),
                3,
            )
            for diag in (False, True):
                s.test(
                    "objects",
                    "Взять ближайшую к метке фигуру",
                    lambda g, r=role, d=diag: _closest(g, r(g), d),
                    3,
                )
            continue
        s.test(
            "motion",
            "Собрать четыре цвета по углам центральной фигуры",
            lambda g, r=role: _quadrants(g, r(g)),
            3,
        )
        if np.array_equal(_counts(s.out), s.first.counts):
            for dy, dx in EIGHT:
                for diag in (False, True):
                    s.test(
                        "motion",
                        "Передвинуть фигуры на собственный размер",
                        lambda g, r=role, d=diag, y=dy, x=dx: _shift_parts(
                            g, r(g), d, y, x
                        ),
                        2.95,
                    )
        for axis in (0, 1):

            def stack(g, role=role, axis=axis):
                a = g.a.T if axis else g.a
                bg = role(g)
                groups = sorted(
                    [row[row != bg] for row in a if np.any(row != bg)], key=len
                )
                if not groups or any(r.min() != r.max() for r in groups):
                    return None
                out = np.full_like(a, bg)
                for i, row in enumerate(reversed(groups), 1):
                    out[-i, -len(row) :] = row
                return out.T if axis else out

            s.orientations(
                "motion", "Упорядочить полосы по длине и выровнять", stack, 3.1
            )


def _capacity(s):
    if s.same or not s.fixed or s.out.size > 36:
        return
    h, w = s.out.shape
    index = np.arange(h * w).reshape(h, w)
    for snake in (False, True):
        if snake:
            index[1::2] = index[1::2, ::-1]
        for _, role in s.backgrounds():

            def gauge(g, role=role, index=index):
                b = role(g)
                a = _trim(g.a, b)
                if a is None:
                    return None
                lines = np.count_nonzero((a == b).any(1))
                if lines > index.size:
                    return None
                return index < lines

            s.test(
                "count", "Измерить число незаполненных рядов", gauge, 3.1, strict=True
            )


def _mapped_patch(g, p, bg):
    board = g.a[p.rect]
    occupied = board != bg
    if not np.array_equal(occupied, p.mask):
        return None
    return (p.mask.shape, p.mask.tobytes())


def _learn_patches(s):
    """Learn object-local edits. No absolute position, source color or grid ID."""
    if not s.same or s.found or len(s.observed) < 2:
        return
    for _, role in s.backgrounds():
        for diag in (False, True):

            def instances(g, role=role, diag=diag):
                return g.parts(role(g), diag)

            def infer(instances=instances, role=role):
                learned = {}
                support = Counter()
                for g, target in zip(s.observed, s.ys, strict=True):
                    if len(instances(g)) > 60:
                        return None
                    observed = set()
                    for p in instances(g):
                        key = _mapped_patch(g, p, role(g))
                        if key is None or not np.any(g.a[p.rect] != target[p.rect]):
                            continue
                        if p.box > 49:
                            return None
                        # Abstract away the local palette when possible.
                        patch = target[p.rect].copy()
                        patch[patch == p.color] = 10
                        patch[patch == role(g)] = 11
                        if key in learned and not np.array_equal(learned[key], patch):
                            return None
                        learned[key] = patch
                        observed.add(key)
                    support.update(observed)
                if not learned or len(learned) > 6 or min(support.values()) < 2:
                    return None
                return learned

            mapping = infer()
            if not mapping:
                continue

            def apply(g, mapping=mapping, instances=instances, role=role):
                out = g.a.copy()
                for p in instances(g):
                    patch = mapping.get(_mapped_patch(g, p, role(g)))
                    if patch is None:
                        continue
                    out[p.rect] = np.where(
                        patch == 10, p.color, np.where(patch == 11, role(g), patch)
                    )
                return out

            s.test(
                "objects",
                "Заменить повторяющиеся фигуры по примерам",
                apply,
                3.6 + 0.2 * len(mapping),
                paint=False,
            )


def _inside(g, bg):
    parts = g.parts(bg, True, False)
    if len(parts) != 2:
        return None
    border, center = sorted(parts, key=lambda p: -p.box)
    height, width = border.height - 2, border.width - 2
    ny, ry = divmod(height, center.height)
    nx, rx = divmod(width, center.width)
    if ry or rx or min(ny, nx) < 1:
        return None
    if np.any(border.mask[1:-1, 1:-1]):
        return None
    result = border.crop.copy()
    result[1:-1, 1:-1] = _resize(center.crop, ny, nx)
    return result


def _quad_map(g, bg, d):
    if min(g.h, g.w) <= 2 * d:
        return None
    patch = g.a[d:-d, d:-d]
    if any(n % 2 for n in patch.shape):
        return None
    corner = g.a[:: g.h - 1, :: g.w - 1]
    colors = _resize(corner, patch.shape[0] // 2, patch.shape[1] // 2)
    return np.where(patch == bg, bg, colors)


def _separator_mirror(g, bg):
    if g.h % 2 != 1 or g.w % 2 != 1:
        return None
    y, x = g.h // 2, g.w // 2
    a = g.a
    if min(x, y) < 1 or not np.all(a[y] == a[y, x]) or not np.all(a[:, x] == a[y, x]):
        return None
    q = a[:y, :x] != bg
    mask = np.hstack((q, q[:, ::-1]))
    result = np.vstack((mask, mask[::-1]))
    return np.where(result, a[y, x], bg).astype(np.uint8)


def _fold(g, bg, axis, mode):
    a = g.a.T if axis else g.a
    n = a.shape[1] // 2
    if not n or a.shape[1] % 2 == 0:
        return None
    left, right = a[:, :n], a[:, n + 1 :][:, ::-1]
    if mode < 2:
        take = right != bg if mode == 0 else left == bg
        out = np.where(take, right, left)
    else:
        take = ((right != bg).sum(1) > (left != bg).sum(1))[:, None]
        if mode == 3:
            take |= ((right != bg).sum(1) == (left != bg).sum(1))[:, None]
        out = np.where(take, right, left)
    return out.T if axis else out


def _layer_list(g, h, w):
    if g.h % h or g.w % w:
        return None
    n, m = g.h // h, g.w // w
    if not 2 <= n * m <= 9:
        return None
    return _patches(g.a, n, m).reshape(-1, h, w)


def _layer_order(s, role):
    """Infer a partial order for transparent layers from observed intersections."""
    h, w = s.out.shape
    layers = []
    before = set()
    for g, target in zip(s.observed, s.ys, strict=True):
        parts = _layer_list(g, h, w)
        if parts is None or (layers and len(parts) != len(layers[0])):
            return None
        layers.append(parts)
        ink = parts != role(g)
        if not np.array_equal(ink.any(0), target != role(g)):
            return None
        matching = (parts == target) & ink
        if not np.array_equal(matching.any(0), ink.any(0)):
            return None
        for i, mask in enumerate(matching):
            exclusive = mask & (matching.sum(0) == 1)
            for j in np.flatnonzero(ink[:, exclusive].any(1)):
                if i != j:
                    before.add((i, int(j)))
    order = []
    remaining = set(range(len(layers[0])))
    while remaining:
        available = remaining - {b for a, b in before if a in remaining}
        if not available:
            return None
        chosen = min(available)
        order.append(chosen)
        remaining.remove(chosen)
    return order


def _panorama(s):
    if s.same or s.found:
        return
    h, w = s.out.shape
    for _, role in s.backgrounds():
        s.test(
            "compose",
            "Подогнать рисунок под внутренность рамки",
            lambda g, r=role: _inside(g, r(g)),
            3.1,
        )
        s.test(
            "symmetry",
            "Отразить рисунок в квадрантах и убрать перегородку",
            lambda g, r=role: _separator_mirror(g, r(g)),
            3,
        )
        for margin in (1, 2, 3):
            s.test(
                "crop",
                "Вырезать середину и взять цвета из углов",
                lambda g, r=role, d=margin: _quad_map(g, r(g), d),
                3.2,
            )
        for axis in (0, 1):
            for mode in range(4):
                s.test(
                    "panel",
                    "Сложить половины по центральной линии",
                    lambda g, r=role, a=axis, m=mode: _fold(g, r(g), a, m),
                    3,
                )
        if s.fixed:
            order = _layer_order(s, role)
            if not order:
                continue

            def overlap(g, role=role, order=order):
                bg = role(g)
                layers = _layer_list(g, h, w)
                if layers is None or len(layers) != len(order):
                    return None
                out = np.full((h, w), bg, np.uint8)
                for i in reversed(order):
                    active = layers[i] != bg
                    out[active] = layers[i, active]
                return out

            s.test(
                "panel",
                "Наложить прозрачные слои в порядке из примеров",
                overlap,
                3.2,
                paint=False,
            )


def _fulcrum(g, bg, method):
    occupied = g.a != bg
    if not occupied.any():
        return None
    if method == 0:
        return (2 * int(occupied.sum(1).argmax()), 2 * int(occupied.sum(0).argmax()))
    if method == 1:
        _, rectangles = _largest(occupied, True)
        bounds = rectangles[0]
    else:
        colors = [c for c in g.freq if c != bg]
        bounds = _bounds(g.a == colors[0 if method == 2 else -1])
    y, x, v, u = bounds
    return y + v - 1, x + u - 1


def _orbit(g, bg, method, mode, copy):
    pivot = g.get(("pivot", bg, method), lambda: _fulcrum(g, bg, method))
    if pivot is None:
        return None
    y, x = np.nonzero(g.a != bg)
    uy, ux = pivot
    v, u = uy - y, ux - x
    out = g.a.copy()
    if mode in (0, 1, 2):
        images = ((v, x),) if mode == 0 else ((y, u),) if mode == 1 else ((v, u),)
    elif mode == 3:
        images = ((v, x), (y, u), (v, u))
    else:
        if uy % 2 != ux % 2:
            return None
        images = (
            (v, u),
            ((uy + ux) // 2 - x, (ux - uy) // 2 + y),
            ((uy - ux) // 2 + x, (ux + uy) // 2 - y),
        )
    for r, c in images:
        if np.any((r < 0) | (r >= g.h) | (c < 0) | (c >= g.w)):
            return None
        active = g.a[r, c] == bg
        out[r[active], c[active]] = g.a[y[active], x[active]] if copy else 10
    return out


def _mirror_axis(g, bg, color, shift):
    mask = g.a == color
    bounds = _bounds(mask)
    if bounds is None or color == bg:
        return None
    y0, x0, y1, x1 = bounds
    y, x = np.nonzero((g.a != bg) & ~mask)
    if len(y) == 0:
        return None
    if x1 - x0 == 1:
        delta = shift * np.sign(x0 - x).astype(int)
        r, c = y, 2 * x0 - x - delta
    elif y1 - y0 == 1:
        delta = shift * np.sign(y0 - y).astype(int)
        r, c = 2 * y0 - y - delta, x
    else:
        return None
    if np.any((r < 0) | (c < 0) | (r >= g.h) | (c >= g.w)):
        return None
    out = g.a.copy()
    out[mask] = bg
    out[r, c] = g.a[y, x]
    return out


def _symmetries(s):
    if s.found or not s.same:
        return
    for _, role in s.backgrounds():
        bg = role(s.first)
        if len(s.first.colors) >= 3:
            for _, color in s.backgrounds(True):
                if color(s.first) == bg:
                    continue
                for shift in (0, 1):
                    s.test(
                        "symmetry",
                        "Отразить фигуру относительно цветной оси",
                        lambda g, r=role, c=color, d=shift: _mirror_axis(
                            g, r(g), c(g), d
                        ),
                        3.15,
                    )
        if not _changes(s, role):
            continue
        for method in range(4):
            for mode in range(5):
                for copy in (True, False):
                    s.test(
                        "symmetry",
                        "Дополнить симметрию вокруг центра фигуры",
                        lambda g, r=role, m=method, t=mode, c=copy: _orbit(
                            g, r(g), m, t, c
                        ),
                        3.15 + 0.1 * method,
                    )


def _ray(a, y, x, dy, dx):
    y, x = y + dy, x + dx
    while 0 <= y < len(a) and 0 <= x < a.shape[1]:
        yield y, x
        y, x = y + dy, x + dx


def _project_corners(g, bg, method):
    out = g.a.copy()
    parts = g.parts(bg)
    if not 1 <= len(parts) <= 32:
        return None
    for p in parts:
        if min(p.width, p.height) < 2:
            continue
        for dy, dx in EIGHT[4:]:
            y = p.top if dy < 0 else p.bottom - 1
            x = p.left if dx < 0 else p.right - 1
            if g.a[y - dy, x] != p.color or g.a[y, x - dx] != p.color:
                continue
            if method < 2:
                if g.a[y, x] != bg:
                    continue
                color = p.color if method == 0 else 10
            else:
                if g.a[y, x] != p.color or g.a[y - dy, x - dx] == p.color:
                    continue
                other = [c for c in g.freq if c not in (p.color, bg)]
                if not other:
                    return None
                color = other[0]
            for v, u in _ray(out, y, x, dy, dx):
                if g.a[v, u] != bg:
                    break
                out[v, u] = color
    return out


def _color_rays(g, bg, color, offset):
    dy, dx = offset
    mask = np.zeros(g.a.shape, bool)
    for p in g.parts(bg):
        if p.color != color:
            continue
        y = p.top if dy < 0 else p.bottom - 1 if dy > 0 else (p.top + p.bottom) // 2
        x = p.left if dx < 0 else p.right - 1 if dx > 0 else (p.left + p.right) // 2
        for r, c in _ray(g.a, y, x, dy, dx):
            if g.a[r, c] != bg:
                break
            mask[r, c] = True
    return mask


def _project(s):
    if not s.same or s.found:
        return
    for _, role in s.backgrounds():
        if not _changes(s, role):
            continue
        for method in range(3):
            s.test(
                "line",
                "Продлить лучи за углами фигур",
                lambda g, r=role, k=method: _project_corners(g, r(g), k),
                3.1,
            )
        if any(len(g.parts(role(g))) > 32 for g in s.observed):
            continue
        stable = set.intersection(*(set(g.colors) - {role(g)} for g in s.observed))
        operations = []
        for c in sorted(stable):
            for delta in EIGHT:
                s.guard()
                seen = 0
                for g, answer in zip(s.observed, s.ys, strict=True):
                    active = _color_rays(g, role(g), c, delta)
                    if not np.all(answer[active] == c):
                        break
                    seen += int(active.any())
                else:
                    if seen >= 2:
                        operations.append((c, delta))
        if not 1 <= len(operations) <= 8:
            continue

        def render(g, role=role, operations=operations):
            out = g.a.copy()
            for c, delta in operations:
                out[_color_rays(g, role(g), c, delta)] = c
            return out

        s.test(
            "line",
            "Восстановить направления лучей по цветам",
            render,
            3.45 + 0.11 * len(operations),
            paint=False,
        )


def _repeat_regions(s):
    if not s.same or s.found:
        return
    for _, role in s.backgrounds():
        if not _changes(s, role):
            continue
        for diag in (False, True):

            def clone(g, role=role, diag=diag):
                bg = role(g)
                parts = g.parts(bg, diag, False)
                if not 2 <= len(parts) <= 40:
                    return None
                source = max(parts, key=lambda p: p.area)
                if source.area < 2:
                    return None
                out = g.a.copy()
                for p in parts:
                    if p is source:
                        continue
                    y, x = p.top, p.left
                    if y + source.height > g.h or x + source.width > g.w:
                        return None
                    mask = out[y : y + source.height, x : x + source.width]
                    if np.any((mask != bg) & ~source.mask):
                        return None
                    mask[(mask == bg) & source.mask] = 10
                return out

            s.test("stamp", "Завершить неполные копии крупнейшей фигуры", clone, 3.35)
        for axis in (0, 1):

            def band(g, axis=axis, role=role):
                bg = role(g)
                a = g.a.T if axis else g.a
                spans = _runs((a != bg).any(1))
                if len(spans) < 2:
                    return None
                sample = a[slice(*spans[0])]
                out = a.copy()
                for y, v in spans[1:]:
                    block = out[y : min(y + len(sample), len(a))]
                    if len(block) != len(sample) or v - y > len(sample):
                        return None
                    if np.any((block != bg) & (sample == bg)):
                        return None
                    block[(block == bg) & (sample != bg)] = 10
                return out.T if axis else out

            s.test("period", "Дополнить полосы по первому рисунку", band, 3.2)

        def containers(g, role=role):
            bg = role(g)
            out = g.a.copy()
            for p in g.parts(bg):
                if min(p.width, p.height) < 3:
                    continue
                inside = p.crop[1:-1, 1:-1]
                colors = inside[(inside != bg) & (inside != p.color)]
                if not colors.size or colors.min() != colors.max():
                    continue
                c = colors[0]
                out[p.rect] = c
                if p.top > 0 and not p.mask[0].all():
                    out[p.top - 1, p.left : p.right] = c
                if p.bottom < g.h and not p.mask[-1].all():
                    out[p.bottom, p.left : p.right] = c
                if p.left > 0 and not p.mask[:, 0].all():
                    out[p.top : p.bottom, p.left - 1] = c
                if p.right < g.w and not p.mask[:, -1].all():
                    out[p.top : p.bottom, p.right] = c
            return np.where(g.a == bg, out, g.a)

        s.test(
            "box", "Распространить внутренний цвет через открытый край", containers, 3.5
        )


def _through(g, bg, marker, kind):
    """The location of a contrasting border landmark determines motion."""
    if marker == bg:
        return None
    out = g.a.copy()
    parts = g.parts(bg, False, False)
    if len(parts) > 24:
        return None
    for p in parts:
        locations = np.argwhere(p.mask & (p.crop == marker))
        if len(locations) != 1 or p.colors != 2:
            continue
        other = p.crop[p.mask & (p.crop != marker)][0]
        y, x = locations[0].tolist()
        dy = int(y == 0) - int(y == p.height - 1)
        dx = int(x == 0) - int(x == p.width - 1)
        if abs(dy) + abs(dx) != 1:
            continue
        n = p.width if dy else p.height
        k = x if dy else y
        radius = min(k, n - 1 - k) if kind == 2 else 0
        if kind > 0:
            dy, dx = -dy, -dx
        for r, c in _ray(g.a, p.top + y, p.left + x, dy, dx):
            for j in range(-radius, radius + 1):
                v, u = r + abs(dx) * j, c + abs(dy) * j
                if g.a[v, u] == bg:
                    out[v, u] = marker if j == 0 else other
    return out


def _corner_motion(g, bg, marker):
    if marker == bg:
        return None
    parts = g.parts(bg, False, False)
    if len(parts) != 1:
        return None
    p = parts[0]
    colors = [c for c in g.colors if c not in (bg, marker)]
    if len(colors) != 1 or p.box != p.area or min(p.width, p.height) < 2:
        return None
    out = g.a.copy()
    paint = colors[0]
    out[p.rect] = paint
    for y, x in np.argwhere(p.crop == marker):
        dy = int(y == p.height - 1) - int(y == 0)
        dx = int(x == p.width - 1) - int(x == 0)
        for i in range(1, max(g.a.shape)):
            a, b = p.top + dy * i, p.left + dx * i
            if (
                not (dy or dx)
                or a >= g.h
                or b >= g.w
                or a + p.height <= 0
                or b + p.width <= 0
            ):
                break
            out[max(0, a) : a + p.height, max(0, b) : b + p.width] = paint
    return out


def _extend_markers(s):
    if s.found or not s.same or not 3 <= len(s.first.colors) <= 5:
        return
    for _, role in s.backgrounds():
        for _, marker in s.backgrounds(True):
            if marker(s.first) == role(s.first):
                continue
            s.test(
                "motion",
                "Провести фигуру по направлению метки",
                lambda g, b=role, m=marker: _corner_motion(g, b(g), m(g)),
                3.4,
            )
            if not _changes(s, role):
                continue
            for k in range(3):
                s.test(
                    "line",
                    "Продлить метку на границе фигуры",
                    lambda g, b=role, m=marker, k=k: _through(g, b(g), m(g), k),
                    3.5,
                )


def extend(s):
    for rule in (
        _tally,
        _panels,
        _compose,
        _closed,
        _barrier,
        _stripes,
        _crosswalk,
        _axis_transfer,
        _spaces,
        _corners,
        _grids,
        _stencils,
        _prototypes,
        _examples,
        _periodic,
        _micro,
        _interior,
        _movement,
        _capacity,
        _learn_patches,
        _panorama,
        _symmetries,
        _project,
        _repeat_regions,
        _extend_markers,
    ):
        s.guard()
        rule(s)
