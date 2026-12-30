"""Bounded propagation and object-motion operators for previously unsolved grids.

Operators see one grid, candidate parameters and a background role, never an
answer. The caller verifies all parameters against the full demonstration set.
Changing route order cannot bypass verification.
"""

from __future__ import annotations

import itertools

import numpy as np

from .arc import _bounds, _counts, _d4, _runs

# Markers >= 10 are resolved by the existing demonstration-only color map.
BLANK = 10
ORIENTATIONS = ("сверху", "справа", "снизу", "слева")


def _lines(a, bg, direction, reaction, gap=0):
    """Advance particles from a boundary. Consume one row on every iteration."""
    m = _d4(a, direction)
    h, w = m.shape
    idx = np.flatnonzero(m[0] != bg)
    if not 1 <= len(idx) < w or h < 2:
        return None
    r = m.copy()
    for i in idx:
        x = int(i)
        color = m[0, x]
        for y in range(1, h):
            if m[y, x] != bg:
                if reaction == 0:
                    break
                if reaction == 1:
                    continue
                if reaction == 2:
                    color = m[y, x]
                    continue
                sign = 1 if reaction == 3 else -1
                if (
                    not 0 <= x + sign < w
                    or m[y - 1, x + sign] != bg
                    or m[y, x + sign] != bg
                ):
                    break
                x += sign
                r[y - 1, x] = color
            if y % (gap + 1) == 0:
                r[y, x] = color
    return _d4(r, -direction % 4)


def _zigzag(a, bg, facing, step):
    m = _d4(a, facing)
    h, w = m.shape
    p = np.argwhere(m != bg)
    if p.shape != (1, 2) or p[0, 0] not in (0, h - 1) or h < 3:
        return None
    y, x = map(int, p[0])
    dy = 1 if y == 0 else -1
    r = m.copy()
    color = m[y, x]
    while True:
        r[:, x] = color
        y += dy * (h - 1)
        dy = -dy
        if not 0 <= x + step < w:
            if step > 0:
                r[y, x + 1 :] = BLANK
            else:
                r[y, :x] = BLANK
            break
        begin, end = sorted((x, x + step))
        r[y, begin + 1 : end] = BLANK
        x += step
    return _d4(r, -facing % 4)


def _bounce(a, bg, reflect, copy):
    # A ray starts at the advancing end of a short diagonal. It reflects
    # at internal barriers. At a missing boundary it exits the grid.
    points = np.argwhere(a != bg)
    if len(points) < 2:
        return None
    h, w = a.shape
    r = a.copy()
    launched = 0
    for value in np.unique(a):
        if value == bg:
            continue
        coords = np.argwhere(a == value)
        if not 2 <= len(coords) <= min(h, w):
            continue
        dif = np.diff(coords, axis=0)
        dy, dx = map(int, dif[0])
        if dy != 1 or abs(dx) != 1 or not np.all(dif == dif[0]):
            continue
        for sign in (-1, 1):
            y, x = map(int, coords[-1 if sign == 1 else 0])
            sy, sx = dy * sign, dx * sign
            for _ in range(2 * max(h, w)):
                if not (0 <= y + sy < h and 0 <= x + sx < w):
                    break
                if a[y + sy, x + sx] != bg:
                    if not reflect:
                        break
                    if a[y + sy, x] != bg:
                        sy = -sy
                    elif a[y, x + sx] != bg:
                        sx = -sx
                    else:
                        break
                    if not (
                        0 <= y + sy < h and 0 <= x + sx < w and a[y + sy, x + sx] == bg
                    ):
                        break
                y += sy
                x += sx
                r[y, x] = value if copy else BLANK
                launched += 1
    return r if launched else None


def _fan(a, bg, rotation, alternate):
    g = _d4(a, rotation)
    if not np.any(g != bg) or g.shape[0] < 2:
        return None
    occupied = np.flatnonzero(np.any(g != bg, axis=1))
    if len(occupied) and occupied[0] != 0:
        return None
    r = g.copy()
    colors = _counts(g)
    colors[bg] = 0
    center = np.argmax(colors)
    for side in (-1, 1):
        for distance in range(1, g.shape[1]):
            src = g if side > 0 else g[:, ::-1]
            target = r if side > 0 else r[:, ::-1]
            seed = np.flatnonzero(src[0] != bg)
            last = int(seed[-1])
            if last + distance >= src.shape[1]:
                break
            h = int(np.count_nonzero(src[:, last] != bg)) - distance
            if h < 1:
                break
            target[:h, last + distance] = (
                BLANK if alternate and distance % 2 else center
            )
    return _d4(r, -rotation % 4)


def _wave(s, role):
    # All of these leave non-background cells of each example alone.
    if not _adds(s, role):
        return
    for rotation in range(4):
        g = _d4(s.first.a, rotation)
        if np.all(g[0] == role(s.first)):
            continue
        for kind in range(5):
            for gap in (0, 1) if kind < 2 else (0,):
                s.test(
                    "line",
                    "Продолжить лучи "
                    + ORIENTATIONS[rotation]
                    + (" с обходом препятствия" if kind >= 3 else ""),
                    lambda v, r=rotation, k=kind, d=gap: _lines(v.a, role(v), r, k, d),
                    3.6 + kind / 10 + gap / 9,
                )
        for step in (-2, 2, -3, 3):
            s.test(
                "line",
                "Обойти поле змейкой от метки",
                lambda v, r=rotation, d=step: _zigzag(v.a, role(v), r, d),
                3.8 + abs(step) / 10,
            )
        for alt in (False, True):
            s.test(
                "line",
                "Достроить ступени по длине исходной полосы",
                lambda v, r=rotation, f=alt: _fan(v.a, role(v), r, f),
                3.9,
            )
    for reflect in (False, True):
        for copy in (False, True):
            s.test(
                "line",
                "Продлить диагональ" + (" с отражением от преграды" if reflect else ""),
                lambda v, m=reflect, k=copy: _bounce(v.a, role(v), m, k),
                3.55 + reflect / 10,
            )


def _adds(s, role):
    return s.same and all(
        np.array_equal(g.a[g.a != role(g)], y[g.a != role(g)])
        for g, y in zip(s.observed, s.ys, strict=True)
    )


def _bridge(a, bg, axis, kind):
    src = a.T if axis else a
    out = src.copy()
    # A line can separate identical marks, or pass to a facing inner edge.
    any_gap = False
    above = np.vstack([np.zeros_like(src[:1], bool), src[:-1] != bg])
    below = np.vstack([src[1:] != bg, np.zeros_like(src[:1], bool)])
    for y, row in enumerate(src):
        items = _runs(row != bg)
        if len(items) < 2:
            continue
        for (_, left), (right, _) in itertools.pairwise(items):
            if kind == 0 and row[left - 1] != row[right]:
                continue
            if kind == 1 and not (
                above[y, left - 1]
                and below[y, left - 1]
                and above[y, right]
                and below[y, right]
            ):
                continue
            if kind == 2 and not (above[y, left - 1] or below[y, left - 1]):
                continue
            if kind == 3 and not (above[y, right] or below[y, right]):
                continue
            if kind == 4 and not (
                (above[y, left - 1] or below[y, left - 1])
                and (above[y, right] or below[y, right])
            ):
                continue
            out[y, left:right] = BLANK
            any_gap = True
    if not any_gap:
        return None
    return out.T if axis else out


def _frame_gaps(a, bg, per_color, inner, minimum):
    r = a.copy()
    groups = [a != bg] if not per_color else [a == c for c in np.unique(a) if c != bg]
    for mask in groups:
        rect = _bounds(mask)
        if rect is None:
            continue
        y, x, v, u = rect
        rows = mask.sum(1) >= minimum
        cols = mask.sum(0) >= minimum
        rr = np.zeros_like(mask)
        rr[y:v, [x, u - 1]] = True
        rr[[y, v - 1], x:u] = True
        if inner:
            rr[y:v, x:u] |= (
                (rows[y:v, None] & cols[x:u][None, :])
                if inner == 1
                else (rows[y:v, None] | cols[x:u][None, :])
            )
        r[rr & (a == bg)] = BLANK
    return r


def _span(s, role):
    if not _adds(s, role):
        return
    for axis in (0, 1):
        for kind in range(6):
            s.test(
                "line",
                "Соединить встречные края фигур "
                + ("по вертикали" if axis else "по горизонтали"),
                lambda v, a=axis, k=kind: _bridge(v.a, role(v), a, k),
                3.45 + kind / 8,
            )
    for color in (True, False):
        for inner, count in ((0, 2), (1, 2), (2, 2), (2, 3), (2, 4)):
            s.test(
                "box",
                "Замкнуть разорванный контур"
                + (" и достроить перемычки" if inner else ""),
                lambda v, c=color, h=inner, t=count: _frame_gaps(v.a, role(v), c, h, t),
                3.7 + inner / 5 + count / 10,
            )


def _stream(g, bg, policy, pen):
    """Project isolated pieces to the near side of a horizontal or vertical bar."""
    mask = g.a != bg
    solid_r = np.all(mask, axis=1)
    solid_c = np.all(mask, axis=0)
    if solid_r.any() == solid_c.any():
        return None
    axis = solid_c.any()
    grid = g.a.T if axis else g.a
    bands = _runs(solid_c if axis else solid_r)
    if not 1 <= len(bands) <= 6:
        return None
    lines = [(y, v, int(grid[y, 0])) for y, v in bands]
    if any(np.any(grid[y:v] != color) for y, v, color in lines):
        return None
    out = grid.copy()
    side = grid.copy()
    for y, v, _ in lines:
        side[y:v] = bg
    points = np.argwhere(side != bg)
    if len(points) == 0 or len(points) > 48:
        return None
    if not pen or pen == 3:
        out[side != bg] = bg
    for py, px in points:
        color = int(grid[py, px])

        def order(line, row=py):
            yy, vv, _ = line
            return max(yy - row, row - (vv - 1))

        candidates = [t for t in lines if policy != 1 or t[2] == color]
        if not candidates:
            if policy == 1:
                out[py, px] = bg
                continue
            return None
        start, end, ink = min(candidates, key=order)
        dy = 1 if py < start else -1
        stop = start - 1 if dy > 0 else end
        if not 0 <= stop < len(grid):
            return None
        if not pen:
            out[stop, px] = ink if policy != 2 else color
        elif pen == 1:
            out[min(py, stop) : max(py, stop) + 1, px] = color
        elif pen == 2:
            center = stop + dy
            if (
                start + 1 != end
                or not 0 < px < grid.shape[1] - 1
                or not 0 < center < len(grid) - 1
            ):
                return None
            out[min(py, stop) : max(py, stop) + 1, px] = color
            out[center - 1 : center + 2, px - 1 : px + 2] = ink
            out[center, px] = color
        elif pen == 3:
            while 0 <= stop < len(grid) and out[stop, px] != bg:
                stop -= dy
            if not 0 <= stop < len(grid):
                return None
            out[stop, px] = ink
    return out.T if axis else out


def _retract(g, bg, diag, every, recolor):
    """Pull off-axis objects to the nearest full line of matching color."""
    groups = g.parts(bg, diag, True)
    walls = [
        p for p in groups if p.area == p.box and (p.height == g.h or p.width == g.w)
    ]
    parts = [p for p in groups if all(p is not w for w in walls)]
    if not walls or not 1 <= len(parts) <= 48:
        return None
    out = g.a.copy()
    for p in parts:
        out[p.rect][p.mask] = bg
    for p in parts:
        options = []
        for w in walls:
            if w.color != p.color and not every:
                continue
            if w.height == g.h:
                dx = w.left - p.right if p.right <= w.left else w.right - p.left
                dy = 0
            else:
                dy = w.top - p.bottom if p.bottom <= w.top else w.bottom - p.top
                dx = 0
            options.append((dy, dx, w.color))
        if not options:
            continue
        dy, dx, target = min(options, key=lambda t: abs(t[0]) + abs(t[1]))
        y, x = p.top + dy, p.left + dx
        if not (0 <= y <= g.h - p.height and 0 <= x <= g.w - p.width):
            return None
        dest = out[y : y + p.height, x : x + p.width]
        if np.any(dest[p.mask] != bg):
            return None
        dest[p.mask] = target if recolor else p.color
    return out


def _contact(g, bg, diag, axis, how):
    """Move rigid monochrome parts towards the largest body along one axis."""
    bodies = g.parts(bg, diag, True)
    if not 2 <= len(bodies) <= 24:
        return None
    target = max(bodies, key=lambda p: p.area)
    out = g.a.copy()
    pending = [p for p in bodies if p is not target]
    for p in pending:
        out[p.rect][p.mask] = bg
    for p in pending:
        ry = target.top + target.bottom - p.top - p.bottom
        rx = target.left + target.right - p.left - p.right
        vertical = axis == 1 or (axis == 2 and abs(ry) > abs(rx))
        dy = int(np.sign(ry)) if vertical else 0
        dx = int(np.sign(rx)) if not vertical else 0
        if dy == dx == 0:
            return None
        y, x = p.top, p.left
        moved = 0
        while 0 <= y + dy <= g.h - p.height and 0 <= x + dx <= g.w - p.width:
            view = out[y + dy : y + dy + p.height, x + dx : x + dx + p.width]
            if np.any(view[p.mask] != bg):
                break
            y, x = y + dy, x + dx
            moved += 1
        if how:
            if not moved:
                return None
            y, x = y - dy, x - dx
        out[y : y + p.height, x : x + p.width][p.mask] = p.color
    return out


def _move(s, role):
    if not s.same:
        return
    g = s.first
    mask = g.a != role(g)
    if np.any(mask.all(0)) or np.any(mask.all(1)):
        for policy, pen in ((0, 0), (1, 0), (2, 0), (0, 1), (0, 2), (0, 3)):
            s.test(
                "motion",
                "Спроецировать метки на ближайшую полосу"
                + (" своего цвета" if policy == 1 else ""),
                lambda v, q=policy, t=pen: _stream(v, role(v), q, t),
                3.35 + pen / 8 + policy / 10,
            )
        for diag in (False, True):
            for any_color in (False, True):
                for recolor in (False, True):
                    s.test(
                        "motion",
                        "Подтянуть фигуры к цветной линии",
                        lambda v, a=any_color, b=recolor, d=diag: _retract(
                            v, role(v), d, a, b
                        ),
                        3.45 + any_color / 9 + recolor / 9,
                    )
    if not np.array_equal(g.counts, _counts(s.out)):
        return
    for diag in (False, True):
        for axis in (2, 0, 1):
            for extra in (0, 1):
                s.test(
                    "motion",
                    "Сдвинуть фигуры к самому большому объекту"
                    + (" с зазором" if extra else ""),
                    lambda v, d=diag, k=axis, e=extra: _contact(v, role(v), d, k, e),
                    3.4 + extra / 8,
                    paint=False,
                )


def _reflect(g, bg, axis, pivot, side, add):
    ink = g.a != bg
    bb = _bounds(ink)
    if bb is None:
        return None
    a = g.a.T if axis else g.a
    ry, rx = np.nonzero(a != bg)
    center = (int(rx.min()) + int(rx.max())) if pivot == 0 else a.shape[1] - 1
    if pivot in (2, 3):
        v = np.count_nonzero(a != bg, axis=0)
        candidates = np.flatnonzero(v == v.max())
        center = 2 * int(candidates[-1 if pivot == 3 else 0])
    xx = center - rx
    keep = (xx >= 0) & (xx < a.shape[1])
    if side:
        keep &= (xx - rx) * side > 0
    yy = ry[keep]
    dest = xx[keep]
    copy = a[yy, dest] == bg
    out = a.copy()
    color = BLANK if add else a[yy[copy], rx[keep][copy]]
    out[yy[copy], dest[copy]] = color
    return out.T if axis else out


def _outer(g, bg, metric, step, kind):
    a = g.a
    idx = np.argwhere(a != bg)
    if not 1 <= len(idx) <= 10:
        return None
    r, c = np.indices(a.shape)
    vy, vx = idx.T
    dy = np.abs(r[None] - vy[:, None, None])
    dx = np.abs(c[None] - vx[:, None, None])
    distance = (dy + dx, np.maximum(dy, dx), np.minimum(dy, dx))[metric]
    nearest = distance.argmin(0)
    d = distance.min(0)
    out = a.copy()
    assign = (d % step == 0) & (a == bg)
    if kind == 1:
        assign &= np.sum(distance == d[None], axis=0) == 1
    out[assign] = a[vy, vx][nearest[assign]]
    return out


def _mirrors(s, role):
    if not _adds(s, role):
        return
    for axis in (0, 1):
        for pivot in range(4):
            for side in (0, 1, -1):
                for add in (False, True):
                    s.test(
                        "symmetry",
                        "Достроить отражение" + (" новым цветом" if add else ""),
                        lambda v, a=axis, p=pivot, c=side, n=add: _reflect(
                            v, role(v), a, p, c, n
                        ),
                        3.35 + pivot / 9 + abs(side) / 6 + add / 8,
                    )
    if np.count_nonzero(s.first.a != role(s.first)) <= 10:
        for metric in range(3):
            for step in (1, 2, 3):
                for kind in (0, 1):
                    s.test(
                        "period",
                        "Распространить цвет от ближайших меток с заданным шагом",
                        lambda v, m=metric, d=step, k=kind: _outer(v, role(v), m, d, k),
                        3.65 + step / 12,
                    )


def _front(g, bg, mode):
    a = g.a
    ink = a != bg
    groups = g.parts(bg, True, False)
    if not 1 <= len(groups) <= 32:
        return None
    out = a.copy()
    for p in groups:
        dy, dx = p.height, p.width
        if dy != dx or p.area != dy * dx // 2 or dy % 2 or dy < 2:
            return None
        size = dy // 2
        if p.mask[0, 0] != p.mask[-1, -1] or p.mask[0, -1] == p.mask[0, 0]:
            return None
        ys = np.arange(-size, dy + size) + p.top
        xs = np.arange(-size, dx + size) + p.left
        a0 = ys[:, None] - p.top + size
        a1 = xs[None, :] - p.left + size
        valid = (a0 < size) | (a0 >= 3 * size)
        other = (a1 < size) | (a1 >= 3 * size)
        center = (a0 < 2 * size) == (a1 < 2 * size)
        mask = valid & other & (center != p.mask[0, 0])
        if mode == 1:
            mask = valid & other
        if mode == 2:
            mask = valid & other & (center == p.mask[0, 0])
        row, col = np.nonzero(mask)
        iy, ix = ys[row], xs[col]
        tmp = (iy >= 0) & (ix >= 0) & (iy < g.h) & (ix < g.w)
        out[iy[tmp], ix[tmp]] = BLANK
    out[ink] = a[ink]
    return out


def _center(g, bg, diagonal):
    # A compound shape supplies the meaning of a separated marker.
    source = g.parts(bg, diagonal, False)
    if not 2 <= len(source) <= 35:
        return None
    samples = {}
    singles = []
    for p in source:
        if p.area == 1:
            singles.append(p)
            continue
        if not 1 < p.area <= 49 or p.height % 2 != 1 or p.width % 2 != 1:
            return None
        i, j = p.height // 2, p.width // 2
        color = int(p.crop[i, j])
        if not p.mask[i, j] or color == bg:
            return None
        if color in samples:
            return None
        samples[color] = (p, i, j)
    if not samples or not singles:
        return None
    out = g.a.copy()
    for p in singles:
        if p.color not in samples:
            continue
        sample, y, x = samples[p.color]
        r, c = p.top - y, p.left - x
        if r < 0 or c < 0 or r + sample.height > g.h or c + sample.width > g.w:
            return None
        target = out[r : r + sample.height, c : c + sample.width]
        if np.any((target != bg) & (target != sample.crop) & sample.mask):
            return None
        target[sample.mask] = sample.crop[sample.mask]
    return out


def _patch(s, role):
    if not _adds(s, role):
        return
    for mode in range(3):
        s.test(
            "stamp",
            "Достроить углы в масштабе соседних диагоналей",
            lambda v, m=mode: _front(v, role(v), m),
            4.1,
        )
    for diag in (True, False):
        s.test(
            "stamp",
            "Поставить образец на метку цвета его центра",
            lambda v, d=diag: _center(v, role(v), d),
            3.65,
            paint=False,
        )


def _bracket(g, bg, axis, side):
    """Refer to a rectangular frame from four detached outside landmarks."""
    parts = g.parts(bg, False, True)
    frames = [p for p in parts if p.area > 1]
    pts = [p for p in parts if p.area == 1]
    if len(frames) != 1 or not pts or len(pts) > 40:
        return None
    p = frames[0]
    y, x, v, u = p.top, p.left, p.bottom, p.right
    out = g.a.copy()
    if axis == 0:
        y0 = max((q.top + 1 for q in pts if q.top < y), default=-1)
        y1 = min((q.top for q in pts if q.top >= v), default=-1)
        x0 = max((q.left + 1 for q in pts if q.left < x), default=-1)
        x1 = min((q.left for q in pts if q.left >= u), default=-1)
        if min(y0, x0) < 0 or y1 < y or x1 < x:
            return None
        out[y0:y1, [x0, x1 - 1]] = p.color
        out[[y0, y1 - 1], x0:x1] = p.color
    else:
        for q in pts:
            cy, cx = q.top, q.left
            if cy not in (y + 1, v - 2) or cx not in (x + 1, u - 2):
                return None
            yy = v if (cy == y + 1) == side else y - 1
            xx = u if (cx == x + 1) == side else x - 1
            if not (0 <= yy < g.h and 0 <= xx < g.w):
                return None
            out[cy, cx] = bg
            out[yy, xx] = q.color
    return out


def _enclosed(g, bg, allow_open, max_length):
    # A monochrome box on an edge can be open on the outside only.
    components = g.parts(-1, False, True)
    out = g.a.copy()
    for p in components:
        if p.color != bg or p.box != p.area or p.border and not allow_open:
            continue
        if max_length and max(p.height, p.width) > max_length:
            continue
        y, x, v, u = p.top, p.left, p.bottom, p.right
        count = (y > 0) + (x > 0) + (v < g.h) + (u < g.w)
        if count < 3:
            continue
        if p.border:
            if y == 0 and v + 1 < g.h and (x == 0 or u == g.w):
                continue
            if (x == 0 or u == g.w) and (p.width > p.height + 1):
                continue
            if (y == 0 or v == g.h) and (p.height > p.width + 1):
                continue
        out[p.rect] = BLANK
    return out


def _joint(g, bg, diag, kind):
    """Join adjacent aligned spans without ever crossing a protected pair."""
    parts = g.parts(bg, diag, True)
    if not 2 <= len(parts) <= 56:
        return None
    result = g.a.copy()
    for p in parts:
        choices = []
        for other in parts:
            if p is other or p.color != other.color:
                continue
            begin = max(p.top, other.top)
            end = min(p.bottom, other.bottom)
            if begin >= end or p.right >= other.left:
                continue
            choices.append((other.left - p.right, other.left, begin, end))
        if not choices:
            continue
        for _, x, y, v in sorted(choices)[: 1 if kind else len(choices)]:
            available = g.a[y:v, p.right : x]
            if np.all(available == bg):
                result[y:v, p.right : x] = BLANK
    return result


def _containers(s, role):
    if not s.same:
        return
    if _adds(s, role):
        s.test(
            "box",
            "Связать внешние метки общей рамкой",
            lambda g: _bracket(g, role(g), 0, False),
            3.8,
        )
        for open_side in (False, True):
            for limit in (0, 3, 5):
                s.test(
                    "holes",
                    "Заполнить прямоугольные полости"
                    + (" у края" if open_side else ""),
                    lambda g, o=open_side, n=limit: _enclosed(g, role(g), o, n),
                    3.6 + open_side / 5 + int(limit > 0) / 4,
                )
        for diagonal in (True, False):
            for nearest in (True, False):
                s.test(
                    "line",
                    "Соединить фигуры через свободный промежуток",
                    lambda g, d=diagonal, n=nearest: _joint(g, role(g), d, n),
                    3.65,
                )
    for other in (True, False):
        s.test(
            "motion",
            "Перенести угловые метки за контур" + (" с поворотом" if other else ""),
            lambda g, r=other: _bracket(g, role(g), 1, r),
            3.8,
            paint=False,
        )


def _chase(g, bg, axis):
    """Slide a rectangular body along its own narrow handle to the other object."""
    src = g.a.T if axis else g.a
    active = [c for c in g.colors if c != bg]
    if len(active) != 2:
        return None
    for color in active:
        p = src == color
        blocks = _runs(p.any(axis=1))
        if len(blocks) != 1:
            continue
        top, bottom = blocks[0]
        ranges = _runs(np.any(p[top:bottom], axis=0))
        if len(ranges) != 1:
            continue
        left, right = ranges[0]
        wide = np.all(p[:, left:right], axis=1)
        sl = _runs(wide)
        if len(sl) != 1 or wide.sum() == bottom - top:
            continue
        y, v = sl[0]
        if y != top and v != bottom:
            continue
        height = v - y
        row = top if v == bottom else bottom - height
        out = src.copy()
        out[p] = bg
        if not np.all(out[row : row + height, left:right] == bg):
            return None
        out[row : row + height, left:right] = color
        return out.T if axis else out
    return None


def _cover(g, bg, swap):
    # A colored dot and a block describe a channel. Extend it in the
    # direction of a side on which the dot is the only different mark.
    parts = g.parts(bg, False, False)
    if not 1 <= len(parts) <= 16:
        return None
    out = g.a.copy()
    for p in parts:
        if p.area != p.box or p.colors != 2:
            return None
        colors = _counts(p.crop)
        center = int(np.argmax(colors))
        markers = np.argwhere(p.crop != center)
        if len(markers) != 1:
            return None
        for rot in range(4):
            patch = _d4(p.crop, rot)
            idx = np.flatnonzero(patch[0] != center)
            if not len(idx):
                continue
            col = int(idx[0])
            if not 0 < col < patch.shape[1] - 1:
                return None
            base = _d4(out, rot)
            y, x, _, _ = _bounds(_d4(_box(g, p), rot))
            left = x + col - 1
            if np.any(base[:y, left : left + 3] != bg):
                return None
            base[:y, left : left + 3] = center
            base[:y, left + 1] = patch[0, col] if not swap else BLANK
            break
        else:
            return None
    return out


def _box(g, p):
    mask = np.zeros_like(g.a, bool)
    mask[p.rect] = True
    return mask


def _mirror_side(g, bg, turn):
    colors = [c for c in g.colors if c != bg]
    if len(colors) != 2:
        return None
    wings = _counts(g.a)
    i = min(colors, key=lambda c: wings[c])
    dashed = g.a == i
    if not dashed.any():
        return None
    k = np.argwhere(dashed)
    if (
        turn
        and not np.all(k[:, 1] == k[0, 1])
        or not turn
        and not np.all(k[:, 0] == k[0, 0])
    ):
        return None
    at = int(k[0, 1] if turn else k[0, 0])
    src = g.a.T if turn else g.a
    out = src.copy()
    for r, c in np.argwhere((src != bg) & (src != i)):
        v = 2 * at - int(r)
        if not 0 <= v < len(src):
            return None
        out[v, c] = src[r, c]
    ink = next(c for c in colors if c != i)
    out[out == i] = ink
    return out.T if turn else out


def _endpoints(s, role):
    if not s.same:
        return
    if _adds(s, role):
        for alt in (False, True):
            s.test(
                "line",
                "Вытянуть полосу от боковой метки",
                lambda g, b=alt: _cover(g, role(g), b),
                3.7,
            )
    if len(s.first.colors) != 3:
        return
    for axis in (0, 1):
        s.test(
            "motion",
            "Сдвинуть прямоугольник вдоль его ручки",
            lambda g, a=axis: _chase(g, role(g), a),
            3.95,
            paint=False,
        )
        s.test(
            "symmetry",
            "Отразить фигуру относительно цветной метки",
            lambda g, a=axis: _mirror_side(g, role(g), a),
            3.75,
        )


def _repeat(g, bg, axis, align):
    # Extend a whole band to the opposite side. Partial bands can leave
    # the frame while the cells on the original grid remain intact.
    src = g.a.T if axis else g.a
    spans = _runs(np.any(src != bg, axis=1))
    if len(spans) != 1:
        return None
    y, v = spans[0]
    if v - y < 2 or v - y >= len(src):
        return None
    period = v - y + align
    out = src.copy()
    for k in range(len(src)):
        row = (k - y) % period
        if row < v - y:
            out[k] = src[y + row]
    return out.T if axis else out


def _copy_band(g, bg, rotation):
    src = _d4(g.a, rotation)
    runs = _runs(np.any(src != bg, axis=1))
    if len(runs) < 2:
        return None
    y, v = runs[0]
    sample = src[y:v]
    out = src.copy()
    for a, b in runs[1:]:
        rows = src[a:b]
        # Match a prefix even when a final diagonal is missing.
        filled = int(np.max(np.nonzero(rows != bg)[1]))
        if b - a > v - y or a + (v - y) > len(src):
            return None
        expected = src[a : a + v - y, : filled + 1]
        if not np.array_equal(expected, sample[:, : filled + 1]):
            return None
        active = sample[:, filled + 1 :] != bg
        out[a : a + v - y, filled + 1 :][active] = BLANK
    return _d4(out, -rotation % 4)


def _stripe(s, role):
    if not _adds(s, role):
        return
    for rotation in range(4):
        s.test(
            "tile",
            "Завершить полосы по первому полному образцу",
            lambda g, r=rotation: _copy_band(g, role(g), r),
            3.65,
        )
    for axis in range(2):
        for gap in range(4):
            s.test(
                "period",
                "Повторить полосу в обе стороны",
                lambda g, a=axis, d=gap: _repeat(g, role(g), a, d),
                3.75 + gap / 10,
            )


def _compress(g, bg, axis, ignore):
    src = g.a.T if axis else g.a
    out = []
    for row in src:
        colors = _counts(row)
        colors[bg] = 0
        if ignore >= 0:
            colors[ignore] = 0
        if colors.max():
            out.append(np.argmax(colors))
    if not 1 <= len(out) <= 30:
        return None
    a = np.broadcast_to(np.array(out, dtype=np.uint8)[:, None], (len(out), len(out)))
    return a.T if axis else a


def _prototype_mask(g, bg, diag, full):
    groups = g.parts(bg, diag, False)
    if len(groups) < 2:
        return None
    sample = max(groups, key=lambda p: p.colors)
    if sample.colors < 2:
        return None
    crop = sample.crop
    if max(crop.shape) > 12:
        return None
    if full:
        rect = _bounds((g.a != bg) & ~_box(g, sample))
        if not rect:
            return None
        y, x, v, u = rect
        mask = g.a[y:v, x:u] != bg
        h, w = crop.shape
        if mask.shape[0] % h or mask.shape[1] % w:
            return None
        mask = mask.reshape(h, mask.shape[0] // h, w, -1).any((1, 3))
        return np.where(mask, crop, bg)
    mask = np.zeros_like(crop, bool)
    for p in groups:
        if p is sample or p.height % crop.shape[0] or p.width % crop.shape[1]:
            continue
        small = p.mask.reshape(
            crop.shape[0], p.height // crop.shape[0], crop.shape[1], -1
        )
        mask |= small.any((1, 3))
    return np.where(mask, crop, bg)


def _compressors(s, role):
    if s.same:
        return
    if s.out.shape[0] == s.out.shape[1]:
        for _, ignore in s.backgrounds(True):
            for axis in (0, 1):
                s.test(
                    "count",
                    "Свести ряды к цветам в порядке появления",
                    lambda g, i=ignore, a=axis: _compress(g, role(g), a, i(g)),
                    4.25,
                )
    for diag in (False, True):
        for full in (True, False):
            s.test(
                "sample",
                "Уменьшить маску до размера образца",
                lambda g, d=diag, m=full: _prototype_mask(g, role(g), d, m),
                3.9,
                paint=False,
            )


OPERATORS = (
    _span,
    _wave,
    _move,
    _mirrors,
    _patch,
    _containers,
    _endpoints,
    _stripe,
    _compressors,
)


def explore(s, order=None):
    if s.found or len(s.observed) < 2 or sum(y.size for y in s.ys) > 6000:
        return None
    for j in range(len(OPERATORS)) if order is None else order:
        if s.same == (j == 8):
            continue
        s.guard()
        for _, role in s.backgrounds():
            OPERATORS[j](s, role)
        if s.found:
            return j
    return None
