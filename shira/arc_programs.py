"""Fit short, action-based descriptions of local grid edits with integer masks.

Each literal is an observable property of a cell. Each action proposes a value
such as "nearest color up" or "most frequent foreground color in this row".
We require evidence on multiple demonstrations, then verify the complete result.
"""

from __future__ import annotations

import numpy as np

from .arc import EIGHT, _bounds, _mode, _pixel_predicates, _visible


def _bits(a):
    return int.from_bytes(np.packbits(a, bitorder="little").tobytes(), "little")


def _scene(g, bg, colors):
    a = g.a
    r, c = np.indices(a.shape)
    fg = a != bg
    active = [v for v in g.freq if v != bg]
    palettes = [active[0], active[-1]] if active else [bg, bg]
    actions = [bg, *palettes]
    masks = list(_pixel_predicates(g, bg, colors))
    masks.extend((a == palettes[0], a == palettes[1]))
    # First/last and most frequent mark on a row or column.
    for axis in (0, 1):
        grid = a.T if axis else a
        present = grid != bg
        begin = present.argmax(1)
        end = grid.shape[1] - 1 - present[:, ::-1].argmax(1)
        start = np.take_along_axis(grid, begin[:, None], 1)
        stop = np.take_along_axis(grid, end[:, None], 1)
        typical = np.array(
            [_mode(row[row != bg]) if (row != bg).any() else bg for row in grid]
        )[:, None]
        for value in (start, stop, typical):
            actions.append(value.T if axis else value)
        pos = np.arange(grid.shape[1])[None, :]
        count = present.sum(1, keepdims=True)
        flags = (
            pos < begin[:, None],
            pos > end[:, None],
            2 * pos == begin[:, None] + end[:, None],
            count == 1,
            count >= 3,
            count == count.max(),
            count >= grid.shape[1] // 2,
            (start == stop) & (start != bg),
            start == typical,
            stop == typical,
            ((pos - begin[:, None]) % 2) == 0,
        )
        masks.extend(x.T if axis else x for x in flags)
    rays = _visible(g, bg)
    actions.extend(rays)
    actions.extend((a[::-1], a[:, ::-1], a[::-1, ::-1]))
    for dy, dx in EIGHT:
        neighbor = np.roll(a, (-dy, -dx), axis=(0, 1))
        neighbor[(r + dy < 0) | (r + dy >= g.h) | (c + dx < 0) | (c + dx >= g.w)] = bg
        actions.append(neighbor)
        masks.extend((neighbor == palettes[0], neighbor == palettes[-1]))
    for source in [fg, *(a == v for v in palettes)]:
        bb = _bounds(source)
        if bb is None:
            masks.extend([False] * 9)
            continue
        y, x, v, u = bb
        inside = (r >= y) & (r < v) & (c >= x) & (c < u)
        edge = (r == y) | (r == v - 1) | (c == x) | (c == u - 1)
        masks.extend(
            [
                inside,
                edge,
                inside & edge,
                inside & ~edge,
                2 * r == y + v - 1,
                2 * c == x + u - 1,
                (r >= y) & (r < v),
                (c >= x) & (c < u),
                ((r == y) | (r == v - 1)) & ((c == x) | (c == u - 1)),
            ]
        )
    # Per-region and directional predicates independent of absolute size.
    for axis in (0, 1):
        grid = a.T if axis else a
        ink = grid != bg
        xs = np.indices(grid.shape)[1]
        left = np.maximum.accumulate(np.where(ink, xs, -31), 1)
        right = np.minimum.accumulate(np.where(ink, xs, 62)[:, ::-1], 1)[:, ::-1]
        extent = (left >= 0) & (right < grid.shape[1]) & ~ink
        mid = left + right
        gaps = right - left - 1
        adjacent = ink & (
            ((xs > 0) & np.roll(ink, 1, axis=1))
            | ((xs + 1 < grid.shape[1]) & np.roll(ink, -1, axis=1))
        )
        strict = (
            extent
            & (np.take_along_axis(adjacent, left % grid.shape[1], 1))
            & (np.take_along_axis(adjacent, right % grid.shape[1], 1))
        )
        for m in (
            extent,
            strict,
            extent & (2 * xs == mid),
            extent & (2 * xs < mid),
            extent & (2 * xs > mid),
            extent & (gaps % 2 == 1),
            extent & (gaps == 1),
            extent & (gaps <= 2),
            extent & (gaps <= 3),
            extent & (gaps * 2 < grid.shape[1]),
        ):
            masks.append(m.T if axis else m)
    groups = g.parts(-1, False, True)
    if len(groups) <= 96:
        feats = np.zeros((15, *a.shape), bool)
        empty = [p for p in groups if p.color == bg]
        biggest = max((p.area for p in empty), default=0)
        for p in groups:
            y, x, v, u = p.top, p.left, p.bottom, p.right
            local = feats[:, p.rect[0], p.rect[1]]
            local[:9, p.mask] = np.asarray(
                (
                    p.border,
                    p.area == 1,
                    p.area == 2,
                    p.area == p.box,
                    p.height > p.width,
                    p.height >= 3,
                    p.width >= 3,
                    p.area == biggest,
                    p.area % 2,
                ),
                bool,
            )[:, None]
            if p.color == bg:
                continue
            local[9] = True
            local[10, 1:-1, 1:-1] = True
            feats[11, y:v] = True
            feats[12, :, x:u] = True
            if p.height % 2:
                feats[13, (y + v) // 2] = True
            if p.width % 2:
                feats[14, :, (x + u) // 2] = True
        masks.extend(feats)
    else:
        masks.extend([False] * 15)
    actions.extend(range(10))

    # Flatten consistent feature columns, preserving implicit constants.
    def matrix(values, dtype):
        result = np.empty((len(values), *a.shape), dtype)
        flat = result.reshape(len(values), -1)
        for index, value in enumerate(values):
            if isinstance(value, np.ndarray) and value.ndim == 1:
                flat[index] = value
            else:
                result[index] = value
        return flat

    return matrix(masks, bool), matrix(actions, np.uint8)


def _pick(s, sets, destination, observed, origins):
    count = len(destination)
    full = (1 << count) - 1
    edited = _bits(observed != destination)
    # Outputs are programmed per action, not memorized from positions.
    origins = origins.tolist()

    # Distinct demonstration blocks are contiguous; compare both extremes.
    def enough(ch):
        if ch.bit_count() < 2:
            return False
        first = (ch & -ch).bit_length() - 1
        return origins[first] != origins[ch.bit_length() - 1]

    if not enough(edited):
        return None
    inputs = np.column_stack([m for m, _ in sets])
    filters = {}
    for i, flag in enumerate(inputs):
        value = _bits(flag)
        if value in (0, full):
            continue
        for mask, sign in ((value, 1), (value ^ full, -1)):
            if enough(mask & edited):
                filters.setdefault(mask, sign * (i + 1))
    patterns = list(filters.items())
    acts = np.column_stack([a for _, a in sets])
    # Merge actions with identical truth tables on the demonstrations.
    # Prefer relative colors and axes to fixed palette indices.
    valid = {}
    for j, a in enumerate(acts):
        pass_mask = _bits(a == destination)
        coverage = pass_mask & edited
        if enough(coverage) and pass_mask not in valid:
            valid[pass_mask] = j
    if not valid:
        return None
    accessible = 0
    for pass_mask in valid:
        accessible |= pass_mask
    if accessible & edited != edited:
        return None
    options = {}

    def add(candidate, clauses, action):
        if not candidate or candidate in options or not enough(candidate):
            return
        options[candidate] = (clauses, action)

    for pass_mask, action in valid.items():
        s.guard()
        good = pass_mask & edited
        bad = full ^ pass_mask
        for mask, literal in patterns:
            inside = good & mask
            if not mask & bad:
                add(inside, (literal,), action)
    if edited not in options:
        # Conjunctions supported in at least two demonstrations.
        for pass_mask, action in valid.items():
            s.guard()
            good = pass_mask & edited
            bad = full ^ pass_mask
            useful = []
            seen = set()
            for value, literal in patterns:
                mask = value & good
                conflict = value & bad
                if not conflict or not enough(mask) or (mask, conflict) in seen:
                    continue
                seen.add((mask, conflict))
                useful.append((mask, conflict, literal))
            useful.sort(key=lambda row: row[1].bit_count() / row[0].bit_count())
            for i, (gi, bi, li) in enumerate(useful[:16]):
                if i % 12 == 0:
                    s.guard()
                for gj, bj, lj in useful[i + 1 :]:
                    if not bi & bj and gi & gj:
                        add(gi & gj, (li, lj), action)
    # A short greedy set cover. Every admissible clause alone is harmless
    # on all demonstrations, even outside the cells it explains.
    groups = []
    remaining = edited
    while remaining and options and len(groups) < 5:
        mask = max(
            options,
            key=lambda x: (remaining & x).bit_count() / (len(options[x][0]) + 0.6),
        )
        if not (remaining & mask):
            break
        groups.append(options.pop(mask))
        remaining &= ~mask
    return None if remaining else groups


def learn(s, *, verify=True):
    """Only callable on abstentions after the deterministic grammar."""
    if s.found or not s.same or len(s.ys) < 2 or sum(y.size for y in s.ys) > 6000:
        return
    destination = np.concatenate([y.ravel() for y in s.ys])
    observed = np.concatenate([g.a.ravel() for g in s.observed])
    origins = np.repeat(np.arange(len(s.ys)), [y.size for y in s.ys])
    colors = sorted({c for g in s.observed for c in g.colors})
    for _, role in s.backgrounds():
        s.guard()

        def features(g, role=role):
            s.guard()
            return g.get(("sparse", role(g)), lambda: _scene(g, role(g), colors))

        table = [features(g) for g in s.observed]
        rules = _pick(s, table, destination, observed, origins)
        if not rules:
            continue

        def apply(g, f=features, rules=rules):
            conditions, actions = f(g)
            chosen = np.full(g.a.size, -1, int)
            for predicates, action in rules:
                mask = np.ones(g.a.size, bool)
                for p in predicates:
                    mask &= conditions[abs(p) - 1] == (p > 0)
                color = actions[action]
                if np.any(mask & (chosen >= 0) & (chosen != color)):
                    return None
                chosen[mask] = color[mask]
            return np.where(
                chosen.reshape(g.a.shape) < 0, g.a, chosen.reshape(g.a.shape)
            ).astype(np.uint8)

        # Relearn on n-1 examples. Veto a contradictory supported program.
        # Missing support on the smaller fold is inconclusive.
        stable = True
        if verify and 3 <= len(table) <= 6:
            for left, g in enumerate(s.observed):
                subset = origins != left
                other = _pick(
                    s,
                    table[:left] + table[left + 1 :],
                    destination[subset],
                    observed[subset],
                    origins[subset],
                )
                if other is None:
                    continue
                replay = apply(g, rules=other)
                if replay is None or not np.array_equal(replay, s.ys[left]):
                    stable = False
                    break
        if not stable:
            continue
        s.test(
            "local",
            "Выбрать краску по согласованным условиям",
            apply,
            4 + 0.3 * len(rules),
            paint=False,
        )
