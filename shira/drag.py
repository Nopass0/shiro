"""RGB-only proposals for Shiro's local drag-and-drop exercise.

No OS input, text interpretation, UIA coordinates or game metadata. The host
must separately check the selected window, the user's approval, the current
frame and cancellation before performing any proposed movement.
"""

from __future__ import annotations

import base64
import hashlib
import math
import struct
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .ground import BLOCKED
from .ocr import session

SIDE = 32
# Visible UI styles, independent of item identity or destination.
FRAMES = {
    "source": (72, 165, 245),
    "free": (148, 162, 184),
    "placed": (72, 197, 144),
    "reference": (242, 189, 86),
}


class _Stop(Exception):
    def __init__(self, reason, text, blocked=False):
        self.reason = reason
        self.text = text
        self.status = "blocked" if blocked else "ask"
        super().__init__(text)


def _check(cancel):
    if cancel():
        raise _Stop("cancelled", "Перетаскивание остановлено.", True)


def _identity(screen):
    if (
        not isinstance(screen, dict)
        or screen.get("protected", True) is not False
        or screen.get("focus") == "password"
    ):
        raise _Stop("protected", "Выбери доступное окно упражнения.", True)
    win = screen.get("win")
    if not isinstance(win, dict) or not all(
        type(win.get(k)) is int and win[k] > 0 for k in ("handle", "pid")
    ):
        raise _Stop("window", "Выбери окно упражнения заново.", True)
    if BLOCKED.search(str(win.get("app", "")) + " " + str(win.get("class", ""))):
        raise _Stop("application", "В этом окне перетаскивание недоступно.", True)
    rect = win.get("rect")
    if (
        not isinstance(rect, (list, tuple))
        or len(rect) != 4
        or not all(type(x) is int for x in rect)
        or not 0 < rect[2] - rect[0] <= 16384
        or not 0 < rect[3] - rect[1] <= 16384
    ):
        raise _Stop("window", "Не удалось проверить границы окна.", True)
    return win["handle"], win["pid"], win.get("app"), win.get("class"), tuple(rect)


def _decode(screen):
    *_, (l, t, r, b) = _identity(screen)
    data = screen.get("pixels")
    if not isinstance(data, str) or len(data) > 10_666_668:
        raise _Stop("pixels", "Нужен свежий снимок окна.")
    try:
        raw = base64.b64decode(data, validate=True)
    except ValueError as error:
        raise _Stop("png", "Не удалось прочитать снимок окна.") from error
    if (
        not 33 <= len(raw) <= 8_000_000
        or raw[:8] != b"\x89PNG\r\n\x1a\n"
        or raw[12:16] != b"IHDR"
        or raw[24:26] != b"\x08\x02"
    ):
        raise _Stop("png", "Нужен снимок окна в формате RGB PNG.")
    w, h = struct.unpack(">II", raw[16:24])
    long_side = max(r - l, b - t)
    scale = min(1700, long_side)
    expected = ((r - l) * scale // long_side, (b - t) * scale // long_side)
    if (w, h) != expected or not 160 <= min(w, h) <= max(w, h) <= 1700:
        raise _Stop("geometry", "Размеры снимка не совпадают с окном.", True)
    bitmap = cv2.imdecode(
        np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION
    )
    if bitmap is None or bitmap.shape[:2] != (h, w):
        raise _Stop("png", "Снимок не читается. Обнови окно.")
    return cv2.cvtColor(bitmap, cv2.COLOR_BGR2RGB)


@dataclass(frozen=True)
class _Region:
    role: str
    rect: tuple
    edge: int

    def inside(self, rgb):
        l, t, r, b = self.rect
        s = self.edge
        return rgb[t + s : b - s, l + s : r - s]

    def coords(self, size):
        h, w = size
        l, t, r, b = self.rect
        return [(l + r) / (2 * w), (t + b) / (2 * h)], [l / w, t / h, r / w, b / h]

    def strip_image(self, rgb):
        """Undo a one-pixel contribution from the frame after DPI resampling."""
        patch = self.inside(rgb)
        l, t, r, b = self.rect
        s = self.edge
        if s == 3 and r - l == b - t and r - l in (74, 94, 118, 294):
            return patch
        j = s // 2
        frame = np.median(
            np.concatenate(
                (
                    rgb[t + j, l + 6 : r - 6],
                    rgb[b - j - 1, l + 6 : r - 6],
                    rgb[t + 6 : b - 6, l + j],
                    rgb[t + 6 : b - 6, r - 1 - j],
                )
            ),
            axis=0,
        )
        patch = patch.copy()
        cuts = []
        for edge in (
            patch,
            patch[::-1],
            patch.transpose(1, 0, 2),
            patch.transpose(1, 0, 2)[::-1],
        ):
            cut = 0
            while cut < 2:
                outer, inner = edge[cut : cut + 2, 3:-3].astype(np.float32)
                line = frame - inner
                mask = np.abs(line) > 50
                if mask.sum() < 20:
                    break
                mix = (outer - inner)[mask] / line[mask]
                ratio = float(np.median(mix))
                if ratio < 0.055 or np.median(np.abs(mix - ratio)) > 0.14:
                    break
                if ratio > 0.82:
                    cut += 1
                    continue
                straight = (edge[cut] - frame * ratio) / (1 - ratio)
                edge[cut] = np.uint8(straight.clip(0, 255))
                break
            cuts.append(cut)
        y, z, x, u = cuts
        return patch[y : len(patch) - z, x : patch.shape[1] - u]


def _thickness(square):
    # Measure straight segments on all four edges. Tangential corners and
    # isolated antialiasing pixels should not decide the interior crop.
    depths = []
    for edge in (square, square[::-1], square.T, square.T[::-1]):
        margin = max(2, len(edge) // 10)
        occupancy = edge[:10, margin:-margin].mean(axis=1) / 255
        good = np.flatnonzero(occupancy >= 0.88)
        if not len(good) or good[0] > 1:
            return 0
        depth = int(good[0])
        while depth < len(occupancy) and occupancy[depth] >= 0.80:
            depth += 1
        if depth < 10:
            depths.append(depth)
    return round(float(np.median(depths))) if depths else 3


def _regions(rgb, cancel):
    candidates = []
    h, w = rgb.shape[:2]
    for role, colour in FRAMES.items():
        _check(cancel)
        mask = cv2.inRange(
            rgb,
            tuple(max(0, v - 26) for v in colour),
            tuple(min(255, v + 26) for v in colour),
        )
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if len(contours) > 12_000:
            raise _Stop("busy", "Рамки плохо различимы. Проверь окно упражнения.")
        for contour in contours:
            x, y, a, b = cv2.boundingRect(contour)
            if min(a, b) < 34 or max(a, b) > 660 or abs(a - b) > 0.06 * max(a, b):
                continue
            if x < 1 or y < 1 or x + a >= w or y + b >= h:
                continue
            s = _thickness(mask[y : y + b, x : x + a])
            if s:
                candidates.append(_Region(role, (x, y, x + a, y + b), s))
            if len(candidates) > 150:
                raise _Stop("clutter", "Не удалось разделить рамки.")
    kept = []
    for item in sorted(candidates, key=lambda item: item.rect[0] - item.rect[2]):
        x, y, r, b = item.rect
        for old in kept:
            l, t, u, v = old.rect
            if l <= x and t <= y and r <= u and b <= v:
                # A coloured square inside a real frame belongs to its content.
                break
            if max(x, l) < min(r, u) and max(y, t) < min(b, v):
                raise _Stop("overlap", "Убери перекрытие между ячейками.")
        else:
            kept.append(item)
    return sorted(kept, key=lambda item: (item.rect[1], item.rect[0]))


def _grid(targets, n):
    rows = []
    for start in range(0, len(targets), n):
        row = sorted(targets[start : start + n], key=lambda r: r.rect[0])
        rows.append(row)
    boxes = np.float32([[r.rect for r in row] for row in rows])
    centres = (boxes[:, :, :2] + boxes[:, :, 2:]) * 0.5
    size = np.median(boxes[:, :, 2] - boxes[:, :, 0])
    if (
        np.ptp(centres[:, :, 0], axis=0).max() > 0.16 * size
        or np.ptp(centres[:, :, 1], axis=1).max() > 0.16 * size
    ):
        raise _Stop("grid", "Проверь, что видны все строки и столбцы сетки.")
    return [item for row in rows for item in row]


@dataclass
class _Features:
    detail: np.ndarray
    symbol: np.ndarray
    tone: np.ndarray
    pixels: np.ndarray
    ink: np.ndarray | None

    def take(self, index):
        return _Features(
            self.detail[index],
            self.symbol[index],
            self.tone[index],
            self.pixels[index],
            None if self.ink is None else self.ink[index],
        )

    def foreground(self):
        samples = []
        for img in self.ink:
            corners = np.stack((img[1, 1], img[1, -2], img[-2, 1], img[-2, -2]))
            background = np.median(corners, axis=0)
            delta = np.abs(img - background).max(-1)
            mask = delta > max(
                0.20, 0.84 * float(np.partition(delta.ravel(), -20)[-20])
            )
            if not 18 <= int(mask.sum()) <= 0.85 * SIDE * SIDE:
                raise _Stop("colour", "Не удалось выделить цвет фигуры.")
            samples.append(np.median(img[mask], axis=0))
        return np.asarray(samples, dtype=np.float32)


@dataclass
class _Board:
    size: tuple
    kind: str
    sources: list
    targets: list
    src: _Features
    dst: _Features
    ref: _Features
    seam_tiles: list

    @property
    def placed(self):
        return [i for i, t in enumerate(self.targets) if t.role == "placed"]

    @property
    def free(self):
        return [i for i, t in enumerate(self.targets) if t.role == "free"]


def _training_frame(screen):
    """Only the selected native exercise supplies an eligible retry signal."""
    win = screen["win"]
    return (
        win.get("class") == "ShiroBlockLab"
        and str(win.get("app", "")).casefold() == "shiroblocks.exe"
        and screen.get("via") in ("RGB", "PrintWindow")
        and screen.get("focus") == "none"
        and not screen.get("nodes")
    )


def _client(rgb):
    # PrintWindow includes the non-client frame. This non-resizable trainer
    # has an 866 x 832 client and equal left, right and bottom borders.
    h, w = rgb.shape[:2]
    border, remainder = divmod(w - 866, 2)
    top = h - 832 - border
    if remainder or not 0 <= border <= 32 or not 0 <= top <= 128:
        return None
    client = rgb[top : top + 832, border : border + 866]
    if not (
        np.all(client[3, 10:-10] == (29, 39, 61))
        and np.all(client[87, 10:-10] == (29, 39, 61))
        and np.all(client[88, 10:-10] == (17, 23, 38))
    ):
        return None
    return client


def _indicator(refused):
    # Match both the colour and the complete visible dash / exclamation glyph.
    image = np.full(
        (20, 20, 3), (255, 126, 108) if refused else (103, 139, 181), np.uint8
    )
    if refused:
        image[3:12, 8:12] = (29, 39, 61)
        image[14:17, 8:12] = (29, 39, 61)
    else:
        image[9:11, 4:16] = (29, 39, 61)
    return image


def _slipped(before, image, previous, board):
    """Require a positive idle-to-refused transition and a bit-exact puzzle."""
    if (
        not board.sources
        or board.kind != previous.kind
        or board.size != previous.size
        or board.sources != previous.sources
        or board.targets != previous.targets
    ):
        return False
    current = _client(image)
    if current is None or not np.array_equal(current[26:46, 460:480], _indicator(True)):
        return False
    old = _client(_decode(before))
    if old is None or not np.array_equal(old[26:46, 460:480], _indicator(False)):
        return False
    # Mask only the status light and its legend, error counter and elapsed-time
    # line. This keeps the seed, example, complete tiles, borders and gaps.
    delta = cv2.absdiff(old, current)
    delta[26:46, 460:648] = 0
    top = 579 if board.kind == "cards" else 528
    delta[top + 60 : top + 90, 638:825] = 0
    delta[top + 170 : top + 198, 465:825] = 0
    return (
        not delta.any()
        and np.array_equal(board.src.pixels, previous.src.pixels)
        and np.array_equal(board.dst.pixels, previous.dst.pixels)
        and np.array_equal(board.ref.pixels, previous.ref.pixels)
    )


@dataclass
class _Observation:
    """Last accepted proposal, keyed by immutable PNG content and window identity."""

    window: tuple
    pixels: str
    board: _Board
    first: dict
    retried: bool

    def matches(self, window, previous, kind):
        return (
            self.window == window
            and self.pixels == previous.get("pixels")
            and self.board.kind == kind
        )


def _assignment(cost):
    """Minimum-cost bijection via augmenting paths, bounded to 16 items."""
    n = len(cost)
    if not 1 <= n <= 16 or cost.shape != (n, n) or not np.isfinite(cost).all():
        raise _Stop("cost", "Не удалось сопоставить элементы.")
    # Python scalars are faster than small temporary arrays for these grids.
    matrix = cost.tolist()
    u, v = [0.0] * (n + 1), [0.0] * (n + 1)
    owner = [0] * (n + 1)
    for row in range(1, n + 1):
        owner[0] = row
        col = 0
        minimum = [math.inf] * (n + 1)
        previous = [0] * (n + 1)
        seen = [False] * (n + 1)
        while owner[col]:
            seen[col] = True
            current = owner[col]
            change = math.inf
            for j in range(1, n + 1):
                if seen[j]:
                    continue
                residual = matrix[current - 1][j - 1] - u[current] - v[j]
                if residual < minimum[j]:
                    minimum[j] = residual
                    previous[j] = col
                if minimum[j] < change:
                    change, next_col = minimum[j], j
            for j in range(n + 1):
                if seen[j]:
                    u[owner[j]] += change
                    v[j] -= change
                else:
                    minimum[j] -= change
            col = next_col
        while col:
            prior = previous[col]
            owner[col] = owner[prior]
            col = prior
    result = [0] * n
    for col in range(1, n + 1):
        result[owner[col] - 1] = col - 1
    return result


def _difference(a, b):
    return np.abs(a[:, None] - b[None, :]).mean(axis=-1)


def _similarity(kind, a, b):
    if kind in ("puzzle", "jigsaw"):
        # The learned appearance descriptor carries texture and structure.
        # A coarse RGB check guards against a visually different replacement.
        deep = np.clip(1 - a.detail @ b.detail.T, 0, 2)

        def coarse(patches):
            return (
                patches.reshape(-1, 8, 4, 8, 4, 3)
                .mean((2, 4))
                .reshape(len(patches), -1)
            )

        colour = _difference(coarse(a.pixels), coarse(b.pixels))
        return 0.72 * deep + 0.28 * colour, (deep < 0.22) & (colour < 0.12)
    # Fold the fill and outline labels into four learned shape distributions.
    left = a.symbol[:, :4] + a.symbol[:, 4:8]
    right = b.symbol[:, :4] + b.symbol[:, 4:8]
    left /= np.maximum(1e-6, left.sum(1, keepdims=True))
    right /= np.maximum(1e-6, right.sum(1, keepdims=True))
    mismatch = 1 - left @ right.T
    estimate = _difference(a.tone, b.tone)
    observed = _difference(a.foreground(), b.foreground())
    return 0.58 * mismatch + 0.1 * estimate + 0.32 * observed, (mismatch < 0.38) & (
        observed < 0.12
    ) & (estimate < 0.24)


def _quality(cost, ok, i, j, check_col=True):
    chosen = float(cost[i, j])
    if not ok[i, j]:
        raise _Stop(
            "mismatch", "Фрагмент не совпадает с образцом. Проверь расположение."
        )
    rival = min([float(v) for k, v in enumerate(cost[i]) if k != j] + [1.0])
    if check_col:
        rival = min(
            rival, min([float(v) for k, v in enumerate(cost[:, j]) if k != i] + [1.0])
        )
    gap = rival - chosen
    if gap < max(0.003, 0.22 * chosen):
        raise _Stop("ambiguous", "Несколько элементов слишком похожи. Нужна проверка.")
    return min(1.0, math.exp(-2.2 * chosen) * min(1.0, 0.65 + gap / (chosen + 0.015)))


def _pair(board, i, j, value):
    start, src_box = board.sources[i].coords(board.size)
    end, dst_box = board.targets[j].coords(board.size)
    return {
        "start": start,
        "end": end,
        "source_box": src_box,
        "target_box": dst_box,
        "score": round(value, 5),
    }


def _pairs(board):
    if not board.sources:
        return []
    free = board.free
    cost, ok = _similarity(board.kind, board.src, board.ref.take(free))
    assignment = _assignment(cost)
    pairs = [
        _pair(board, i, free[j], _quality(cost, ok, i, j))
        for i, j in enumerate(assignment)
    ]
    return sorted(pairs, key=lambda item: -item["score"])


def _check_placed(board):
    if not board.placed:
        return 1.0
    if board.kind == "cards":
        return None
    placed = board.placed
    cost, ok = _similarity("puzzle", board.dst.take(placed), board.ref)
    return min(_quality(cost, ok, i, target, False) for i, target in enumerate(placed))


def _same(first, second):
    if first.shape != second.shape:
        return False
    if not first.size:
        return True
    diff = np.abs(first - second)
    return (
        diff.mean(axis=(1, 2, 3)).max() < 0.065
        and (diff > 0.12).mean(axis=(1, 2, 3)).max() < 0.04
    )


def _verify(previous, board, expected=None):
    if (
        previous.kind != board.kind
        or previous.size != board.size
        or len(previous.sources) != len(board.sources) + 1
        or len(previous.targets) != len(board.targets)
    ):
        raise _Stop("changed", "Сетка изменилась или ход не завершён. Останавливаюсь.")
    first = expected if expected else _pairs(previous)[0]
    i = next(
        k
        for k, x in enumerate(previous.sources)
        if x.coords(previous.size)[0] == first["start"]
    )
    j = next(
        k
        for k, x in enumerate(previous.targets)
        if x.coords(previous.size)[0] == first["end"]
    )
    untouched = [k for k in range(len(previous.targets)) if k != j]
    current = {target.rect: index for index, target in enumerate(board.targets)}
    others = [current.get(previous.targets[k].rect, -1) for k in untouched]
    # A changed frame colour can shift an antialiased edge by one pixel.
    # Untouched cells must still have exactly the same coordinates.
    changed = [k for k in board.placed if k not in others]
    if (
        j not in previous.free
        or -1 in others
        or len(changed) != 1
        or max(
            abs(a - b)
            for a, b in zip(previous.targets[j].rect, board.targets[changed[0]].rect)
        )
        > 1
        or [x.rect for k, x in enumerate(previous.sources) if k != i]
        != [x.rect for x in board.sources]
        or any(
            previous.targets[k].role != board.targets[z].role
            for k, z in zip(untouched, others)
        )
        or not _same(previous.dst.pixels[untouched], board.dst.pixels[others])
        or not _same(np.delete(previous.src.pixels, i, axis=0), board.src.pixels)
        or (board.kind == "puzzle" and not _same(previous.ref.pixels, board.ref.pixels))
    ):
        raise _Stop(
            "different_move", "Перенос не подтверждён. Проверь исходную рамку и ячейку."
        )
    moved = board.dst.take(changed)
    cost, ok = _similarity(board.kind, previous.src, moved)
    value = _quality(cost, ok, i, 0)
    if board.kind == "jigsaw":
        shift = moved.pixels[0] - previous.src.pixels[i]
        residual = (shift - shift.mean()).reshape(8, 4, 8, 4, 3).mean(axis=(1, 3))
        if abs(shift.mean()) > 0.07 or np.abs(residual).mean() > 0.035:
            raise _Stop("tile_changed", "В ячейке другой фрагмент. Перенос остановлен.")
    if board.kind == "cards":
        cost, ok = _similarity("cards", moved, previous.ref.take(previous.free))
        value = min(value, _quality(cost, ok, 0, previous.free.index(j), False))
    return value


class Drag:
    """Read-only RGB matcher. Accept only the first pair, then observe again."""

    def __init__(self, models: Path):
        cv2.setNumThreads(1)
        self.net = session(Path(models) / "drag.onnx", threads=1)
        edge_path = Path(models) / "drag_seams.onnx"
        self.seams = session(edge_path, threads=1) if edge_path.is_file() else None
        self.reset()

    def reset(self):
        self._previous = None
        self._edge_cache = _Edges()

    def _board(self, rgb, mode, cancel):
        _check(cancel)
        if (
            not isinstance(rgb, np.ndarray)
            or rgb.dtype != np.uint8
            or rgb.ndim != 3
            or rgb.shape[2] != 3
            or not 160 <= min(rgb.shape[:2]) <= max(rgb.shape[:2]) <= 1700
        ):
            raise _Stop("image", "Нужен полный RGB-снимок окна упражнения.")
        items = _regions(rgb, cancel)
        references = [r for r in items if r.role == "reference"]
        sources = [r for r in items if r.role == "source"]
        targets = [r for r in items if r.role in ("free", "placed")]
        if mode == "jigsaw":
            references = []
        kind = "puzzle" if references else mode
        if (
            mode not in ("auto", "cards", "jigsaw", "puzzle")
            or (mode == "puzzle" and not references)
            or (mode == "cards" and references)
        ):
            raise _Stop("mode", "Выбери окно нужного упражнения.")
        if (
            len(references) > 1
            or len(targets) not in (4, 9, 16)
            or len(sources) != sum(t.role == "free" for t in targets)
        ):
            raise _Stop("incomplete", "Нужны все исходные элементы и ячейки сетки.")
        n = math.isqrt(len(targets))
        widths = [t.rect[2] - t.rect[0] for t in sources + targets]
        if max(widths) > min(widths) * 1.42:
            raise _Stop("scale", "Проверь размеры рамок в окне.")
        if kind == "puzzle":
            targets = _grid(targets, n)
        samples = [
            item.strip_image(rgb)
            if kind == "puzzle" and item.role != "free"
            else item.inside(rgb)
            for item in sources + targets
        ]
        if references:
            ref = references[0].strip_image(rgb)
            h, w = ref.shape[:2]
            if min(w, h) / n < 24:
                raise _Stop("small", "Образец слишком мал.")
            for y in range(n):
                for x in range(n):
                    samples.append(
                        ref[
                            round(y * h / n) : round((y + 1) * h / n),
                            round(x * w / n) : round((x + 1) * w / n),
                        ]
                    )
        _check(cancel)
        patches = (
            np.stack(
                [
                    cv2.resize(p, (SIDE, SIDE), interpolation=cv2.INTER_AREA)
                    for p in samples
                ]
            ).astype(np.float32)
            / 255.0
        )
        data = np.ascontiguousarray(patches.transpose(0, 3, 1, 2) * 2 - 1)
        detail, symbol, tone = self.net.run(None, {"rgb": data})
        _check(cancel)
        probs = np.exp(symbol - symbol.max(-1, keepdims=True))
        # Area averaging makes a thin outline look washed out. Sample physical
        # colours separately from the antialiased patches used by the network.
        ink = None
        if kind in ("cards", "auto"):
            ink = (
                np.stack(
                    [
                        cv2.resize(
                            p[1:-1, 1:-1],
                            (SIDE, SIDE),
                            interpolation=cv2.INTER_NEAREST_EXACT,
                        )
                        for p in samples
                    ]
                ).astype(np.float32)
                / 255.0
            )
        features = _Features(
            detail, probs / probs.sum(-1, keepdims=True), tone, patches, ink
        )
        split = len(sources)
        all_regions = split + len(targets)
        src = features.take(slice(None, split))
        dst = features.take(slice(split, all_regions))
        refs = features.take(slice(all_regions, None)) if references else dst
        if kind == "auto":
            blank = [i for i, t in enumerate(targets) if t.role == "free"]
            if (blank and dst.symbol[blank, 8].min() > 0.7) or (
                not blank and dst.symbol[:, 8].mean() > 0.7
            ):
                kind = "jigsaw"
            else:
                kind = "cards"
        seam_tiles = []
        if kind == "cards":
            for frame, outputs in zip(sources + targets, features.symbol):
                offset = 4 if frame.role == "free" else 0
                if outputs[offset : offset + 4].sum() < 0.65:
                    raise _Stop("symbol", "Не вижу нужную фигуру или контур в рамке.")
        if kind == "jigsaw":
            targets = _grid(targets, n)
            # Auto mode may initially have sorted the grid by vertical jitter.
            regions = [r for r in items if r.role in ("free", "placed")]
            if regions != targets:
                dst = dst.take([regions.index(t) for t in targets])
            seam_tiles = [
                r.strip_image(rgb) for r in sources + targets if r.role != "free"
            ]
        return _Board(rgb.shape[:2], kind, sources, targets, src, dst, refs, seam_tiles)

    def _solve(self, image, mode, cancel, before, native, allow_retry=False):
        state = {
            "kind": "unknown",
            "pairs": [],
            "total": 0,
            "remaining": 0,
            "placed": 0,
            "placed_match": None,
            "move_match": None,
            "retry": False,
            "confidence": 0.0,
        }
        try:
            if before is None:
                self.reset()
            cached, self._previous = self._previous, None
            trusted = retry = retried = False
            _check(cancel)
            if native:
                screen = image
                window = _identity(screen)
                if before is not None and _identity(before) != window:
                    raise _Stop(
                        "window_changed",
                        "Выбранное окно изменилось. Перенос остановлен.",
                        True,
                    )
                trusted = _training_frame(screen)
                image = _decode(screen)
            board = self._board(image, mode, cancel)
            state.update(
                kind=board.kind,
                total=len(board.targets),
                remaining=len(board.sources),
                placed=len(board.placed),
            )
            if board.kind == "cards" and board.placed and before is None:
                raise _Stop(
                    "initial", "Для проверки цветов начни с пустой сетки карточек."
                )
            state["placed_match"] = False
            no_reference = board.kind == "jigsaw"
            checked = 1.0 if no_reference else _check_placed(board)
            if before is not None:
                if (
                    trusted
                    and cached is not None
                    and _training_frame(before)
                    and before.get("via") == screen.get("via")
                    and cached.matches(window, before, board.kind)
                ):
                    previous, expected = cached.board, cached.first
                    retried = cached.retried
                    retry = (
                        allow_retry is True
                        and not retried
                        and _slipped(before, image, previous, board)
                    )
                else:
                    previous = self._board(
                        _decode(before) if native else before, board.kind, cancel
                    )
                    expected = None
                if no_reference and previous.sources and expected is None:
                    expected = self._edge_cache.expected(previous)
                    if not expected:
                        expected = _arrangement(
                            previous, self.seams, cancel, self._edge_cache
                        )[0][0]
                if not retry:
                    checked = min(checked or 1.0, _verify(previous, board, expected))
                state["move_match"] = not retry
            _check(cancel)
            if no_reference:
                pairs, seam_score = _arrangement(
                    board,
                    self.seams,
                    cancel,
                    self._edge_cache,
                    verified=before is not None,
                )
                checked = min(checked, seam_score)
                if pairs:
                    self._edge_cache.remember(board, pairs[0])
            else:
                pairs = _pairs(board)
            state["placed_match"] = True
            _check(cancel)
            confidence = (
                checked
                if no_reference
                else min([p["score"] for p in pairs] + [checked or 1.0])
            )
            if pairs:
                text = f"Проверила расположение. Осталось перенести элементов — {len(pairs)}."
                if trusted:
                    planned = {
                        key: pairs[0][key].copy()
                        for key in ("start", "end", "source_box", "target_box")
                    }
                    if retry:
                        if planned != expected:
                            raise _Stop(
                                "different_retry",
                                "Изменилась пара для переноса. Останавливаюсь.",
                            )
                        text = "Перенос не принят. Сверила поле и заново выбрала те же рамки."
                    # A native seam crop can be a view of the whole decoded
                    # window. Retain only compact tile data and the existing
                    # snapshot string shared with Boards.prev.
                    board.seam_tiles = [tile.copy() for tile in board.seam_tiles]
                    self._previous = _Observation(
                        window, screen["pixels"], board, planned, retried or retry
                    )
            else:
                self.reset()
                text = "Проверила все ячейки. Упражнение выполнено."
            return state | {
                "status": "ready" if pairs else "done",
                "retry": retry,
                "text": text,
                "pairs": pairs,
                "confidence": round(confidence, 5),
                "reason": "",
            }
        except _Stop as error:
            self.reset()
            if before is not None and state["move_match"] is None:
                state["move_match"] = False
            return state | {
                "status": error.status,
                "text": error.text,
                "reason": error.reason,
            }
        except cv2.error:
            self.reset()
            return state | {
                "status": "ask",
                "text": "Не удалось разобрать кадр.",
                "reason": "image",
            }

    def solve(
        self,
        screen: dict,
        mode="auto",
        cancel=lambda: False,
        *,
        before=None,
        allow_retry=False,
    ):
        """Verify a movement, allowing a single explicit native exercise retry if requested."""
        return self._solve(screen, mode, cancel, before, True, allow_retry)

    def solve_rgb(
        self, rgb: np.ndarray, mode="auto", cancel=lambda: False, *, before=None
    ):
        """For offline tests, use H×W×3 uint8 arrays rather than Snapshot objects."""
        return self._solve(rgb, mode, cancel, before, False)


# The reference-free puzzle compares directed seams. Orient both strip
# types from boundary to interior, with a common scan direction.
def _strips(tiles):
    data = (
        np.stack(
            [cv2.resize(p, (64, 64), interpolation=cv2.INTER_AREA) for p in tiles]
        ).astype(np.float32)
        / 255.0
    )
    first = np.stack((data[:, :, -1:-6:-1].transpose(0, 2, 1, 3), data[:, -1:-6:-1]))
    second = np.stack((data[:, :, :5].transpose(0, 2, 1, 3), data[:, :5]))
    return first, second


def _evidence(a, b):
    """Local colour, normal derivatives and crossing errors at 64 positions."""
    x, y = a[:, 0], b[:, 0]
    d1 = x - a[:, 1]
    d2 = b[:, 1] - y
    cut = y - x
    error = cut - (d1 + d2) * 0.5
    tx = np.diff(x, axis=1, prepend=x[:, :1])
    ty = np.diff(y, axis=1, prepend=y[:, :1])
    gradients = np.concatenate(
        (d1, d2, cut, error, x - a[:, 4], b[:, 4] - y, tx, ty), axis=2
    )
    scales = np.concatenate((d1, d2, cut, error, tx - ty), axis=2)
    channels = np.concatenate(
        (
            x * 2 - 1,
            y * 2 - 1,
            np.clip(gradients * 6, -1, 1),
            np.log1p(255 * np.abs(scales)) / 3,
        ),
        axis=2,
    )
    return np.ascontiguousarray(channels.transpose(0, 2, 1))


def _matte(first, second):
    """Find a common printed outer border, which can create false wraparound seams."""
    m = first.shape[1]
    n = math.isqrt(m)
    strips = np.concatenate([first, second]).reshape(4 * m, 5, 64, 3)
    boundary = strips[:, 0]
    uniform = boundary.std(1).mean(-1) < 0.05
    inward = np.abs(boundary - strips[:, 4]).mean((1, 2))
    candidates = np.flatnonzero(uniform & (inward > 0.06))
    if len(candidates) >= 2 * n:
        tones = np.median(boundary[candidates], axis=1)
        close = _difference(tones, tones) < 0.06
        group = close[close.sum(1).argmax()]
        if group.sum() >= 2 * n and len(np.unique(candidates[group] // m)) >= 3:
            ink = np.median(tones[group], axis=0)
            dist = np.abs(boundary - ink).mean((1, 2))
            result = np.clip(1 - dist / 0.12, 0, 1) * 8
            return result.reshape(2, 2, m)
    return np.zeros((2, 2, m), np.float32)


def _seams(model, tiles, cancel):
    """Directed right and bottom compatibility, with independent RGB evidence."""
    first, second = _strips(tiles)
    m = len(tiles)
    directions, rows, cols = np.where(
        np.broadcast_to(~np.eye(m, dtype=bool), (2, m, m))
    )
    left = first[directions, rows]
    right = second[directions, cols]
    _check(cancel)
    data = _evidence(left, right)
    parts = []
    for start in range(0, len(data), 192):
        _check(cancel)
        parts.append(model.run(None, {"evidence": data[start : start + 192]})[0])
    logits = np.concatenate(parts)
    edge = right[:, 0] - left[:, 0]
    g1 = left[:, 0] - left[:, 1]
    g2 = right[:, 1] - right[:, 0]
    crossing = np.abs(edge).mean((1, 2))
    residual = np.abs(edge - (g1 + g2) * 0.5).mean((1, 2))
    activity = (np.abs(g1) + np.abs(g2)).mean((1, 2)) * 0.5
    # A shallow gradient is reliable at a smooth seam. Texture has more
    # natural variation; tolerate it in proportion to the inside gradients.
    penalty = np.log1p((crossing + 0.55 * residual) / (0.012 + activity))
    # Keep strong positive neural evidence. Hard clipping close candidates
    # makes weak physical differences decide otherwise reliable matches.
    mixed = np.maximum(logits, -12.0) - 0.25 * (
        1.35 * penalty + 0.75 * np.log1p(26 * crossing)
    )
    outer_first, outer_second = _matte(first, second)
    mixed -= outer_first[directions, rows] + outer_second[directions, cols]
    matrix = np.full((2, m, m), -1000.0, np.float32)
    matrix[directions, rows, cols] = mixed
    return matrix


def _geometry(n):
    pos = np.arange(n * n).reshape(n, n)
    return (pos[:, :-1].ravel(), pos[:, 1:].ravel()), (
        pos[:-1].ravel(),
        pos[1:].ravel(),
    )


def _score_layouts(matrices, layouts, edges):
    return sum(
        table[layouts[:, a], layouts[:, b]].sum(1)
        for table, (a, b) in zip(matrices, edges)
    )


def _sweep(matrices, order, initial, known, edges, width, cancel):
    # At each frontier, keep multiple layouts. Partially exposed seams get
    # a provisional value replaced by the real score when both tiles arrive.
    m = len(initial)
    k = m - int(known.sum())
    layouts = initial[None].copy()
    unused = np.ones((1, k), bool)
    ranks = np.zeros(1, np.float32)
    links = [[] for _ in range(m)]
    for table, (left, right) in zip(matrices, edges):
        for a, b in zip(left, right):
            links[a].append((b, table))
            links[b].append((a, table.T))
    filled = known.copy()
    todo = [int(x) for x in order if not known[x]]
    while todo:
        _check(cancel)
        # Prefer the frontier of any already placed pieces.
        pos = max(todo, key=lambda x: sum(int(filled[j]) for j, _ in links[x]))
        todo.remove(pos)
        scores = np.broadcast_to(ranks[:, None], unused.shape).copy()
        for neighbour, compatibility in links[pos]:
            if filled[neighbour]:
                use = compatibility[:k, layouts[:, neighbour]].T
                scores += use
                if not known[neighbour]:
                    scores -= 0.58 * use.max(1, keepdims=True)
            else:
                scores += 0.58 * compatibility[:k, :k].max(1)[None, :]
        scores[~unused] = -np.inf
        flat = scores.ravel()
        keep = min(width, len(ranks) * (len(todo) + 1))
        best = np.argpartition(flat, len(flat) - keep)[-keep:]
        parent, item = np.divmod(best, k)
        layouts = layouts[parent]
        unused = unused[parent]
        layouts[:, pos] = item
        unused[np.arange(keep), item] = False
        ranks = flat[best]
        filled[pos] = True
    return layouts


def _search(matrices, placed, cancel, width=128):
    """Assemble a square while keeping verified occupied cells fixed."""
    m = matrices.shape[1]
    n = math.isqrt(m)
    initial = np.full(m, -1, np.int16)
    initial[placed] = np.arange(m - len(placed), m)
    known = initial >= 0
    edges = _geometry(n)
    grid = np.arange(m).reshape(n, n)
    variants = [grid, grid[::-1, ::-1], grid.T[::-1], grid.T[:, ::-1]]
    layouts = np.concatenate(
        [
            _sweep(matrices, order.ravel(), initial, known, edges, width, cancel)
            for order in (variants if m - len(placed) > 5 else variants[:1])
        ]
    )
    free = np.flatnonzero(~known)
    left, right = np.triu_indices(len(free), 1)
    if len(left):
        # Include single swaps around several strong layouts and, initially,
        # cyclic translations which can preserve all but one seam in a row.
        for trial in range(2):
            _check(cancel)
            scores = _score_layouts(matrices, layouts, edges)
            top = layouts[np.argsort(scores)[-4:]]
            extra = np.repeat(top, len(left), axis=0)
            a, b = np.tile(free[left], len(top)), np.tile(free[right], len(top))
            index = np.arange(len(extra))
            extra[index, a], extra[index, b] = extra[index, b], extra[index, a]
            additions = [layouts, extra]
            if not placed and trial == 0:
                for axis in (1, 2):
                    for step in range(1, n):
                        additions.append(
                            np.roll(top.reshape(-1, n, n), step, axis).reshape(-1, m)
                        )
            layouts = np.concatenate(additions)
    scores = _score_layouts(matrices, layouts, edges)
    return layouts, scores


class _Edges:
    """One exercise only. Keep seam scores and content fingerprints, never screenshots."""

    def __init__(self):
        self.codes = ()
        self.matrix = None
        self.key = self.first = None

    @staticmethod
    def digests(board):
        return tuple(
            hashlib.blake2b(np.ascontiguousarray(tile), digest_size=16).digest()
            for tile in board.seam_tiles
        )

    def _key(self, board):
        return (
            board.size,
            tuple(board.sources),
            tuple(board.targets),
            self.digests(board),
        )

    def expected(self, board):
        return self.first if self.key == self._key(board) else None

    def remember(self, board, pair):
        self.key = self._key(board)
        self.first = {key: pair[key].copy() for key in ("start", "end")}

    def compatibility(self, board, net, cancel):
        codes = self.digests(board)
        if len(set(codes)) == len(codes) and set(self.codes) == set(codes):
            adjust = [self.codes.index(c) for c in codes]
            return self.matrix[:, adjust][:, :, adjust]
        result = _seams(net, board.seam_tiles, cancel)
        self.codes, self.matrix = codes, result
        return result


def _arrangement(board, net, cancel, cache, verified=False):
    placed = board.placed
    tiles = board.seam_tiles
    if net is None:
        raise _Stop(
            "no_model",
            "Для пазла без образца нужны локальные веса распознавания стыков.",
        )
    if len(board.sources) > 1:
        # Identical visible pieces cannot be assigned to distinct locations.
        pixels = board.src.pixels
        if pixels.std((1, 2)).max() < 0.006:
            raise _Stop("ambiguous", "У одноцветных фрагментов нет различимых стыков.")
        for i in range(1, len(pixels)):
            if np.abs(pixels[i] - pixels[:i]).mean((1, 2, 3)).min() < 0.001:
                raise _Stop(
                    "ambiguous", "Некоторые фрагменты неразличимы. Нужна проверка."
                )
    matrix = cache.compatibility(board, net, cancel)
    layouts, ranks = _search(matrix, placed, cancel)
    winner = int(ranks.argmax())
    layout = layouts[winner]
    best = ranks[winner]
    if placed and not verified:
        # Without a previous verified observation, check whether a much
        # better assembly requires moving pieces that were already placed.
        _, free_scores = _search(matrix, [], cancel)
        if free_scores.max() - best > 5:
            raise _Stop(
                "placed_conflict", "Уже занятые ячейки противоречат стыкам рисунка."
            )
    values = [[] for _ in layout]
    for table, (left, right) in zip(matrix, _geometry(math.isqrt(len(tiles)))):
        for i, j in zip(left, right):
            seam = float(table[layout[i], layout[j]])
            values[i].append(seam)
            values[j].append(seam)
    flat = [edge for group in values for edge in group]
    if np.mean(flat) < -0.5 or min(np.mean(v) for v in values) < -3.8:
        raise _Stop(
            "seams", "Не удалось согласовать края фрагментов. Проверь раскладку."
        )
    pairs = []
    for pos in board.free:
        picked = layout[pos]
        competing = ranks[layouts[:, pos] != picked]
        margin = float(best - competing.max()) if len(competing) else 30.0
        alignment = float(np.mean(values[pos]))
        # This is a ranking score, not a calibrated probability of success.
        stable = 1 - math.exp(-max(0.0, margin) / 5)
        strength = 1 / (1 + math.exp(-0.85 * (alignment + 2.3)))
        pairs.append(_pair(board, int(picked), pos, stable * strength))
    pairs.sort(key=lambda item: -item["score"])
    if pairs and pairs[0]["score"] < 0.84:
        raise _Stop(
            "ambiguous", "Вижу несколько возможных раскладок. Перенос не предлагаю."
        )
    return pairs, (pairs[0]["score"] if pairs else 1.0)
