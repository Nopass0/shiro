"""Fresh procedural RGB examples for the local puzzle and card window.

No user screenshots, puzzle files, labels hidden in pixels, or external
assets. The trainer only sees individual patches. Full windows are reserved
for integration tests and the benchmark.
"""

from __future__ import annotations

import colorsys
from dataclasses import dataclass

import cv2
import numpy as np

SIDE = 32
# Documented on-screen styles. A colour describes the role of a frame only.
FRAME = {
    "source": (72, 165, 245),
    "free": (148, 162, 184),
    "placed": (72, 197, 144),
    "reference": (242, 189, 86),
}
TRAIN_PAINT = ("shapes", "smooth", "checker", "solid", "stripes")
TEST_PAINT = ("curves", "terrain", "glass", "poster")


def colour(rng, hue=None):
    if hue is None:
        hue = rng.random()
    values = colorsys.hsv_to_rgb(hue, rng.uniform(0.38, 1), rng.uniform(0.58, 1))
    return tuple(round(item * 255) for item in values)


def point(rng, hi):
    return tuple(map(int, rng.integers(0, hi, 2)))


def palette(rng, n):
    shift = rng.random()
    return [colour(rng, (shift + i / n) % 1.0) for i in rng.permutation(n)]


def paint(rng, family, n, side=288):
    """Different image families share no fixed positional texture."""
    if family == "solid":
        colors = np.uint8(palette(rng, n * n)).reshape(n, n, 3)
        return cv2.resize(colors, (side, side), interpolation=cv2.INTER_NEAREST)
    if family == "smooth":
        colours = rng.integers(0, 255, (n + 1, n + 1, 3), np.uint8)
        return cv2.resize(colours, (side, side), interpolation=cv2.INTER_CUBIC)
    if family in ("checker", "stripes"):
        r = int(rng.integers(n * 2, n * 5))
        data = rng.integers(12, 246, (r, r, 3), np.uint8)
        image = cv2.resize(data, (side, side), interpolation=cv2.INTER_NEAREST)
        if family == "stripes":
            for i in range(10):
                cv2.line(
                    image,
                    point(rng, side),
                    point(rng, side),
                    colour(rng),
                    int(rng.integers(2, 13)),
                    cv2.LINE_AA,
                )
        return image
    if family == "terrain":
        z = np.zeros((side, side), np.float32)
        for scale in (4, 9, 18, 37, 70):
            cloud = rng.normal(0, 1, (scale, scale)).astype(np.float32)
            z += (
                cv2.resize(cloud, (side, side), interpolation=cv2.INTER_CUBIC)
                / scale**0.63
            )
        z = cv2.normalize(z, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        return cv2.applyColorMap(
            z,
            (cv2.COLORMAP_OCEAN, cv2.COLORMAP_VIRIDIS, cv2.COLORMAP_TURBO)[
                int(rng.integers(3))
            ],
        )
    if family == "glass":
        # Voronoi-like glass panels using a Delaunay triangulation.
        net = cv2.Subdiv2D((0, 0, side, side))
        for q in ((0, 0), (side - 1, 0), (side - 1, side - 1), (0, side - 1)):
            net.insert(q)
        for _ in range(95):
            net.insert(point(rng, side))
        image = np.full((side, side, 3), (27, 31, 44), np.uint8)
        for tri in net.getTriangleList():
            poly = np.int32(tri.reshape(3, 2))
            cv2.fillConvexPoly(image, poly, colour(rng))
            cv2.polylines(image, [poly], True, (27, 31, 44), 2, cv2.LINE_AA)
        return image
    if family == "poster":
        image = np.zeros((side, side, 3), np.uint8)
        a, b = colour(rng), colour(rng)
        image[:] = np.linspace(a, b, side)[:, None]
        for i in range(15):
            length = int(rng.integers(5, 11))
            letters = "".join(chr(x) for x in rng.integers(65, 91, length))
            cv2.putText(
                image,
                letters,
                (-int(rng.integers(60)), 9 + i * side // 14),
                cv2.FONT_HERSHEY_COMPLEX,
                rng.uniform(0.75, 1.6),
                colour(rng),
                2,
                cv2.LINE_AA,
            )
        return image
    if family == "curves":
        image = np.full((side, side, 3), colour(rng), np.uint8)
        xs = np.arange(side)
        for _ in range(27):
            ys = rng.integers(0, side) + np.sin(
                xs / rng.uniform(6, 82) + rng.uniform(0, 6)
            ) * rng.uniform(15, 74)
            cv2.polylines(
                image,
                [np.int32(np.column_stack((xs, ys)))],
                False,
                colour(rng),
                int(rng.integers(1, 11)),
                cv2.LINE_AA,
            )
        return image
    if family != "shapes":
        raise ValueError(f"unknown drawing family {family}")
    image = np.full((side, side, 3), colour(rng), np.uint8)
    for _ in range(n * n * 6):
        a, b = point(rng, side), point(rng, side // 5)
        if rng.random() < 0.55:
            cv2.circle(image, a, 3 + b[1], colour(rng), -1, cv2.LINE_AA)
        else:
            cv2.rectangle(image, a, (a[0] + b[0], a[1] + b[1]), colour(rng), -1)
    return image


def figure(
    shape,
    rgb,
    side,
    edge,
    size=0.68,
    background=(24, 32, 46),
    delta=(0, 0),
    raster="cv",
):
    """Filled card or matching outline. shape 0 circle, 1 square, 2 diamond, 3 triangle."""
    image = np.full((side, side, 3), background, dtype=np.uint8)
    radius = round(side * size / 2)
    cx, cy = side // 2 + delta[0], side // 2 + delta[1]
    if raster == "mask":
        # Independent pixel-fill implementation of the shapes, for holdout.
        yy, xx = np.ogrid[:side, :side]
        dx, dy = np.abs(xx - cx), yy - cy

        def inside(r):
            if shape == 0:
                return dx * dx + dy * dy <= r * r
            if shape == 1:
                return np.maximum(dx, np.abs(dy)) <= r
            if shape == 2:
                return dx + np.abs(dy) <= r
            return (dy <= r) & (2 * dx <= dy + r)

        mask = inside(radius)
        if edge:
            mask &= ~inside(max(1, radius - edge))
        image[mask] = rgb
        return image
    r = radius - edge // 2
    width = edge or -1
    if shape == 0:
        cv2.circle(image, (cx, cy), r, rgb, width, cv2.LINE_AA)
    elif shape == 1:
        cv2.rectangle(
            image, (cx - r, cy - r), (cx + r, cy + r), rgb, width, cv2.LINE_AA
        )
    else:
        top = (cx, cy - r)
        if shape == 2:
            poly = [top, (cx + r, cy), (cx, cy + r), (cx - r, cy)]
        else:
            poly = [top, (cx + r, cy + r), (cx - r, cy + r)]
        poly = np.int32(poly)
        if edge:
            cv2.polylines(image, [poly], True, rgb, edge, cv2.LINE_AA)
        else:
            cv2.fillConvexPoly(image, poly, rgb, cv2.LINE_AA)
    return image


def resize(patch, side=SIDE, interpolation=cv2.INTER_AREA):
    return cv2.resize(patch, (side, side), interpolation=interpolation)


def batch(rng):
    """32 same-picture pairs, 32 filled/outline pairs and 6 empty controls."""
    first, second = [], []
    n = 4
    families = rng.choice(TRAIN_PAINT, 2, replace=False)
    for name in families:
        img = paint(rng, name, n, 288)
        for patch in (
            img.reshape(n, 72, n, 72, 3).transpose(0, 2, 1, 3, 4).reshape(-1, 72, 72, 3)
        ):
            first.append(resize(patch))
            scale = int(rng.integers(57, 121))
            how = int(rng.choice([cv2.INTER_LINEAR, cv2.INTER_AREA, cv2.INTER_NEAREST]))
            sample = resize(patch, scale, how)
            # One- or two-pixel uncertainty from foreign frame renderers.
            l, t, r, b = rng.integers(0, 3, 4)
            second.append(resize(sample[t : scale - b, l : scale - r]))
    patches = first + second
    labels = [8] * len(patches)
    colours = []
    card_pairs = ([], [])
    for i in range(32):
        shape = i % 4
        col = colour(rng)
        colours.append(col)
        for outline in (0, 1):
            side = int(rng.integers(62, 121))
            border = int(rng.integers(4, 10)) if outline else 0
            background = tuple(map(int, rng.integers(14, 60, 3)))
            width = rng.uniform(0.54, 0.80)
            delta = tuple(rng.integers(-2, 3, 2))
            if outline and rng.random() < 0.52:
                # A fill with a smaller eraser produces thinner diagonal
                # outlines than the centred stroke used by common toolkits.
                image = figure(
                    shape, background, side, 0, width - 2 * border / side, col, delta
                )
                edge = figure(shape, col, side, 0, width, background, delta)
                margins = (edge == background).all(2)
                image[margins] = background
            else:
                image = figure(shape, col, side, border, width, background, delta)
            if rng.random() < 0.20:
                image = cv2.GaussianBlur(image, (3, 3), 0.7)
            card_pairs[outline].append(resize(image))
    for idx, group in enumerate(card_pairs):
        patches.extend(group)
        labels.extend((i % 4) + 4 * idx for i in range(32))
    for i in range(6):
        img = np.full((64, 64, 3), rng.integers(16, 54, 3), np.uint8)
        if i % 2:
            cv2.putText(
                img,
                str(int(rng.integers(1, 17))),
                (11, 45),
                0,
                0.95,
                (150, 155, 170),
                2,
                cv2.LINE_AA,
            )
        patches.append(resize(img))
        labels.append(8)
    return np.stack(patches), np.int64(labels), np.float32(colours) / 255


def grid(x, y, n, inner, gap, rng, scatter):
    result = []
    side = inner + 6
    for j in range(n):
        for i in range(n):
            dx, dy = rng.integers(-5, 6, 2) if scatter else (0, 0)
            left, top = int(x + i * (side + gap) + dx), int(y + j * (side + gap) + dy)
            result.append((left, top, left + side, top + side))
    return result


@dataclass
class Board:
    """A deterministic synthetic board. Coordinates are for scoring only."""

    kind: str
    n: int
    shape: tuple
    reference: tuple | None
    original: np.ndarray | None
    pieces: list
    blanks: list
    sources: list
    targets: list
    seed: int

    def render(
        self, placed=(), *, wrong=None, brightness=0, source_light=0, scale=1.0, noise=0
    ):
        height, width = self.shape
        image = np.full((height, width, 3), (18, 24, 35), np.uint8)
        image[:31] = (40, 45, 59)
        cv2.putText(
            image,
            "Example  /  Board",
            (22, 21),
            0,
            0.51,
            (207, 217, 232),
            1,
            cv2.LINE_AA,
        )
        cv2.putText(
            image,
            "RESET   2x2    3x3    4x4",
            (width - 305, 21),
            0,
            0.5,
            (170, 180, 202),
            1,
            cv2.LINE_AA,
        )

        def frame(bounds, role, content):
            x, y, r, b = bounds
            image[y:b, x:r] = FRAME[role]
            image[y + 3 : b - 3, x + 3 : r - 3] = content

        if self.reference:
            frame(self.reference, "reference", self.original)
        for i in range(self.n * self.n):
            if i in placed:
                item = i if not wrong else wrong.get(i, i)
                frame(self.targets[i], "placed", self.pieces[item])
            else:
                patch = self.pieces[i]
                if source_light:
                    patch = (
                        (patch.astype(np.int16) + source_light)
                        .clip(0, 255)
                        .astype(np.uint8)
                    )
                frame(self.sources[i], "source", patch)
                frame(self.targets[i], "free", self.blanks[i])
        if brightness:
            image = (image.astype(np.int16) + brightness).clip(0, 255).astype(np.uint8)
        if scale != 1.0:
            image = cv2.resize(
                image,
                (round(width * scale), round(height * scale)),
                interpolation=cv2.INTER_LINEAR,
            )
        if noise:
            rng = np.random.default_rng(self.seed + 13)
            delta = rng.integers(-noise, noise + 1, image.shape, dtype=np.int16)
            image = np.uint8((image + delta).clip(0, 255))
        return image

    def identify(self, pair):
        """Decode a proposal using only the external truth boxes."""
        h, w = self.shape

        def point(key, boxes):
            x, y = pair[key]
            return next(
                (
                    i
                    for i, (l, t, r, b) in enumerate(boxes)
                    if l + 4 < x * w < r - 4 and t + 4 < y * h < b - 4
                ),
                None,
            )

        return point("start", self.sources), point("end", self.targets)


def board(seed, kind="puzzle", n=3, layout="normal", family="curves", raster="mask"):
    if n not in (2, 3, 4) or kind not in ("puzzle", "cards"):
        raise ValueError("board parameters")
    rng = np.random.default_rng(seed)
    side = {2: 112, 3: 88, 4: 68}[n]
    count = n * n
    # Vary window size, offsets, drawing locations, and independent orders.
    scatter = layout == "scatter"
    swap = layout == "reverse" or (scatter and bool(seed % 2))
    height, width = (876, 1074) if scatter else (770, 880)
    gap = 18 if scatter else 10
    extent = n * (side + 6) + (n - 1) * gap
    a, b = (width // 4, 3 * width // 4)
    if swap:
        a, b = b, a
    jitter = lambda: int(rng.integers(-34, 35)) if scatter else 0
    x_src = a - extent // 2 + jitter()
    x_dst = b - extent // 2 + jitter()
    y_dst = (height - extent) // 2 + jitter()
    y_src = (
        (height - extent) // 2 + jitter() if kind == "cards" else height - extent - 35
    )
    sources = grid(x_src, y_src, n, side, gap, rng, scatter)
    targets = grid(x_dst, y_dst, n, side, gap, rng, scatter and kind == "cards")
    sources = [sources[i] for i in rng.permutation(count)]
    original = reference = None
    pieces, blanks = [], []
    if kind == "puzzle":
        ox, oy = a - 147 + jitter(), 55 + abs(jitter())
        reference = (ox, oy, ox + 294, oy + 294)
        original = paint(rng, family, n)
        step = 288 // n
        for i in range(count):
            x, y = i % n * step, i // n * step
            interp = int(
                rng.choice([cv2.INTER_NEAREST, cv2.INTER_LINEAR, cv2.INTER_AREA])
            )
            pieces.append(resize(original[y : y + step, x : x + step], side, interp))
            patch = np.full((side, side, 3), (27, 36, 51), np.uint8)
            cv2.putText(
                patch,
                str(i + 1),
                (side // 2 - 13, side // 2 + 6),
                0,
                0.6,
                (180, 186, 205),
                1,
                cv2.LINE_AA,
            )
            blanks.append(patch)
    else:
        targets = [targets[i] for i in rng.permutation(count)]
        shapes = rng.permutation(4)[:n]
        rgb = palette(rng, n)
        # Each colour occurs with multiple shapes, and vice versa.
        for i in range(count):
            shape = int(shapes[i % n])
            tone = rgb[i // n]
            pieces.append(
                figure(shape, tone, side, 0, rng.uniform(0.58, 0.76), raster=raster)
            )
            blanks.append(
                figure(
                    shape,
                    tone,
                    side,
                    int(rng.integers(5, 9)),
                    rng.uniform(0.58, 0.76),
                    raster=raster,
                )
            )
    return Board(
        kind,
        n,
        (height, width),
        reference,
        original,
        pieces,
        blanks,
        sources,
        targets,
        seed,
    )


FLOWERS_URL = "https://storage.googleapis.com/download.tensorflow.org/example_images/flower_photos.tgz"
FLOWERS_HASH = "4c54ace7911aaffe13a365c34f650e71dd5bf1be0a58b464e5a7183e3e595d9c"


def photographs(path, splits):
    """Read only the selected JPEGs in memory. Never extract archive paths."""
    import hashlib
    import re
    import tarfile
    from pathlib import Path

    path = Path(path)
    counts = {"train": 1200, "validation": 120, "test": 180}
    with path.open("rb") as file:
        if hashlib.file_digest(file, "sha256").hexdigest() != FLOWERS_HASH:
            raise ValueError("unexpected TensorFlow Flowers archive")
    with tarfile.open(path, mode="r|gz") as tar:
        for entry in tar:
            if entry.name == "flower_photos/LICENSE.txt":
                rows = tar.extractfile(entry).read().decode().splitlines()
                break
        else:
            raise ValueError("no photo credits")
    selected = {}
    choices = {s: [] for s in counts}
    for row in rows:
        match = re.fullmatch(
            r"(\S+\.jpg) CC-BY by (.*) - (https?://[^ ]+/photos/([^/]+)/.+)", row
        )
        if not match:
            continue
        name, _, _, author = match.groups()
        # Hold out complete Flickr accounts, including related shots.
        bucket = hashlib.sha256(author.lower().encode()).digest()[0] % 10
        split = "test" if bucket == 9 else "validation" if bucket == 8 else "train"
        choices[split].append((name, row))
    for split in splits:
        ordered = sorted(
            choices[split], key=lambda item: hashlib.sha256(item[0].encode()).digest()
        )
        for name, row in ordered[: counts[split]]:
            selected["flower_photos/" + name] = (split, row)
    images = {s: [] for s in splits}
    credits = {s: [] for s in splits}
    with tarfile.open(path, mode="r|gz") as tar:
        for entry in tar:
            if entry.name in selected and entry.isfile():
                split, row = selected[entry.name]
                images[split].append(
                    np.frombuffer(tar.extractfile(entry).read(), np.uint8)
                )
                credits[split].append(row)
    if any(len(images[s]) != counts[s] for s in splits):
        raise ValueError("missing photo or credit")
    return images, credits


def photo_image(jpeg, rng=None):
    original = cv2.cvtColor(cv2.imdecode(jpeg, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    h, w = original.shape[:2]
    side = min(w, h)
    if rng is None:
        x, y = (w - side) // 2, (h - side) // 2
    else:
        side = int(side * rng.uniform(0.65, 1.0))
        x, y = rng.integers(0, w - side + 1), rng.integers(0, h - side + 1)
    cropped = original[y : y + side, x : x + side]
    if rng is not None:
        if rng.random() < 0.5:
            cropped = cropped[:, ::-1]
        cropped = np.rot90(cropped, int(rng.integers(0, 4)))
    return resize(cropped, 288)


def seam_training_art(rng, n, photos):
    """No board graphics or application-specific generator in training."""
    draw = rng.random()
    if photos and draw < 0.35:
        return photo_image(photos[int(rng.integers(len(photos)))], rng)
    if draw < 0.50:
        return paint(rng, ("smooth", "shapes", "stripes")[int(rng.integers(3))], n)
    if draw < 0.70:
        # Two scales of correlated texture. Include smooth, low contrast spans.
        large = rng.integers(0, 255, (5, 5, 3), np.uint8)
        detail = rng.integers(0, 255, (35, 35, 3), np.uint8)
        ratio = rng.uniform(0.035, 0.44)
        return cv2.addWeighted(
            resize(large, 288, cv2.INTER_CUBIC),
            1 - ratio,
            resize(detail, 288, cv2.INTER_CUBIC),
            ratio,
            0,
        )
    axis = int(rng.integers(2))
    a, b = colour(rng), colour(rng)
    result = np.empty((288, 288, 3), np.uint8)
    result[:] = np.linspace(a, b, 288)[:, None, :]
    if axis:
        result = result.transpose(1, 0, 2).copy()
    for _ in range(int(rng.integers(18, 58))):
        centre = np.array(point(rng, 288))
        offsets = rng.integers(-62, 63, (int(rng.integers(3, 9)), 2))
        polygon = cv2.convexHull(np.int32(centre + offsets))
        tone = colour(rng)
        if rng.random() < 0.55:
            cv2.fillConvexPoly(result, polygon, tone)
        else:
            cv2.polylines(
                result, [polygon], True, tone, int(rng.integers(1, 6)), cv2.LINE_AA
            )
    if draw > 0.85:
        for _ in range(70):
            x, y = point(rng, 288)
            cv2.line(result, (x, y), (x + int(rng.integers(6, 33)), y), colour(rng), 1)
    return result


def cut_art(image, n, interpolation):
    k = 288 // n
    size = {2: 112, 3: 88, 4: 68}[n]
    return [
        resize(image[y : y + k, x : x + k], size, interpolation)
        for y in range(0, 288, k)
        for x in range(0, 288, k)
    ]


def jigsaw(seed, n, layout, image, interpolation=cv2.INTER_NEAREST):
    case = board(seed, "puzzle", n, layout, "smooth")
    case.reference = case.original = None
    case.kind = "jigsaw"
    case.pieces = cut_art(image, n, interpolation)
    return case
