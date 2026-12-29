"""Learn where to point from prior demonstrations and RGB frames.

No executors live here. Every call reconstructs proposals from CURRENT pixels.
No window handle, element id, screenshot name, step number or stored coordinate
is an input to the ranker. Teacher boxes are used by the trainer only.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .printnet import PrintReader
from .read_target import LOOKALIKE, bits, lcs, normalized
from .watch import Index

DAYS = re.compile(
    r"\d{1,2}\s*[а-яa-z]{3,12}[\s,]+\s*\d\d[:\sа-яa-z0-9]?\d\d", re.IGNORECASE
)
QUOTE = re.compile("«([^»]+)»")
NUMBERS = re.compile(r"[0-9]+")
WORDS = re.compile("[а-яa-z0-9]+", re.IGNORECASE)


def plain(s):
    return normalized(s).replace(" ", "").translate(LOOKALIKE)


def ratio(x, y):
    if not x or not y:
        return 0.0
    if x == y:
        return 1.0
    return 2 * lcs(bits(x), y) / (len(x) + len(y))


def tokens(s):
    return {w[:5] for w in normalized(s).translate(LOOKALIKE).split() if len(w) > 2}


def comparable(s):
    return "".join(c for c in s if c.isdigit())


def time_score(a, b):
    """A missing colon may be read as a digit between hour and minute."""
    x, y = comparable(a), comparable(b)
    if len(x) < 4 or len(y) < 4:
        return 0.0
    if x == y:
        return 1.0
    if len(x) > len(y):
        x, y = y, x
    if len(y) == len(x) + 1 and x == y[:-3] + y[-2:]:
        return 0.97
    return 0.55 * ratio(x, y)


def text_key(s):
    # Digits are always read from the current screen. Do not memorize dates.
    return normalized(NUMBERS.sub(" ", s))


def goal_key(s):
    return plain(DAYS.sub(" дата ", QUOTE.sub(" слово ", s)))


@dataclass(frozen=True)
class Mark:
    x: int
    y: int
    r: int
    b: int
    text: str
    conf: float
    point: tuple[int, int]
    below: bool
    bordered: bool
    tone: tuple[float, ...]
    neighbours: str
    coverage: float = 0.0

    def inside(self, box):
        x, y, w, h = box
        i, j = self.point
        return x <= i < x + w and y <= j < y + h


def _tone(bgr):
    # Constant size scratch space independent of screen area.
    import cv2

    patch = cv2.resize(bgr, (18, 8), interpolation=cv2.INTER_AREA).astype("f")
    a = np.median(patch, axis=(0, 1))
    return (
        float(a.mean() / 255),
        float((a.max() - a.min()) / 255),
        float(np.mean(np.abs(patch - a)) / 128),
    )


def frames(gray):
    """Contours for surrounding controls, empty fields and tabular regions."""
    import cv2

    mask = cv2.Canny(gray, 8, 16)
    rects = []
    for contour in cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)[0]:
        x, y, w, h = cv2.boundingRect(contour)
        if 26 <= h <= 136 and w > 28 and cv2.contourArea(contour) > 0.8 * w * h:
            rects.append((x, y, x + w, y + h))
    return rects[:480]


def marks(bgr, parts):
    import cv2

    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    H, W = gray.shape
    regions = frames(gray)
    positions = [
        (round(x * W), round(y * H), round(r * W), round(b * H), s, p)
        for x, y, r, b, s, p in parts
        if s and p >= 0.53
    ]
    out = []
    for x, y, r, b, t, p in positions:
        i, j = (x + r) // 2, (y + b) // 2
        matches = [v for v in regions if v[0] <= i <= v[2] and v[1] <= j <= v[3]]
        field = [
            v
            for v in regions
            if v[0] - 5 <= x <= v[0] + 16
            and 0 <= v[1] - b <= 18
            and v[2] - v[0] >= 66
            and 29 <= v[3] - v[1] <= 125
        ]
        tone = _tone(bgr[y:b, x:r])
        nearby = " ".join(
            s
            for u, v, q, k, s, _ in positions
            if abs((v + k) // 2 - j) < max(6, (b - y) * 0.52) and (q <= x or u >= r)
        )
        coverage = min(
            1.0, max(((r - x) / (q - u) for u, _, q, _ in matches), default=0.0)
        )
        out.append(
            Mark(x, y, r, b, t, p, (i, j), False, bool(matches), tone, nearby, coverage)
        )
        if field:
            u, v, q, k = min(field, key=lambda a: (abs(a[0] - x), a[1]))
            out.append(
                Mark(
                    x,
                    y,
                    r,
                    b,
                    t,
                    p,
                    ((u + q) // 2, (v + k) // 2),
                    True,
                    True,
                    tone,
                    nearby,
                )
            )
    return out


def context(goal, bank):
    g = goal_key(goal)
    key = g if g in bank else max(bank, key=lambda k: ratio(k, g), default=g)
    q = QUOTE.findall(goal)
    stamp = DAYS.search(goal)
    dt = stamp[0] if stamp else ""
    cue = plain(q[0]) if q else ""
    return tokens(goal), cue, dt, bank.get(key, {}), ratio(g, key)


def features(goal, nodes, bank):
    """Action-independent features and a learned query/caption association."""
    words, cue, stamp, examples, agreement = context(goal, bank)
    field = "поле" in goal.lower()
    scroll = "прокрут" in goal.lower()
    columns = []
    # Compare a small set of recurrent captions, unrelated to pixel positions.
    frequent = examples.get("terms", [])
    for v in nodes:
        t = v.text
        a = plain(t)
        own = tokens(t)
        pair = words & own
        side = plain(v.neighbours)
        whole = text_key(t)
        at = DAYS.search(t)
        score = time_score(stamp, t) if at and stamp else 0.0
        prior = max((w * ratio(whole, name) for name, w in frequent), default=0.0)
        exact = max((w for name, w in frequent if name == whole), default=0.0)
        cue_match = ratio(cue, a)
        same_row = float(bool(cue and cue in side))
        history = examples.get("below", 0.0)
        width, height = v.r - v.x, v.b - v.y
        numeric = sum(c.isdigit() for c in t) / len(t)
        columns.append(
            [
                prior * agreement,
                exact * agreement,
                prior,
                exact,
                float(bool(exact)),
                agreement,
                float(bool(cue)),
                cue_match,
                float(cue == a and bool(cue)),
                float(bool(cue) and cue in a),
                len(pair) / max(1, len(own)),
                len(pair) / max(1, len(words)),
                float(bool(pair)),
                float(bool(stamp)),
                score,
                score >= 0.95,
                ratio(plain(stamp), a) if stamp else 0.0,
                same_row,
                score * same_row,
                float(bool(at)),
                numeric,
                float(v.below),
                float(v.bordered),
                field,
                scroll,
                history,
                v.below * history,
                (v.below == bool(history)),
                v.conf,
                v.conf >= 0.9,
                min(1.0, len(a) / 16.0),
                min(1.0, height / 34),
                min(1.0, width / 210),
                min(1.0, len(WORDS.findall(v.neighbours)) / 12),
                min(1.0, len(WORDS.findall(t)) / 4),
                *v.tone,
                len(tokens(v.neighbours) & set(examples.get("row", [])))
                / max(1, len(examples.get("row", []))),
                float(t[-1].isalpha()),
                float(bool(NUMBERS.search(t))),
                v.coverage,
                v.coverage > 0.45,
                cue_match * v.coverage,
                prior * v.coverage,
                v.bordered and v.coverage < 0.24,
                v.bordered and v.coverage < 0.24 and scroll,
                min(1.0, len(t.split()) / 6.0),
                float(bool(at)) * scroll,
                score * (1.0 - v.below),
                prior * v.bordered,
                cue_match * v.bordered,
                cue_match * history * v.below,
            ]
        )
    return np.asarray(columns, "f")


def logits(x, weights):
    for j in range(3):
        x = x @ weights[f"w{j}"] + weights[f"b{j}"]
        if j < 2:
            x = np.maximum(x, 0)
    return x.reshape(-1)


class Sight:
    """A point policy. The only inputs are a viewport PNG and one instruction."""

    def __init__(self, root=Path("models"), *, weights=None, reader=None):
        import json

        import cv2

        cv2.setNumThreads(1)
        with np.load(weights or root / "sight.npz", allow_pickle=False) as f:
            self.weights = {k: f[k] for k in f.files if k != "bank"}
            self.bank = json.loads(f["bank"].tobytes())
        self.index = Index(PrintReader(reader or root / "display.onnx"), limit=310)
        self.nodes = []
        self.ranked = []
        self.shape = ()

    def scan(self, png):
        import struct

        import cv2

        if not (
            isinstance(png, bytes)
            and 24 <= len(png) <= 12 * 1024**2
            and png.startswith(b"\x89PNG\r\n\x1a\n")
            and png[12:16] == b"IHDR"
            and all(16 <= d <= 4096 for d in struct.unpack(">II", png[16:24]))
        ):
            raise ValueError("viewport")
        image = cv2.imdecode(
            np.frombuffer(png, np.uint8),
            cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION,
        )
        if image is None:
            raise ValueError("viewport")
        self.shape = image.shape[:2]
        self.nodes = marks(image, self.index(image))
        self.ranked = []
        return image

    def choose(self, goal):
        if not self.nodes:
            return None
        x = features(goal, self.nodes, self.bank)
        scores = logits(x, self.weights)
        self.ranked = sorted(
            zip(map(float, scores), self.nodes), key=lambda row: -row[0]
        )
        return self.ranked[0][1].point

    def __call__(self, png, goal):
        self.scan(png)
        return self.choose(goal)
