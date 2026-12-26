"""A bounded, one-thread OCR index for a live sequence of BGR frames.

Only exact grayscale digests and readings survive between calls. Positions are
reused only on a full-frame match. Call clear() when the selected stream changes.
"""

from __future__ import annotations

import hashlib
import re
import time
from pathlib import Path

import numpy as np

from .printnet import ALPHABET, lines

DATE = re.compile(
    r"(?<!\d)(0?[1-9]|[12]\d|3[01])\s*([а-яё]{3,10})\s*([01]\d|2[0-3])(?:\s*[^\d\s]?\s*)([0-5]\d)$"
)
MONTHS = frozenset(
    [
        "января",
        "февраля",
        "марта",
        "апреля",
        "мая",
        "июня",
        "июля",
        "августа",
        "сентября",
        "октября",
        "ноября",
        "декабря",
    ]
)


def check(cancel):
    if cancel():
        from .camera import Cancelled

        raise Cancelled()


def prepare(gray, box, height=22, span=180):
    """Return fitted RGB-independent ink and preserve the reader's pixel grid."""
    import cv2

    x, y, r, b = box
    patch = gray[max(y, 0) : max(b, 0), max(x, 0) : max(r, 0)]
    if patch.size < 15:
        return None
    edge = np.concatenate((patch[0], patch[-1], patch[:, 0], patch[:, -1]))
    mid = edge.size // 2
    edge.partition((mid - 1, mid))
    background = (int(edge[mid - 1]) + int(edge[mid])) * 0.5
    distance = patch.astype(np.float32)
    distance -= background
    np.abs(distance, out=distance)
    rank = -max(2, distance.size // 50)
    high = float(np.partition(distance.ravel(), rank)[rank])
    if high < 13:
        return None
    fg = cv2.compare(distance, max(12.0, high * 0.36), cv2.CMP_GE)
    rows = cv2.reduce(fg, 1, cv2.REDUCE_SUM, dtype=cv2.CV_32S).ravel()
    fg[rows > 0.85 * 255 * fg.shape[1]] = 0
    cols = cv2.reduce(fg, 0, cv2.REDUCE_SUM, dtype=cv2.CV_32S).ravel()
    fg[:, cols > 0.89 * 255 * fg.shape[0]] = 0
    x, y, w, h = cv2.boundingRect(fg)
    if min(w, h) < 2:
        return None
    factor = min(height / h, span / w)
    ww, hh = max(1, round(w * factor)), max(2, round(h * factor))
    sample = cv2.resize(
        distance[y : y + h, x : x + w], (ww, hh), interpolation=cv2.INTER_LINEAR
    )
    return cv2.convertScaleAbs(sample, alpha=255 / high)


def decode(logits):
    """Vectorized CTC collapse. Softmax is needed only at emitted characters."""
    ids = logits.argmax(axis=2)
    mask = ids != 0
    mask[:, 1:] &= ids[:, 1:] != ids[:, :-1]
    row, col = np.nonzero(mask)
    values = logits[row, col]
    labels = ids[row, col]
    values -= values[np.arange(len(values)), labels, None]
    np.exp(values, out=values)
    probabilities = 1.0 / values.sum(1)
    counts = np.bincount(row, minlength=len(logits))
    totals = np.bincount(row, weights=probabilities, minlength=len(logits))
    text = "".join(ALPHABET[i - 1] for i in labels)
    at = 0
    output = []
    for length, total in zip(counts, totals, strict=True):
        end = at + length
        output.append((text[at:end].strip(), float(total / length) if length else 0.0))
        at = end
    return output


def clock_punctuation(text, patch):
    """Only restore a time separator if two isolated dots are present in pixels.

    Never insert or replace a digit. Reject other date formats and missing dots.
    """
    import cv2

    hit = DATE.search(text)
    if not hit or hit[2] not in MONTHS:
        return text
    h, w = patch.shape
    if h < 8 or w < 3 * h:
        return text
    bg = int(np.median(np.concatenate((patch[0], patch[-1]))))
    delta = cv2.absdiff(patch, bg)
    peak = int(delta.max())
    if peak < 15:
        return text
    mask = cv2.compare(delta, peak * 0.36, cv2.CMP_GE)
    _, _, stats, _ = cv2.connectedComponentsWithStats(mask)
    dots = []
    commas = []
    for x, y, a, b, _ in stats[1:].tolist():
        if a <= max(2, h * 0.16) and b <= max(2, h * 0.22) and x > w * 0.45:
            dots.append((x + a * 0.5, y + b * 0.5))
        if a <= max(2, h * 0.2) and b <= max(3, h * 0.33) and y + b * 0.5 > h * 0.52:
            commas.append(x + a * 0.5)
    for x, y in dots:
        if not (w - 1.7 * h < x < w - 0.52 * h and 0.16 * h < y < 0.51 * h):
            continue
        if any(
            abs(u - x) < max(1.5, h * 0.08) and 0.2 * h < v - y < 0.58 * h
            for u, v in dots
        ):
            comma = any(0.73 * h < x - u < 1.8 * h for u in commas)
            prefix = text[: hit.start()].rstrip()
            return (
                prefix + " " if prefix else ""
            ) + f"{hit[1]} {hit[2]}{',' if comma else ''} {hit[3]}:{hit[4]}"
    return text


class QuickReader:
    """Read the original static model or a converted variable-width model."""

    def __init__(
        self,
        path,
        *,
        margin=16,
        batch=10,
        punctuation=True,
        arena=True,
        height=22,
        span=180,
    ):
        import cv2
        import onnxruntime as ort

        cv2.setNumThreads(1)
        if not (0 <= margin <= 192 and 1 <= batch <= 32):
            raise ValueError("OCR reader options")
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        opts.inter_op_num_threads = 1
        opts.enable_cpu_mem_arena = arena
        opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
        data = path if isinstance(path, bytes) else str(Path(path))
        self.net = ort.InferenceSession(
            data, sess_options=opts, providers=["CPUExecutionProvider"]
        )
        inp = self.net.get_inputs()[0]
        if (
            inp.name != "ink"
            or len(inp.shape) != 4
            or inp.shape[1:3] != [1, 32]
            or inp.shape[3] not in (None, "width", 192)
            or self.net.get_outputs()[0].shape[-1] != len(ALPHABET) + 1
        ):
            raise ValueError("Unexpected print model")
        self.dynamic = not isinstance(inp.shape[3], int)
        if not (12 <= height <= 28 and 128 <= span <= (372 if self.dynamic else 180)):
            raise ValueError("Ink size outside the model input")
        self.height = height
        self.span = span
        self.maximum = ((span + 27) // 16) * 16
        self.margin = margin
        self.batch = batch
        self.punctuation = punctuation
        self.profile = None

    def read(self, gray, boxes):
        return self.read_all(gray, boxes, lambda: False)

    def read_all(self, gray, boxes, cancel):
        profile = self.profile
        if profile is not None:
            start = time.process_time_ns()
        groups = {}
        results = [("", 0.0)] * len(boxes)
        for i, box in enumerate(boxes):
            if i % 24 == 0:
                check(cancel)
            ink = prepare(gray, box, self.height, self.span)
            if ink is None:
                continue
            width = 192
            if self.dynamic:
                required = 5 + ink.shape[1] + self.margin
                width = min(self.maximum, max(32, ((required + 15) // 16) * 16))
            groups.setdefault(width, []).append((i, ink))
        if profile is not None:
            profile["crop_ns"] += time.process_time_ns() - start
            start = time.process_time_ns()
        for width, items in groups.items():
            for j in range(0, len(items), self.batch):
                check(cancel)
                chunk = items[j : j + self.batch]
                x = np.zeros((len(chunk), 1, 32, width), np.uint8)
                for row, (_, ink) in enumerate(chunk):
                    h, w = ink.shape
                    top = (32 - h) // 2
                    x[row, 0, top : top + h, 5 : 5 + w] = ink
                inputs = x.astype(np.float32)
                inputs /= 255.0
                if profile is not None:
                    profile["pack_ns"] += time.process_time_ns() - start
                    profile["pixels"] += inputs.size
                    profile["items"] += len(inputs)
                    profile["batches"] += 1
                    start = time.process_time_ns()
                logits = self.net.run(None, {"ink": inputs})[0]
                if profile is not None:
                    profile["net_ns"] += time.process_time_ns() - start
                    start = time.process_time_ns()
                for (i, _), (text, conf) in zip(chunk, decode(logits), strict=True):
                    if self.punctuation and text[-1:].isdigit() and len(text) >= 8:
                        x0, y0, x1, y1 = boxes[i]
                        text = clock_punctuation(text, gray[y0:y1, x0:x1])
                    results[i] = text, conf
                if profile is not None:
                    profile["decode_ns"] += time.process_time_ns() - start
                    start = time.process_time_ns()
        return results


class QuickIndex:
    """An exact per-stream index. Uses no historical position on a changed frame."""

    def __init__(self, reader, limit=220, *, history=3, ttl=8.0, split=False):
        import cv2

        if not (1 <= limit <= 1024 and 1 <= history <= 8 and 0 <= ttl <= 8):
            raise ValueError("OCR index options")
        cv2.setNumThreads(1)
        self.limit = limit
        self.history = history
        self.split = split
        self.reader = reader
        self.ttl = ttl
        self.profile = None
        self.clear()

    def clear(self):
        self.cache = {}
        self.last = None
        self.recent = 0.0
        self.read_count = 0
        self.complete = False
        self.generation = 0

    def __call__(self, screen, cancel=lambda: False):
        import cv2

        profile = self.profile
        if profile is not None:
            start = time.process_time_ns()
        check(cancel)
        gray = cv2.cvtColor(screen, cv2.COLOR_BGR2GRAY)
        h, w = gray.shape
        sig = (h, w, self.limit, self.split, hashlib.sha256(gray).digest())
        now = time.monotonic()
        if now - self.recent > self.ttl:
            self.clear()
        if profile is not None:
            profile["frame_ns"] += time.process_time_ns() - start
            start = time.process_time_ns()
        if self.last is not None and self.last[0] == sig:
            check(cancel)
            self.read_count = 0
            return list(self.last[1])

        boxes = (detailed_lines if self.split else lines)(gray, self.limit + 1)
        if profile is not None:
            profile["lines_ns"] += time.process_time_ns() - start
            start = time.process_time_ns()
        check(cancel)
        generation = self.generation + 1
        cache = {
            key: entry
            for key, entry in self.cache.items()
            if generation - entry[0] <= self.history and now - entry[1] <= self.ttl
        }
        fresh = {}
        locations = []
        for box in boxes[: self.limit]:
            x, y, r, b = box
            patch = np.ascontiguousarray(gray[y:b, x:r])
            key = (patch.shape, hashlib.sha256(patch).digest())
            locations.append((box, key))
            if key not in cache:
                fresh[key] = box
        if profile is not None:
            profile["lookup_ns"] += time.process_time_ns() - start
        if fresh:
            batch = list(fresh.values())
            if hasattr(self.reader, "read_all"):
                outputs = self.reader.read_all(gray, batch, cancel)
            else:
                outputs = []
                for i in range(0, len(batch), 12):
                    check(cancel)
                    outputs.extend(self.reader.read(gray, batch[i : i + 12]))
            for key, pair in zip(fresh, outputs, strict=True):
                cache[key] = (generation, now, pair)
        check(cancel)
        out = []
        for (x, y, r, b), key in locations:
            pair = cache[key][2]
            cache[key] = (generation, now, pair)
            text, confidence = pair
            if text and confidence >= 0.53:
                out.append((x / w, y / h, r / w, b / h, text, confidence))
        self.complete = len(boxes) <= self.limit
        self.cache = {
            key: item
            for key, item in cache.items()
            if generation - item[0] < self.history
        }
        self.last = (sig, tuple(out))
        self.generation = generation
        self.read_count = len(fresh)
        self.recent = time.monotonic()
        return out


def fragments(gray, box):
    """Subdivide a long run at measured whitespace without chopping glyphs."""
    import cv2

    x, y, r, b = box
    pixels = gray[y:b, x:r]
    h, w = pixels.shape
    if h < 12 or w > h * 105:
        return []
    bg = int(np.median(np.concatenate([pixels[0], pixels[-1]])))
    ink = cv2.absdiff(pixels, bg)
    cutoff = max(12.0, float(ink.max()) * 0.28)
    stops = np.flatnonzero(ink.max(axis=0) > cutoff)
    borders = stops[:-1][np.diff(stops) > max(2, h * 0.15)]
    if not len(borders):
        return []
    edges = [int(j) + 2 for j in borders if h * 1.5 < j < w - h * 1.5]
    if not edges:
        return []
    result = []
    right = w
    while right > h * 10.7 and len(result) < 14:
        choices = [i for i in edges if h * 3.6 < right - i <= h * 11]
        if not choices:
            return []
        split = min(choices, key=lambda i: abs((right - i) - h * 7.8))
        result.append((x + split, y, x + right, b))
        right = split
    if right <= h * 10.7:
        result.append((x, y, x + right, b))
    return result


def detailed_lines(gray, limit):
    """Preserve the character detector's priorities, then use its long contours.

    The narrow and broad passes share one threshold image. The optional extra
    fragments never displace a normal proposal when the budget is exhausted.
    """
    import cv2

    h, w = gray.shape
    gradients = cv2.convertScaleAbs(cv2.Sobel(gray, cv2.CV_16S, 1, 0, ksize=3))
    binary = cv2.threshold(gradients, 88, 255, cv2.THRESH_BINARY)[1]
    tall = cv2.morphologyEx(binary, cv2.MORPH_OPEN, np.ones((22, 1), np.uint8))
    candidates = []
    extra = []
    for low, high, radius, mask in (
        (5, 23, 3, cv2.subtract(binary, tall)),
        (15, 42, 7, binary),
    ):
        joined = cv2.morphologyEx(
            mask, cv2.MORPH_CLOSE, np.ones((3, radius + 1), np.uint8)
        )
        joined = cv2.dilate(joined, np.ones((1, 2 * radius + 1), np.uint8))
        for curve in cv2.findContours(joined, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)[
            0
        ]:
            x, y, width, height = cv2.boundingRect(curve)
            length = width - radius * 2
            if not low <= height <= high or length < height * (
                0.7 if height >= 11 else 1.0
            ):
                continue
            left = x + radius
            right = left + length
            density = cv2.countNonZero(mask[y : y + height, left:right]) / (
                length * height
            )
            if not 0.09 < density < 0.87:
                continue
            box = (
                max(0, left - 2),
                max(0, y - 2),
                min(w, right + 2),
                min(h, y + height + 2),
            )
            if length >= height * 16.8:
                if low == 5 and height >= 8:
                    extra.append(box)
                continue
            score = (
                min(2, length / height) * 0.35
                + 0.25 * min(1, height / 10)
                + min(density, 0.36)
            )
            candidates.append((score, box))

    seen = set()

    def unique(box):
        x, y, r, b = box
        key = ((x + r) // 10, (y + b) // 8, (r - x) // 7)
        if key in seen:
            return False
        seen.add(key)
        return True

    boxes = []
    for _, box in sorted(candidates, reverse=True):
        if unique(box):
            boxes.append(box)
            if len(boxes) >= limit:
                return boxes
    for line in sorted(extra, key=lambda v: v[1]):
        for box in fragments(gray, line):
            if unique(box):
                boxes.append(box)
                if len(boxes) >= limit:
                    return boxes
    return boxes
