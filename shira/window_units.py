"""Single-threaded OCR for already-localized captions. No external dictionary."""

from __future__ import annotations

import re

import cv2
import numpy as np

from .printnet import ALPHABET
from .quick_ocr import check, prepare

EXTRA = "₽$€%,.:-/№"
SYMBOLS = ALPHABET + EXTRA


def decode(logits):
    """Use the first time step of each CTC run for a per-glyph score."""
    top = np.argmax(logits, axis=2)
    first = top != 0
    first[:, 1:] &= top[:, 1:] != top[:, :-1]
    rows, steps = np.nonzero(first)
    ids = top[rows, steps]
    emitted = logits[rows, steps]
    emitted -= emitted[np.arange(len(emitted)), ids, None]
    prob = 1.0 / np.exp(emitted).sum(axis=1)
    scores = np.bincount(rows, weights=prob, minlength=len(logits))
    counts = np.bincount(rows, minlength=len(logits))
    words = []
    start = 0
    for count, score in zip(counts, scores, strict=True):
        text = "".join(SYMBOLS[i - 1] for i in ids[start : start + count]).strip()
        words.append((text, float(score / count) if count else 0.0))
        start += count
    return words


def session(path):
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = opts.inter_op_num_threads = 1
    opts.enable_cpu_mem_arena = False
    opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
    return ort.InferenceSession(
        path if isinstance(path, bytes) else str(path),
        sess_options=opts,
        providers=["CPUExecutionProvider"],
    )


class CaptionReader:
    def __init__(self, path):
        cv2.setNumThreads(1)
        self.net = session(path)
        signature = self.net.get_inputs()[0]
        if (
            signature.name != "ink"
            or signature.shape[1:] != [1, 32, "width"]
            or self.net.get_outputs()[0].shape[-1] != len(SYMBOLS) + 1
        ):
            raise ValueError("wrong caption reader")

    def read_all(self, gray, boxes, cancel):
        values = self._read(gray, boxes, cancel)
        # A ruble symbol may resemble the stem of a Cyrillic р at one
        # sampling height. Resolve a *separate unit* by a two-view vote.
        repeat = [
            i
            for i, (text, _) in enumerate(values)
            if re.search(r"(?:^|[\s0-9,:.])[рp₽$€%]$", text)
        ]
        if repeat:
            selected = [boxes[i] for i in repeat]
            low = self._read(gray, selected, cancel, height=16)
            high = self._read(gray, selected, cancel, height=26)
            for i, a, b in zip(repeat, low, high, strict=True):
                primary = values[i]
                if a[0] and a[0] == b[0] and min(a[1], b[1]) >= 0.82:
                    values[i] = (a[0], min(a[1], b[1]))
                elif primary[0] not in (a[0], b[0]):
                    values[i] = ("", 0.0)
        return values

    def labels(self, gray, boxes, cancel):
        """Check short labels at two additional heights on compact forms."""
        values = self.read_all(gray, boxes, cancel)
        if not 1 <= len(boxes) <= 24:
            return values
        ids = [
            i
            for i, (text, score) in enumerate(values)
            if text and text.isalpha() and (score < 0.97 or text.isascii())
        ]
        if not ids:
            return values
        selected = [boxes[i] for i in ids]
        low = self._read(gray, selected, cancel, height=17)
        high = self._read(gray, selected, cancel, height=25)
        for i, a, b in zip(ids, low, high, strict=True):
            if a[0].isalpha() and a[0] == b[0] and min(a[1], b[1]) >= 0.82:
                values[i] = (a[0], min(a[1], b[1]))
        return values

    def _read(self, gray, boxes, cancel, *, height=22):
        samples = []
        output = [("", 0.0)] * len(boxes)
        for i, box in enumerate(boxes):
            if i % 16 == 0:
                check(cancel)
            image = prepare(gray, box, height, 372)
            if image is not None:
                samples.append((i, image))
        samples.sort(key=lambda s: s[1].shape[1])
        for j in range(0, len(samples), 10):
            check(cancel)
            batch = samples[j : j + 10]
            width = min(384, ((batch[-1][1].shape[1] + 31) // 16) * 16)
            x = np.zeros((len(batch), 1, 32, width), np.float32)
            for i, (_, im) in enumerate(batch):
                h, w = im.shape
                y = (32 - h) // 2
                x[i, 0, y : y + h, 5 : 5 + w] = im / 255
            logits = self.net.run(None, {"ink": x})[0]
            for (index, _), reading in zip(batch, decode(logits), strict=True):
                output[index] = reading
        check(cancel)
        return output
