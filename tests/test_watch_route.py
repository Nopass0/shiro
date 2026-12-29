"""Pixel tests for tiny list rows, independent of native window automation."""

from pathlib import Path

import cv2
import numpy as np
import pytest

from shira.camera import Camera, Cancelled
from shira.watch import CompactSpan, Index, compact_lines


def sample(dark=False, x=36, suffix=True):
    bg, ink = (33, 246) if dark else (244, 22)
    frame = np.full((146, 255, 3), bg, np.uint8)
    for i, label in enumerate(
        ["ALPHA", "ALPHA 117" if suffix else "ALPHA", "ALPHA 171", "CATALOG"]
    ):
        y = 23 + 18 * i
        cv2.rectangle(frame, (x - 16, y - 11), (x - 2, y + 4), (176, 104, 43), -1)
        cv2.putText(
            frame,
            label,
            (x, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            (ink,) * 3,
            1,
            cv2.LINE_8,
        )
    return frame


def compact(frame, regular=(), limit=18):
    return compact_lines(frame, cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), regular, limit)


@pytest.mark.parametrize("dark", [False, True])
def test_compact_rows_bound_the_whole_label_and_preserve_number_suffixes(dark):
    first = sample(dark)
    boxes = sorted(compact(first), key=lambda x: x[1])
    assert len(boxes) == 4
    assert boxes[1][2] > boxes[0][2] + 16
    assert boxes[2][2] > boxes[0][2] + 16
    assert all(34 <= x <= 38 and 8 <= b - y <= 17 for x, y, _, b in boxes)
    assert len(compact(first, limit=1)) == 1
    assert compact(first, limit=0) == []
    # An already detected row cannot become two apparent targets.
    assert not compact(first, regular=boxes)
    later = sorted(compact(sample(dark, x=78)), key=lambda x: x[1])
    assert later == [(x + 42, y, r + 42, b) for x, y, r, b in boxes]


class FirstPass:
    def read(self, gray, boxes):
        return [("label", 0.95)] * len(boxes)


def test_first_pass_reuses_text_but_never_old_geometry(monkeypatch):
    monkeypatch.setattr("shira.watch.lines", lambda *_: [])
    index = Index(FirstPass())
    old = index(sample())
    assert len(old) == 4 and all(isinstance(item, CompactSpan) for item in old)
    assert index.complete
    current = index(sample(x=85))
    assert all(now[0] > prev[0] for now, prev in zip(current, old, strict=True))
    assert index.read_count == 0
    limited = Index(FirstPass(), limit=3)
    assert len(limited(sample())) == 3 and not limited.complete
    with pytest.raises(Cancelled):
        index(sample(), cancel=lambda: True)


def test_confirmation_keeps_the_icon_out_of_small_crops():
    class Independent:
        def read(self, frame, boxes):
            self.boxes = boxes
            return [("ALPHA", 0.93)] * len(boxes)

    camera = Camera(Path("."), Path("."))
    camera.reader = Independent()
    small = CompactSpan((0.20, 0.20, 0.60, 0.32, "alpha", 0.96))
    normal = tuple(small)
    full = camera.confirm(
        np.zeros((100, 200, 3), np.uint8), [small, normal], lambda: False
    )
    assert len(full) == 2
    assert camera.reader.boxes[0] == (40, 20, 120, 32)
    assert camera.reader.boxes[1][0] < 40
    assert camera.reader.boxes[1][2] > 120


def test_shortcut_underline_is_removed_only_from_the_first_reader(monkeypatch):
    from shira.watch import accelerator_patch

    # A lower horizontal stroke touches a descender, as in a menu label.
    glyph = np.full((18, 42), 255, np.uint8)
    cv2.rectangle(glyph, (4, 3), (11, 11), 0, 1)
    glyph[6:15, 13] = 0
    glyph[13, 4:14] = 0
    original = glyph.copy()
    patch = accelerator_patch(glyph)
    assert patch is not None
    assert np.all(patch[13, 4:13] == 255)
    assert patch[13, 13] == 0 and np.array_equal(glyph, original)
    plain = glyph.copy()
    plain[13, 4:13] = 255
    plain[13, 22:31] = 0
    assert accelerator_patch(plain) is None
    assert accelerator_patch(np.full_like(glyph, 255)) is None
    assert accelerator_patch(np.zeros_like(glyph)) is None

    class Reader:
        def read(self, crop, boxes):
            assert np.array_equal(crop, patch)
            return [("label", 1.0)]

    raw = cv2.cvtColor(glyph, cv2.COLOR_GRAY2BGR)
    monkeypatch.setattr("shira.watch.lines", lambda *_: [(0, 0, 42, 18)])
    monkeypatch.setattr("shira.watch.compact_lines", lambda *_: [])
    index = Index(Reader())
    assert len(index(raw)) == 1
    assert np.array_equal(raw[:, :, 0], original)


def test_same_name_twice_keeps_two_boxes_and_does_not_assume_uniqueness():
    boxes = compact(sample(suffix=False))
    assert len(boxes) == 4
    short = sorted(boxes, key=lambda r: r[1])[:2]
    assert short[0][0] == short[1][0] and short[0][2] == short[1][2]
    assert short[0][3] < short[1][1]


def test_second_reader_reuses_only_identical_padded_batch(monkeypatch):
    from types import SimpleNamespace

    from shira.watch import Watch

    calls = []
    clock = SimpleNamespace(now=0)
    monkeypatch.setattr(
        "shira.watch.time", SimpleNamespace(monotonic=lambda: clock.now)
    )

    def confirm(frame, checks, cancel):
        calls.append(tuple(checks))
        return [(*p[:4], p[4], 0.98) for p in checks]

    watcher = Watch(Path("models"), confirm)
    cam = np.full((100, 200, 3), 170, np.uint8)
    line = (0.20, 0.20, 0.60, 0.32, "alpha", 0.96)
    other = (0.20, 0.68, 0.60, 0.8, "alpha 7", 0.96)
    parts = [line, other]

    def check(count, changes=parts):
        _, watcher._confirmed = watcher._verify(cam, changes, lambda: False)
        assert len(calls) == count

    check(1)
    # Outside both crops. Preserve the batch but never extend its deadline.
    cam[2, 198, 0] -= 25
    clock.now = 1.99
    check(1)
    clock.now = 2.01
    check(2)
    # Adjacent pixels in the PP-OCR margin belong to the input.
    cam[18, 58, 2] -= 1
    check(3)
    # Same pixels in a different order can change batch padding.
    check(4, list(reversed(parts)))
    check(5, parts[:1])
    check(5, parts[:1])
    check(6, [CompactSpan(line)])
    watcher.reset()
    assert watcher._confirmed is None
    check(7, [CompactSpan(line)])
    with pytest.raises(Cancelled):
        watcher._verify(cam, [CompactSpan(line)], lambda: True)
    assert watcher._confirmed is None


def test_fresh_detections_veto_cached_exact_confirmations():
    from types import SimpleNamespace

    from shira.watch import Watch

    frame = np.full((100, 200, 3), 174, np.uint8)
    line = (0.20, 0.20, 0.60, 0.32, "alpha", 0.97)
    second = (0.20, 0.50, 0.60, 0.62, "alpha", 0.96)
    items, confirmations, ranks = [line], [], []

    class IndexStub:
        complete = True

        def __call__(self, frame, cancel):
            return list(items)

        def clear(self):
            pass

    def full(frame, checks, cancel):
        confirmations.append(len(checks))
        return list(checks)

    def rank(target, readings):
        ranks.append(tuple(readings))
        return [(1.0, item) for item in readings]

    watcher = Watch(Path("models"), full)
    watcher.index = IndexStub()
    watcher.ranker = SimpleNamespace(rank=rank, threshold=0.8)

    def verify(stream=3):
        frame[4, 0, 1] += 1  # Changing background, unaffected candidate boxes.
        return watcher.locate(frame, stream, "alpha")

    assert verify()["safe"]
    assert verify()["safe"]
    assert confirmations == [1] and len(ranks) == 2
    items.append(second)
    assert not verify()["unique"] and confirmations == [1, 2]
    items.pop()
    assert verify()["safe"] and confirmations == [1, 2, 1]
    assert verify(4)["safe"] and confirmations == [1, 2, 1, 1]
    items.append((*second[:4], "Password", 0.96))
    assert verify(4)["protected"]
    assert watcher._confirmed is None and watcher.last is None
