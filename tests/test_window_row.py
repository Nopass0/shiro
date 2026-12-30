"""Read-only list hints through the real Camera worker on synthetic Win32 pixel data."""

from __future__ import annotations

import base64
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from shira.camera import Camera, Cancelled
from shira.window_row import MAX_PROPOSALS, VisibleRow, fields

ROOT = Path(__file__).resolve().parents[1]
SAMPLES = ROOT / "data/window-row"


def pixels(name):
    manifest = json.loads((ROOT / "reports/window-list-origin.json").read_text("utf8"))
    raw = (SAMPLES / name).read_bytes()
    assert hashlib.sha256(raw).hexdigest() == manifest["sha256"][name]
    return cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)


def packet(frame, query, stream=790):
    h, w = frame.shape[:2]
    return {
        "op": "watch",
        "width": w,
        "height": h,
        "target": f"На форме строка «{query}»",
        "hint": True,
        "stream": stream,
        "rgb": base64.b64encode(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)).decode("ascii"),
    }


def locate(camera, frame, label, stream=790):
    result = camera.inspect(packet(frame, label, stream))
    assert result["hint"] and not result["safe"] and not result["unique"]
    assert "action" not in result and camera.watcher.pointer is None
    assert camera.watcher.paper is None
    if not result["found"]:
        return None
    assert result["source"] == "list-row" and result["label"] == label
    assert result["confidence"] >= 0.9
    return [
        round(z * n)
        for z, n in zip(result["bbox"], frame.shape[1::-1] * 2, strict=True)
    ]


@pytest.mark.parametrize(
    ("name", "label", "point"),
    [
        ("case-06-start.png", "Резерв 54527", (65, 111)),
        ("case-10-start.png", "Резерв 64164", (65, 44)),
        ("case-05-before.png", "Report 44456", (63, 270)),
        ("case-28-before.png", "Заявка 17781", (67, 232)),
    ],
)
@pytest.mark.parametrize(("top", "pad"), [(0, 0), (26, 3), (44, 12)])
def test_visible_row_at_two_scales_and_languages(name, label, point, top, pad):
    screen = cv2.copyMakeBorder(
        pixels(name), top, pad, pad, pad, cv2.BORDER_CONSTANT, value=(0, 0, 0)
    )
    camera = Camera(None, ROOT / "models")
    where = locate(camera, screen, label)
    assert where is not None
    x, y = point
    l, t, r, b = where
    assert l <= x + pad < r and t <= y + top < b
    assert where == locate(camera, screen, label)


def test_moving_duplicate_and_disappearing_rows():
    frame = pixels("case-06-start.png")
    q = "Резерв 54527"
    camera = Camera(None, ROOT / "models")
    original = locate(camera, frame, q)
    shifted = frame.copy()
    shifted[95:129], shifted[245:279] = frame[245:279], frame[95:129]
    moved = locate(camera, shifted, q)
    assert original and moved and moved[1] - original[1] == 150
    duplicate = shifted.copy()
    duplicate[95:129] = frame[95:129]
    assert locate(camera, duplicate, q) is None
    assert locate(camera, moved_frame := np.full_like(frame, 252), q) is None
    assert not camera.watcher.index.cache
    assert locate(camera, frame, q) == original
    assert locate(camera, frame, "Резерв 54528") is None
    assert locate(camera, frame, "Разерв 54527") is None
    assert locate(camera, moved_frame, q, 791) is None


def test_no_ink_no_digits_no_click_or_advisor(monkeypatch):
    frame = pixels("case-05-before.png")
    camera = Camera(None, ROOT / "models")
    label = "Report 44456"
    assert locate(camera, frame, label)
    row = camera.watcher.rows
    for q in [
        "Report 4445",
        "Repo 44456",
        "Report 444560",
        "Report 44456.",
        "Report  44456",
        "44456 44456",
        "Repоrt 44456",
    ]:
        assert locate(camera, frame, q) is None
    with pytest.raises(Cancelled):
        row.locate(frame, [], label, lambda: True)
    with pytest.raises(Cancelled):
        camera.inspect(packet(frame, label), lambda: True)

    def forbidden(*args, **kwargs):
        pytest.fail("preview should not run outside a complete permitted hint query")

    monkeypatch.setattr(row, "locate", forbidden)
    camera.watcher.accurate = lambda *args: []
    msg = packet(frame, label)
    msg["hint"] = False
    answer = camera.inspect(msg)
    assert "hint" not in answer and not answer["safe"]
    msg = packet(frame, "Password 12531")
    answer = camera.inspect(msg)
    assert answer["protected"] and not answer["found"] and camera.watcher.last is None
    camera.watcher.index.limit = 2
    assert locate(camera, frame, label) is None


def test_projection_recovers_number_only_proposals_but_not_conflicts(monkeypatch):
    image = pixels("case-06-start.png")
    reader = VisibleRow(ROOT / "models")
    q = "Резерв 54527"
    assert reader.locate(image, [], q, lambda: False)
    previous = reader.reader._read

    def conflict(gray, boxes, cancel, *, height=22):
        if len(boxes) == 2:
            return [(q.lower(), 0.999), ("54528", 0.99)]
        return previous(gray, boxes, cancel, height=height)

    monkeypatch.setattr(reader.reader, "_read", conflict)
    assert reader.locate(image, [], q, lambda: False) is None


def test_overflow_or_fragment_rejects():
    image = pixels("case-28-before.png")
    reader = VisibleRow(ROOT / "models")
    many = [
        (0.05, k / 100, 0.30, (k + 0.78) / 100, "заявка 17781", 0.999)
        for k in range(MAX_PROPOSALS + 1)
    ]
    assert reader.locate(image, many, "Заявка 17781", lambda: False) is None
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    box = (5 / w, 222 / h, 130 / w, 243 / h)
    assert fields(gray, box)
    gray[227:241, 132:134] = 0
    assert not fields(gray, box)


def test_dense_visible_table_moves_and_ambiguity_at_bottom(monkeypatch):
    raw = (SAMPLES / "delivery.png").read_bytes()
    assert hashlib.sha256(raw).hexdigest() == (
        "890cfd04c9847bc3141bfa9403e6e64616f3c85ab7380286acd2e414c888d5a4"
    )
    frame = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    camera = Camera(None, ROOT / "models")
    q = "Резерв 54528"
    first = locate(camera, frame, q)
    assert first and first[1] < 307 < first[3]
    watch = camera.watcher
    assert watch.index.complete and watch.index.read_count < 100
    assert 0 < len(watch.rows.cache) <= MAX_PROPOSALS
    previous = watch.rows.reader._read
    calls = []

    def read(gray, boxes, cancel, *, height=22):
        calls.append((len(boxes), height))
        return previous(gray, boxes, cancel, height=height)

    monkeypatch.setattr(watch.rows.reader, "_read", read)
    moved = frame.copy()
    moved[296:317], moved[485:506] = frame[485:506], frame[296:317]
    assert locate(camera, moved, q)[1] == first[1] + 189
    # Same ink with new geometry still requires a fresh digit check.
    assert (2, 22) in calls and all(h != 25 for _, h in calls)
    duplicate = moved.copy()
    duplicate[716:737, 1:136] = frame[296:317, 1:136]
    assert locate(camera, duplicate, q) is None
    assert locate(camera, frame, q) == first
    watch.index(frame)
    assert not watch.index.complete
    watch.reset()
    assert not watch.index.cache and not watch.rows.cache


def test_lossless_monochrome_is_limited_to_explicit_row_hints():
    from shira.camera import unpack

    gray = np.arange(79 * 85, dtype=np.uint8).reshape(79, 85)
    frame = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    msg = packet(frame, "Report 123")
    rgb = msg.pop("rgb")
    msg["gray"] = base64.b64encode(gray).decode("ascii")
    assert np.array_equal(unpack(msg, display=True), frame)
    with pytest.raises(ValueError):
        unpack(msg)
    for altered in (
        {"rgb": rgb},
        {"op": "inspect"},
        {"hint": False},
        {"hint": 1},
        {"target": "Report 123"},
        {"target": "На форме поле «Report 123»"},
        {"gray": "?" * len(msg["gray"])},
        {"gray": msg["gray"][:-4]},
        {"gray": base64.b64encode(gray.tobytes() + b"\0").decode("ascii")},
    ):
        with pytest.raises(ValueError):
            unpack(msg | altered, display=True)


def test_repeated_positions_do_not_hide_private_or_distinct_cells(monkeypatch):
    from shira.watch import Index, Watch

    class Reader:
        def read(self, gray, boxes):
            return [
                ("password" if gray[y, x] == 111 else "label", 0.99)
                for x, y, _, _ in boxes
            ]

    watcher = Watch(ROOT / "models", None)
    watcher.index = Index(Reader(), limit=3)
    boxes = [(x, 3, x + 10, 11) for x in range(0, 120, 12)]
    monkeypatch.setattr("shira.watch.lines", lambda gray, n: boxes[: min(count, n)])
    monkeypatch.setattr("shira.watch.compact_lines", lambda *_: [])
    frame = np.full((32, 128, 3), 230, np.uint8)
    count = 8
    frame[:, 84:] = 111
    result = watcher.locate(frame, 8, "На форме строка «Резерв 54528»", hint=True)
    assert result["protected"] and not result["found"] and not watcher.index.cache
    index = watcher.index
    assert len(index(frame, repeated=True)) == count
    assert index.complete and index.read_count == 2
    # Count cached keys as well as fresh ones. Keep no partial result.
    frame[:, :12] = 120
    frame[:, 12:24] = 130
    assert not index(frame, repeated=True) and not index.complete and not index.cache
    count = 10
    frame.fill(230)
    assert not index(frame, repeated=True) and not index.complete and not index.cache


@pytest.mark.parametrize(
    ("name", "sha", "label", "y", "stride"),
    [
        (
            "notepad.png",
            "41c062bfac845ce3666162468db18825e6d75c373cb4d506b7322ac0feb3c7f8",
            "Договор 48443",
            126,
            16,
        ),
        (
            "wordpad.png",
            "3e4178d6f9db61d642bae8a29d4f897aa8126890978b78ab9372321a43c803aa",
            "Смета 61682",
            137,
            14,
        ),
    ],
)
def test_small_print_in_editors(name, sha, label, y, stride):
    raw = (SAMPLES / name).read_bytes()
    assert hashlib.sha256(raw).hexdigest() == sha
    frame = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    camera = Camera(None, ROOT / "models")
    original = locate(camera, frame, label)
    assert (
        original and original[0] <= 54 < original[2] and original[1] <= y < original[3]
    )
    duplicate = frame.copy()
    top = y - stride // 2
    duplicate[top + 4 * stride : top + 5 * stride] = frame[top : top + stride]
    assert locate(camera, duplicate, label) is None
    assert locate(camera, frame, label) == original
    assert locate(camera, frame, label[:-2] + "99") is None
    word, suffix = label.split()
    assert locate(camera, frame, word[:-1] + "ы " + suffix) is None


def test_a_wider_reading_does_not_hide_a_second_exact_caption():
    image = pixels("case-06-start.png")
    label = "Резерв 54527"
    reader = VisibleRow(ROOT / "models")
    one = reader.locate(image, [], label, lambda: False)
    assert one
    # A second, independent exact read overlapped by a wider, more
    # confident but differently spelled OCR crop must retain its veto.
    duplicate = (0.51, 0.01, 0.73, 0.052, label.lower(), 0.83)
    longer = (0.50, 0.01, 0.80, 0.052, "резерв 54527)", 0.99)
    primary = (*one[:4], label.lower(), 0.98)
    assert reader.locate(image, [primary, primary], label, lambda: False)
    assert (
        reader.locate(image, [primary, duplicate, longer], label, lambda: False) is None
    )
    assert reader.locate(image, [duplicate, longer], label, lambda: False) is None


def test_run_previews_validate_counts_and_recover_every_channel(monkeypatch):
    from shira.camera import unpack

    def encode(data):
        return base64.b64encode(data).decode("ascii")

    # 1089 pixels. Include adjacent runs split at 255, a single colored
    # pixel and a final run crossing multiple row boundaries.
    raw = bytes([255, 8, 5, 41] * 4 + [1, 9, 5, 41, 68, 14, 8, 17])
    bgr = np.array([[41, 5, 8]] * 1020 + [[41, 5, 9]] + [[17, 8, 14]] * 68, np.uint8)
    frame = bgr.reshape(33, 33, 3)
    msg = packet(frame, "Report 123")
    rgb = msg.pop("rgb")
    msg["runs"] = encode(raw)
    result = unpack(msg, display=True)
    assert result.flags.c_contiguous and np.array_equal(result, frame)
    assert np.array_equal(unpack(msg | {"target": "Кнопка"}, display=True), frame)
    with pytest.raises(ValueError):
        unpack(msg)

    def forbidden(*args, **kwargs):
        pytest.fail("untrusted run counts must be validated before expansion")

    monkeypatch.setattr(np, "repeat", forbidden)
    for altered in (
        {"rgb": rgb},
        {"gray": encode(bytes(1089))},
        {"op": "inspect"},
        {"hint": False},
        {"hint": 1},
        {"runs": ""},
        {"runs": None},
        {"runs": "!!!!"},
        {"runs": encode(raw + b"x")},
        {"runs": encode(raw + bytes(4))},
        {"runs": encode(raw[4:])},
        {"runs": encode(raw + raw)},
        {"runs": encode(bytes([255, 3, 2, 1]) * 273)},
    ):
        with pytest.raises(ValueError):
            unpack(msg | altered, display=True)


# Unmodified child-window rasters from the fictional Win32 development forms.
FOLDER_FRAMES = {
    "ru": "bb967c4b1bfe3da9cf680b00fd3ec026e154b990a68487d5b81b8ba261dc8cf1",
    "en": "018e680ad39e0bd12922a4d1c3cc78d1772b8f80e3192846366dd781e63e9a0f",
    "start": "c3c190eab597a6dac1a53315be196aa1b74e9d252f9a0fb58a8b92db88c74db5",
}


def folder_frame(key):
    raw = (SAMPLES / f"folder-{key}.png").read_bytes()
    assert hashlib.sha256(raw).hexdigest() == FOLDER_FRAMES[key]
    return cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)


@pytest.mark.parametrize(
    ("lang", "label", "x", "y"),
    [
        ("ru", "Расчет 80969 | 1518", 31, 362),
        ("en", "Record 44497 | 7412", 44, 320),
    ],
)
@pytest.mark.parametrize(
    ("top", "pad", "color"), [(0, 0, 0), (32, 6, 15), (46, 9, 248)]
)
def test_document_number_and_folder(lang, label, x, y, top, pad, color):
    camera = Camera(None, ROOT / "models")
    frame = cv2.copyMakeBorder(
        folder_frame(lang), top, pad, pad, pad, cv2.BORDER_CONSTANT, value=(color,) * 3
    )
    assert camera.watcher is None
    box = locate(camera, frame, label)
    assert box and box[0] <= x + pad < box[2] and box[1] <= y + top < box[3]
    assert camera.watcher.folders is not None
    assert locate(camera, frame, label) == box
    assert not locate(camera, frame, label[:-1] + "0")


def test_current_view_only_and_no_rollback_to_simple_or_approximate_name():
    camera = Camera(None, ROOT / "models")
    first = folder_frame("start")
    second = folder_frame("ru")
    label = "Расчет 80969 | 1518"
    assert not locate(camera, first, label)
    assert locate(camera, second, label)
    assert not locate(camera, first, label)
    for wrong in (
        "Расчёт 80969 | 1518",
        "Расчет 80969 | 1519",
        "Расчет 80969|1518",
        "Расчет 80969 | 1518 | 999",
    ):
        assert not locate(camera, second, wrong)
    with pytest.raises(ValueError):
        camera.inspect(packet(second, label) | {"choose_row": True})
    with pytest.raises(Cancelled):
        camera.watcher.folders.locate(second, label, lambda: True)


def test_identical_titles_and_numbers_must_be_resolved_by_visible_folder():
    camera = Camera(None, ROOT / "models")
    screen = folder_frame("ru")
    q = "Расчет 80969 | 1518"
    original = locate(camera, screen, q)
    assert original
    # Replace another row with the same name and number but keep folder 5290.
    # All replacements are copies of native client pixels at the same scale.
    screen[29:52, :381] = screen[351:374, :381]
    assert locate(camera, screen, q) == original
    other = locate(camera, screen, "Расчет 80969 | 5290")
    assert other and other[1] <= 39 < other[3]
    screen[29:52, 381:] = screen[351:374, 381:]
    assert not locate(camera, screen, q)
    screen[29:52, 381:] = 255
    assert not locate(camera, screen, q)
    assert not locate(camera, screen, "Расчет 80969 | 5290")


def test_conflicting_title_extra_table_and_misaligned_rows():
    camera = Camera(None, ROOT / "models")
    screen = folder_frame("ru")
    q = "Расчет 80969 | 1518"
    swapped = screen.copy()
    swapped[:23, 228:305], swapped[:23, 389:466] = (
        screen[:23, 389:466],
        screen[:23, 228:305],
    )
    assert not locate(camera, swapped, q)
    assert not locate(camera, np.vstack([screen, screen]), q)
    assert not locate(camera, np.hstack([screen, screen]), q)
    hidden = screen.copy()
    hidden[351:374, 223:381] = 255
    assert not locate(camera, hidden, q)
    # A different number after a single row changes prevents reuse.
    assert locate(camera, screen, q)
    hidden[351:374, 223:381] = screen[374:397, 223:381]
    assert not locate(camera, hidden, q)


def test_no_names_model_never_falls_back_to_another_reader(tmp_path, monkeypatch):
    camera = Camera(None, ROOT / "models")
    screen = folder_frame("ru")
    # Force creation of the ordinary readers before making the optional
    # spelling verifier unavailable.
    assert not locate(camera, screen, "Расчет 80969")
    monkeypatch.setattr(camera.watcher, "models", tmp_path)
    assert not locate(camera, screen, "Расчет 80969 | 1518")
    assert camera.watcher.folders is None


def test_folder_read_cache_replays_only_an_unchanged_ordered_batch():
    from shira.window_names import _Batches

    class Reader:
        calls = 0

        def _read(self, gray, boxes, cancel, *, height):
            self.calls += 1
            return [(str(self.calls), 1.0)] * len(boxes)

    gray = np.arange(80, dtype=np.uint8).reshape(8, 10)
    gray[4:] = gray[:4]
    a, b = (1, 0, 4, 4), (5, 0, 8, 4)
    moved = [(1, 4, 4, 8), (5, 4, 8, 8)]
    cache = _Batches(Reader())

    def read(boxes, height=22):
        return cache._read(gray, boxes, lambda: False, height=height)[0][0]

    assert read([a, b]) == "1"
    cache.begin(True)
    assert read(moved) == "1"
    assert read([b, a]) == "2" and read([a]) == "3"
    assert read([a, b], height=21) == "4"
    gray[6, 6] ^= 1
    assert read(moved) == "5"
    cache.begin(False)
    assert read([a, b]) == "6"
    with pytest.raises(Cancelled):
        cache._read(gray, [a, b], lambda: True, height=22)
    for i in range(140):
        read(moved, height=i)
    assert len(cache.current) == 96 and not cache.previous


def test_folder_cache_is_forgotten_on_cancel_change_timeout_and_privacy(monkeypatch):
    screen = folder_frame("ru")
    camera = Camera(None, ROOT / "models")
    q = "Расчет 80969 | 1518"
    assert locate(camera, screen, q)
    watch = camera.watcher
    reader = watch.folders
    calls = []
    original = reader.names.reader.read

    def count(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(reader.names.reader, "read", count)

    def empty():
        return all(not x.current and not x.previous for x in reader._sessions)

    assert not empty()
    # A pixel outside the candidate title and numeric columns changes.
    # Resizing the frame, in contrast, must invalidate the whole stream.
    changed = screen.copy()
    changed[43, 55] ^= 1
    assert locate(camera, changed, q)
    assert not calls
    expanded = cv2.copyMakeBorder(screen, 25, 0, 0, 0, cv2.BORDER_CONSTANT)
    assert locate(camera, expanded, q) and calls
    assert locate(camera, changed, q)
    calls.clear()
    reader._recent -= 9.0
    assert locate(camera, screen, q) and calls
    calls.clear()
    assert locate(camera, screen, q, stream=791) and calls
    with pytest.raises(Cancelled):
        reader.locate(screen, q, lambda: True)
    assert empty()
    assert locate(camera, screen, q)
    assert not empty()
    watch.index.limit = 1
    assert not locate(camera, expanded, q) and empty()
    watch.index.limit = 220
    assert locate(camera, screen, q)
    result = camera.inspect(packet(screen, "Password 80969 | 1518"))
    assert result["protected"] and not result["found"] and empty()
