"""Bounded local video input. Prefer the OpenCV Motion JPEG and Windows Media Foundation backends."""

from __future__ import annotations

import math
import struct
import sys
from pathlib import Path

import cv2
import numpy as np

VIDEO_TYPES = (".avi", ".mp4", ".m4v", ".mov", ".wmv", ".mjpeg", ".mjpg")


# Some Windows builds of CV_MJPEG open paths through an ANSI API. Read
# the simple one-stream variant directly for Unicode paths. No temporary
# copy, playlist handling or external decoder. The frame remains bounded.
def chunks(f, end):
    while f.tell() + 8 <= end:
        tag, size = struct.unpack("<4sI", f.read(8))
        last = f.tell() + size
        if last > end:
            raise ValueError("Оборванный блок AVI.")
        yield tag, size, last
        f.seek(last + (size & 1))


def jpeg_shape(buf):
    # Check the declared size before handing a frame to the decoder.
    if buf[:2] != b"\xff\xd8":
        return None
    i = 2
    while i + 9 < len(buf) and buf[i] == 255:
        tag = buf[i + 1]
        if tag in (0xC0, 0xC1, 0xC2):
            h, w = struct.unpack_from(">HH", buf, i + 5)
            return w, h
        if tag == 0xDA:
            break
        size = struct.unpack_from(">H", buf, i + 2)[0]
        if size < 2:
            break
        i += 2 + size
    return None


class MotionJPEG:
    def __init__(self, path):
        self.iterator = self.source(path)
        try:
            self.width, self.height, self.fps = next(self.iterator)
        except StopIteration:
            raise ValueError("Нужен AVI с одной видеодорожкой MJPEG.") from None

    def source(self, path):
        with path.open("rb") as f:
            first = f.read(12)
            if first[:4] != b"RIFF" or first[8:] != b"AVI ":
                return
            end = 8 + struct.unpack_from("<I", first, 4)[0]
            if end > path.stat().st_size:
                return
            header = None
            for kind, size, bound in chunks(f, end):
                if kind != b"LIST" or size < 4:
                    continue
                name = f.read(4)
                if name == b"hdrl":
                    for group, amount, limit in chunks(f, bound):
                        if group == b"avih" and amount >= 40:
                            d = struct.unpack("<10I", f.read(40))
                            if (
                                not d[0]
                                or d[6] != 1
                                or not (0 < d[8] <= 4096 and 0 < d[9] <= 4096)
                            ):
                                return
                            header = (d[8], d[9], round(1e6 / d[0], 3))
                        if group == b"LIST" and amount >= 4 and f.read(4) == b"strl":
                            for subtype, n, _ in chunks(f, limit):
                                if (
                                    subtype == b"strh"
                                    and n >= 8
                                    and f.read(8) != b"vidsMJPG"
                                ):
                                    return
                if name == b"movi" and header:
                    yield header
                    for part, n, _ in chunks(f, bound):
                        if part in (b"00dc", b"00db") and 0 < n <= 24 * 1024**2:
                            frame = f.read(n)
                            if jpeg_shape(frame) != header[:2]:
                                return
                            decoded = cv2.imdecode(
                                np.frombuffer(frame, dtype=np.uint8),
                                cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION,
                            )
                            if decoded is None or decoded.shape[:2] != (
                                header[1],
                                header[0],
                            ):
                                return
                            yield decoded
                    return

    def read(self):
        image = next(self.iterator, None)
        return image is not None, image

    def release(self):
        self.iterator.close()


class Movie:
    def __init__(self, location):
        direct = str(location)
        if (
            direct.startswith(("\\\\", "//", "\\/", "/\\"))
            or "://" in direct
            or ":" in direct[2:]
        ):
            raise ValueError("Выбери локальный видеофайл.")
        path = Path(location)
        if not path.is_file() or path.suffix.lower() not in VIDEO_TYPES:
            raise ValueError("Требуется видео. Поддерживается AVI с MJPEG.")
        self.reader = None
        self.position = 0
        self.decoded = 0
        self.pending = None
        ascii_name = str(path.absolute()).isascii()
        unicode_avi = (
            sys.platform == "win32" and not ascii_name and path.suffix.lower() == ".avi"
        )
        if unicode_avi:
            stream = None
            try:
                stream = MotionJPEG(path)
                if 2 <= stream.fps <= 144:
                    ok, image = stream.read()
                    if ok:
                        self.reader = stream
                        self.pending = image
                        self.fps = stream.fps
                        self.backend = "MJPEG"
            except (ValueError, struct.error, cv2.error):
                pass
            finally:
                if self.reader is None and stream:
                    stream.release()
        for backend in (cv2.CAP_OPENCV_MJPEG, cv2.CAP_MSMF):
            if self.reader is not None:
                break
            if unicode_avi and backend == cv2.CAP_OPENCV_MJPEG:
                continue
            if backend == cv2.CAP_OPENCV_MJPEG and path.suffix.lower() != ".avi":
                continue
            source = cv2.VideoCapture()
            try:
                if source.open(str(path), backend):
                    w = source.get(cv2.CAP_PROP_FRAME_WIDTH)
                    h = source.get(cv2.CAP_PROP_FRAME_HEIGHT)
                    hz = source.get(cv2.CAP_PROP_FPS)
                    if not (0 < w <= 4096 and 0 < h <= 4096 and 2 <= hz <= 144):
                        continue
                    ok, rgb = source.read()
                    if not ok or rgb is None:
                        continue
                    self.fps = hz
                    self.pending = rgb
                    self.reader = source
                    self.backend = source.getBackendName()
                    break
            except cv2.error:
                pass
            finally:
                if self.reader is None:
                    source.release()
        if self.reader is None:
            raise ValueError("Декодер не открыл файл. Попробуй AVI с MJPEG.")
        self.interval = 1 / min(20, self.fps)
        self.path = path

    def next(self):
        if self.reader is None:
            return None
        target = math.floor(self.fps * self.position * self.interval + 0.5)
        frame = self.pending
        self.pending = None
        while self.decoded < target:
            ok, frame = self.reader.read()
            if not ok or frame is None:
                self.close()
                return None
            self.decoded += 1
        if frame is None:
            self.close()
            return None
        self.position += 1
        return frame

    def close(self):
        if self.reader is not None:
            self.reader.release()
        self.reader = None
        self.pending = None
