"""Bounded local video input. Prefer the OpenCV Motion JPEG and Windows Media Foundation backends."""

from __future__ import annotations

import math
from pathlib import Path

import cv2

VIDEO_TYPES = (".avi", ".mp4", ".m4v", ".mov", ".wmv", ".mjpeg", ".mjpg")
DELTA = 0.05


class Movie:
    def __init__(self, location):
        direct = str(location)
        if direct.startswith(("\\\\", "//")) or "://" in direct or ":" in direct[2:]:
            raise ValueError("Выбери локальный видеофайл.")
        path = Path(location)
        if not path.is_file() or path.suffix.lower() not in VIDEO_TYPES:
            raise ValueError("Требуется видео. Поддерживается AVI с MJPEG.")
        self.reader = None
        self.position = 0
        self.decoded = 0
        self.pending = None
        for backend in (cv2.CAP_OPENCV_MJPEG, cv2.CAP_MSMF):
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
        self.interval = 1 / min(20, hz)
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
