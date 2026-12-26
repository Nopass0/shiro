"""Fit a monitor homography from sixteen corners of four fixed fiducials.
No frame or calibration grants input permission. Quality is geometric.
"""

from __future__ import annotations

import cv2
import numpy as np

from .panel import polygon

NOT_FOUND = "Не вижу все четыре метки. Проверь фокус и края монитора."
INCONSISTENT = "Метки искажены. Уменьши наклон камеры и повтори калибровку."


def dimensions(monitor):
    if not (
        isinstance(monitor, list)
        and len(monitor) == 2
        and all(type(i) is int and 240 <= i <= 16384 for i in monitor)
    ):
        raise ValueError("monitor")
    w, h = monitor
    if not 0.38 <= w / h <= 3.65:
        raise ValueError("aspect")
    return w, h


def geometry(monitor, marker_px, inset_px):
    w, h = dimensions(monitor)
    m, d = marker_px, inset_px
    if (
        type(m) is not int
        or type(d) is not int
        or not 24 <= m <= min(w, h) * 0.30
        or not m / 6 <= d <= m
        or 2 * (m + d) >= min(w, h) * 0.94
    ):
        raise ValueError("markers")
    x, y = w - m - d, h - m - d
    origin = np.float32([[d, d], [x, d], [x, y], [d, y]])
    border = np.float32([[0, 0], [m, 0], [m, m], [0, m]])
    return (origin[:, None] + border - 0.5).reshape(16, 2)


def estimate(photo, monitor, marker_px, inset_px):
    board = geometry(monitor, marker_px, inset_px)
    gray = cv2.cvtColor(photo, cv2.COLOR_BGR2GRAY)
    height, width = gray.shape
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    params = cv2.aruco.DetectorParameters()
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    params.cornerRefinementWinSize = 4
    params.minMarkerPerimeterRate = 0.025
    params.adaptiveThreshWinSizeMax = 55
    params.adaptiveThreshWinSizeStep = 8
    detector = cv2.aruco.ArucoDetector(dictionary, params)
    markers, ids, _ = detector.detectMarkers(gray)
    if ids is None or sorted(int(i) for i in ids.flatten()) != [0, 1, 2, 3]:
        return None, 0.0, NOT_FOUND
    seen = np.stack([markers[i].reshape(4, 2) for i in ids.flatten().argsort()])
    lengths = np.linalg.norm(np.roll(seen, -1, axis=1) - seen, axis=-1)
    if lengths.min() < 15.0 or lengths.max() > 5.5 * lengths.min():
        return None, 0.0, INCONSISTENT
    matrix, _ = cv2.findHomography(board, seen.reshape(16, 2), method=0)
    if matrix is None or not np.isfinite(matrix).all():
        return None, 0.0, INCONSISTENT
    projected = cv2.perspectiveTransform(board[None], matrix)[0]
    errors = np.linalg.norm(projected - seen.reshape(16, 2), axis=-1)
    # Use all 16 vertices. Do not extrapolate from only three codes.
    tolerance = max(1.3, float(np.median(lengths)) * 0.018)
    if errors.max() > 2.5 * tolerance or np.mean(errors) > tolerance:
        return None, 0.0, INCONSISTENT
    w, h = monitor
    surface = np.float32([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]])
    pts = cv2.perspectiveTransform(surface[None], matrix)[0]
    try:
        q = polygon(pts / [width - 1, height - 1])
    except ValueError:
        return None, 0.0, INCONSISTENT
    return q, float(np.exp(-np.mean(errors) / tolerance)), None


def shifted(image, q):
    """Heuristic for large camera shifts. A line on one side can be UI."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    corners = q * np.float32([w - 1, h - 1])
    center = corners.mean(axis=0)
    sides = []
    for a, b in zip(corners, np.roll(corners, -1, axis=0)):
        along = b - a
        normal = np.float32([-along[1], along[0]]) / np.linalg.norm(along)
        scale = abs((center - a) @ normal) * 2
        reach = max(12, int(scale * 0.08))
        line = np.linspace(0.07, 0.93, 80, dtype=np.float32)[:, None]
        t = np.arange(-reach, reach + 1, dtype=np.float32)
        points = a + line[:, None] * along + t[None, :, None] * normal
        values = cv2.remap(
            gray, points, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
        )
        change = np.abs(values[:, 2:].astype("f") - values[:, :-2].astype("f"))
        strength = np.quantile(change, 0.42, axis=0)
        offsets = t[1:-1]
        delta = max(3.5, scale * 0.009)
        nearby = strength[abs(offsets) <= delta].max()
        ix = int(strength.argmax())
        peak = float(strength[ix])
        if (
            abs(offsets[ix]) > delta
            and peak > 32
            and nearby < 0.34 * peak
            and nearby < 15
        ):
            sides.append(1 if offsets[ix] > 0 else -1)
        else:
            sides.append(0)
    return (
        sides[0] * sides[2] < 0
        or sides[1] * sides[3] < 0
        or sum(bool(s) for s in sides) >= 3
    )
