"""Emit a synthetic RGB24 chart for the offline camera pipe integration test."""

import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

cv2.setNumThreads(1)
img = Image.new("RGB", (1440, 810), (247, 248, 250))
draw = ImageDraw.Draw(img)
draw.rectangle((0, 0, 1440, 100), fill=(30, 44, 65))


def write(x, y, line, px, ink):
    draw.text(
        (x, y),
        line,
        fill=ink,
        font=ImageFont.truetype("assets/fonts/NotoSans-Regular.ttf", px),
    )


write(42, 17, "Учебный экран", 44, "white")
write(120, 214, "Каталог", 59, (24, 41, 61))
write(120, 357, "Список заказов", 40, (24, 41, 61))
write(120, 505, "Проверка таблицы", 32, (24, 41, 61))
src = np.float32([[0, 0], [1439, 0], [1439, 809], [0, 809]])
dst = np.float32([[0.12, 0.12], [0.86, 0.22], [0.92, 0.83], [0.15, 0.93]]) * np.float32(
    [1920, 1080]
)
if "--markers" in sys.argv:
    # Receive the actual bitmap emitted by Rust, with no camera or file I/O.
    image = np.frombuffer(sys.stdin.buffer.read(), dtype=np.uint8).reshape((810, 1440, 3))
else:
    image = np.asarray(img)
if "--moved" in sys.argv:
    dst += np.float32([43, 36])
rgb = cv2.warpPerspective(
    image,
    cv2.getPerspectiveTransform(src, dst),
    (1920, 1080),
    borderValue=(57, 63, 68),
)
sys.stdout.buffer.write(rgb.tobytes())
