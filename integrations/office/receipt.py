"""Однократная проверка снимка. Вход не содержит пути, эталонной суммы или книги.

Оба конца канала принадлежат процессам клиента. Результат успешного чтения
включает только полосу с найденной строкой. Для отдельного запроса по
прикреплённому PNG допустимы до шести таких вырезок без передачи цифр
текстом. Кадры и подписи не записываются.
"""

from __future__ import annotations

import base64
import hashlib
import json
import os
import re
import struct
import sys

# Ограничение декодера выставляется до загрузки OpenCV в отдельном процессе.
MAX_BYTES = 8 << 20
MAX_SIDE = 8192
MAX_AREA = 16_000_000
LIMIT = ((MAX_BYTES + 2) // 3) * 4 + 1024
if __name__ == "__main__":
    os.environ["OPENCV_IO_MAX_IMAGE_PIXELS"] = str(MAX_AREA)
    os.environ["OPENCV_IO_MAX_IMAGE_HEIGHT"] = str(MAX_SIDE)
    os.environ["OPENCV_IO_MAX_IMAGE_WIDTH"] = str(MAX_SIDE)

import cv2
import numpy as np

from .receipt_scan import Reader

LABEL = re.compile(r"[А-Яа-яЁёA-Za-z]+(?:[ -][А-Яа-яЁёA-Za-z]+)*")
MODES = ("image", "monitor", "receipt", "fiscal")
MONEY = "Итог чека"


def need(condition):
    if not condition:
        raise ValueError("Неподдерживаемый кадр")


def shape(raw):
    """Читаем только размер. Игнорируем поворот EXIF, путь и превью."""
    need(24 < len(raw) <= MAX_BYTES)
    if raw.startswith(b"\x89PNG\r\n\x1a\n"):
        need(raw[8:16] == b"\x00\x00\x00\x0dIHDR")
        w, h = struct.unpack_from(">II", raw, 16)
    else:
        need(raw.startswith(b"\xff\xd8"))
        i = 2
        for _ in range(128):
            need(i + 4 <= len(raw) and raw[i] == 255 and 192 <= raw[i + 1] <= 254)
            size = struct.unpack_from(">H", raw, i + 2)[0]
            need(2 <= size <= len(raw) - i - 2)
            if raw[i + 1] in (192, 193, 194):
                need(size >= 8 and raw[i + 4] == 8)
                h, w = struct.unpack_from(">HH", raw, i + 5)
                break
            need(raw[i + 1] in (196, 219, 221, 254) or 224 <= raw[i + 1] <= 239)
            i += size + 2
        else:
            raise ValueError
    need(
        48 <= min(w, h)
        and max(w, h) <= MAX_SIDE
        and w * h <= MAX_AREA
        and max(w, h) <= 12 * min(w, h)
    )
    return w, h


def decode(raw):
    w, h = shape(raw)
    cv2.setNumThreads(1)
    # Канал прозрачности PNG оставляем до проверки, чтобы не принять
    # невидимые цифры за видимую сумму. Отвергаем и прозрачные поля.
    frame = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_UNCHANGED)
    need(frame is not None and frame.shape[:2] == (h, w) and frame.dtype == np.uint8)
    if frame.ndim == 2:
        return cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
    if frame.ndim == 3 and frame.shape[2] == 4:
        need(frame[:, :, 3].min() == 255)
        return cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)
    need(frame.shape == (h, w, 3))
    return frame


def preview(frame, result):
    """Только вырезки с числами и, если есть, подписью. Никаких кадров и QR."""
    parts = []
    height = 0
    boxes = [a for a in (result.key, result.label, result.number) if a is not None]
    for l, t, r, b in boxes:
        need(0 <= l < r <= frame.shape[1] and 0 <= t < b <= frame.shape[0])
        parts.append(frame[t:b, l:r])
        height = max(height, b - t)
    scale = min(2.0, 100 / height, 840 / sum(p.shape[1] for p in parts))
    image = np.full(
        (
            round(height * scale) + 20,
            round(sum(p.shape[1] for p in parts) * scale) + 54,
            3,
        ),
        (48, 38, 24),
        np.uint8,
    )
    x = 10
    for i, p in enumerate(parts):
        part = cv2.resize(p, None, fx=scale, fy=scale, interpolation=cv2.INTER_LINEAR)
        h, w = part.shape[:2]
        y = (image.shape[0] - h) // 2
        image[y : y + h, x : x + w] = part
        if i == len(parts) - 1:
            cv2.rectangle(
                image, (x - 4, y - 4), (x + w + 3, y + h + 3), (202, 204, 75), 2
            )
        x += w + (16 if len(parts) == 3 else 30)
    done, data = cv2.imencode(".png", image)
    need(done and data.size <= 400_000)
    return base64.b64encode(data).decode("ascii")


def verify(raw, mode, query, *, reader=None, code=None):
    need(
        mode in MODES
        and isinstance(query, str)
        and 2 <= len(query) <= 48
        and LABEL.fullmatch(query)
    )
    if code is not None:
        from .receipt_grid import ticket

        need(mode in ("image", "monitor") and isinstance(code, str) and ticket(code))
    frame = decode(raw)
    reader = reader or Reader()
    if mode == "receipt":
        need(query == MONEY)
        from .receipt_paper import total

        result, image = total(reader, frame)
    elif mode == "fiscal":
        need(query == MONEY)
        from .receipt_qr import inspect

        result, image = inspect(reader, frame)
    else:
        result, image = reader.scan(frame, query, photo=mode == "monitor", code=code)
    if code is not None:
        need(
            result.amount is None
            or (
                result.key
                and result.label
                and result.number
                and result.unit in ("₽", "$", "€")
            )
        )
        query += "#" + code
    need(
        result.amount is None
        or result.reason == "read"
        or (mode == "fiscal" and result.reason == "found" and result.label is None)
    )
    return {
        "source": hashlib.sha256(raw).hexdigest(),
        "mode": mode,
        "query": hashlib.sha256(query.encode("utf8")).hexdigest(),
        "status": result.reason,
        "cents": result.amount,
        "unit": result.unit,
        "crop": preview(image, result) if result.amount is not None else "",
    }


def unique(pairs):
    result = dict(pairs)
    need(len(result) == len(pairs))
    return result


def process(packet):
    try:
        need(16 < len(packet) <= LIMIT)
        op = json.loads(packet.decode("utf8"), object_pairs_hook=unique)
        if (
            isinstance(op, dict)
            and op.keys() == {"image", "mode"}
            and op["mode"] == "amount-rows"
        ):
            from .receipt_invoice import rows

            raw = base64.b64decode(op["image"], validate=True)
            need(48 <= len(raw) <= 1 << 20 and raw.startswith(b"\x89PNG\r\n\x1a\n"))
            frame = decode(raw)
            return {
                "source": hashlib.sha256(raw).hexdigest(),
                "rows": rows(Reader(), frame, LABEL, preview),
            }
        names = {"image", "mode", "query"}
        need(
            isinstance(op, dict)
            and (
                op.keys() == names
                or (op.keys() == names | {"code"} and isinstance(op["code"], str))
            )
        )
        raw = base64.b64decode(op["image"], validate=True)
        return verify(raw, op["mode"], op["query"], code=op.get("code"))
    except (
        ValueError,
        TypeError,
        RuntimeError,
        OSError,
        OverflowError,
        RecursionError,
        cv2.error,
    ):
        return {"error": "invalid"}


if __name__ == "__main__":
    from integrations.office.envelope import local_only

    sys.addaudithook(local_only)
    response = process(sys.stdin.buffer.read(LIMIT + 1))
    sys.stdout.buffer.write(json.dumps(response, separators=(",", ":")).encode("ascii"))
