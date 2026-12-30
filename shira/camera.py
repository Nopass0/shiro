"""Opt-in, read-only monitor analysis. Camera text never reaches the command router."""

from __future__ import annotations

import base64
import threading
import time

import numpy as np

from .read_target import ReadTarget, normalized, similarity


class Cancelled(Exception):
    """A frame has been superseded or the camera has been closed."""


def unpack(packet, *, display=False):
    """RGB24 or bounded lossless previews. No image codecs."""
    w, h = packet.get("width"), packet.get("height")
    if not (
        type(w) is type(h) is int
        and 32 <= min(w, h)
        and (
            max(w, h) <= 3840 and w * h <= 2_073_600
            if display
            else min(w, h) <= 1080 and max(w, h) <= 1920
        )
    ):
        raise ValueError("frame size")
    if "runs" in packet:
        encoded = packet["runs"]
        pixels = w * h
        if not (
            display
            and packet.get("op") == "watch"
            and packet.get("hint") is True
            and "rgb" not in packet
            and "gray" not in packet
            and isinstance(encoded, str)
            and 0 < len(encoded) <= 4 * ((pixels + 2) // 3)
        ):
            raise ValueError("run preview")
        raw = base64.b64decode(encoded, validate=True)
        if len(raw) > pixels or len(raw) % 4:
            raise ValueError("run length")
        runs = np.frombuffer(raw, np.uint8).reshape(-1, 4)
        counts = runs[:, 0]
        # Check the decoded pixel count before allocating any expanded data.
        if not counts.all() or counts.sum(dtype=np.int64) != pixels:
            raise ValueError("run total")
        return np.repeat(runs[:, 3:0:-1], counts, axis=0).reshape(h, w, 3)
    if "gray" in packet:
        encoded = packet["gray"]
        target = packet.get("target")
        if not (
            display
            and packet.get("op") == "watch"
            and packet.get("hint") is True
            and isinstance(target, str)
            and target.startswith("На форме строка «")
            and target.endswith("»")
            and "rgb" not in packet
            and isinstance(encoded, str)
            and len(encoded) == 4 * ((w * h + 2) // 3)
        ):
            raise ValueError("monochrome preview")
        raw = base64.b64decode(encoded, validate=True)
        if len(raw) != w * h:
            raise ValueError("short frame")
        import cv2

        return cv2.cvtColor(
            np.frombuffer(raw, np.uint8).reshape(h, w), cv2.COLOR_GRAY2BGR
        )
    encoded = packet.get("rgb")
    if not isinstance(encoded, str) or len(encoded) != 4 * w * h:
        raise ValueError("frame length")
    raw = base64.b64decode(encoded, validate=True)
    if len(raw) != 3 * w * h:
        raise ValueError("short frame")
    rgb = np.frombuffer(raw, np.uint8).reshape(h, w, 3)
    return np.ascontiguousarray(rgb[:, :, ::-1])


def plain(s, limit):
    return " ".join("".join(c if c.isprintable() else " " for c in s).split())[:limit]


class Readings(list):
    """Filtered OCR lines and whether the detector reached its 220-box limit."""

    __slots__ = ("complete",)

    def __init__(self, boxes):
        super().__init__()
        self.complete = len(boxes) < 220


def confirmation_boxes(frame, candidates):
    """All and only the pixels read by the independent full-line OCR."""
    h, w = frame.shape[:2]
    boxes = []
    for candidate in candidates:
        x, y, r, b, *_ = candidate
        # Dense list captions already include a margin of background.
        # Additional padding may turn an adjacent icon into a prefix.
        pad = (
            0
            if getattr(candidate, "tight_crop", False)
            else max(2, round(0.21 * (b - y) * h))
        )
        boxes.append(
            (
                max(0, round(x * w) - pad),
                max(0, round(y * h) - pad),
                min(w, round(r * w) + pad),
                min(h, round(b * h) + pad),
            )
        )
    return boxes


class Camera:
    def __init__(self, base, models):
        self.base = base
        self.models = models
        self.panel = None
        self.verifier = None
        self.caption = None
        self.reader = None
        self.roles = None
        self.ranker = None
        self.watcher = None
        self.lens = None

    def read(self, screen, cancel):
        from .ocr import OCR

        if self.reader is None:
            self.reader = OCR(self.base, threads=2)
        h, w = screen.shape[:2]
        boxes = self.reader.detect(screen, min(w, 1440))
        parts = Readings(boxes)
        for i in range(0, len(boxes), 10):
            if cancel():
                raise Cancelled()
            buf = boxes[i : i + 10]
            for box, (s, conf) in zip(buf, self.reader.read(screen, buf)):
                s = plain(s, 256)
                if s and conf >= 0.48 and any(c.isalnum() for c in s):
                    x, y, r, b = box
                    parts.append(
                        (x / w, y / h, r / w, b / h, s, float(np.clip(conf, 0, 1)))
                    )
        parts.sort(key=lambda p: (round((p[1] + p[3]) * h / 26), p[0]))
        return parts

    def confirm(self, frame, candidates, cancel):
        """Read complete proposals with independent punctuation-aware PP-OCR."""
        from .ocr import OCR

        if self.reader is None:
            self.reader = OCR(self.base, threads=1)
        boxes = confirmation_boxes(frame, candidates)
        parts = []
        for i in range(0, len(boxes), 6):
            if cancel():
                raise Cancelled()
            block = boxes[i : i + 6]
            for item, (s, conf) in zip(
                candidates[i : i + 6], self.reader.read(frame, block), strict=True
            ):
                if s and conf >= 0.48:
                    parts.append((*item[:4], plain(s, 256), float(np.clip(conf, 0, 1))))
        return parts

    def role_labels(self, screen, parts):
        from .language import Element
        from .roles import Roles

        if not parts or not (self.models / "roles.onnx").is_file():
            return [""] * len(parts)
        if self.roles is None:
            self.roles = Roles(self.models / "roles.onnx", threads=1)
        elems = [Element(p[4], "text", p[:4], source="ocr") for p in parts]
        kinds = {
            "button": "Кнопка",
            "link": "Ссылка",
            "entry": "Поле",
            "menu": "Меню",
            "check": "Флажок",
        }
        return [
            kinds.get(role, "") if confidence >= 0.76 else ""
            for role, confidence in self.roles.map(screen, elems)
        ]

    @staticmethod
    def _caption_result(quad, inv, checked):
        from .panel import photo_box

        # Only a mark on this still image. No command, typing or speculation.
        item = checked.item
        objects = []
        if item is not None:
            text = "Нашла подпись. Проверь рамку на снимке."
            objects.append(
                {
                    "label": item[4][:90],
                    "confidence": round(item[5], 4),
                    "bbox": photo_box(inv, item[:4]),
                }
            )
        elif checked.ambiguous:
            text = "Вижу несколько похожих подписей. Уточни название."
        else:
            text = "Точного совпадения не вижу. Проверь фокус и размер букв."
        return {
            "text": text,
            "quad": quad.tolist(),
            "ocr": item[4] if item is not None else "",
            "objects": objects,
            "error": None,
        }

    def _whole_frame(self, packet, cancel):
        from .quick_ocr import check
        from .window_lens import supported
        from .window_swift import PreviewLens

        check(cancel)
        if (
            packet.get("op") != "inspect"
            or packet.get("repeat", False) is not False
            or packet.get("quad") is not None
            or set(packet)
            - {
                "cmd",
                "op",
                "seq",
                "target",
                "width",
                "height",
                "rgb",
                "whole_frame",
                "repeat",
                "quad",
            }
        ):
            raise ValueError("single camera frame only")
        target = packet.get("target")
        if not supported(target):
            return {"error": "Введи надпись от 3 до 48 букв или цифр."}
        frame = unpack(packet)
        check(cancel)
        if self.lens is None:
            self.lens = PreviewLens(self.models)
        hit = self.lens.locate(frame, target, cancel)
        check(cancel)
        objects = []
        if hit is None:
            message = (
                "Не вижу одной уверенной подписи. Приблизь камеру или уточни запрос."
            )
        else:
            message = (
                "Нашла надпись. Проверь выделение на снимке."
                if hit.literal
                else "Нашла похожую надпись. Проверь её лупой."
            )
            objects.append(
                {
                    "label": plain(hit.text, 72),
                    "bbox": list(hit.box),
                    "confidence": round(hit.confidence, 4),
                }
            )
        return {
            "text": message,
            "quad": None,
            "ocr": "",
            "objects": objects,
            "error": None,
        }

    def inspect(self, packet, cancel=lambda: False):
        import cv2

        from .panel import Panel, photo_box, polygon, rectify

        if "whole_frame" in packet:
            if packet["whole_frame"] is not True:
                raise ValueError("invalid whole-frame flag")
            if self.watcher is not None:
                self.watcher.reset()
            return self._whole_frame(packet, cancel)

        if packet.get("op") == "prepare_watch":
            from .ocr import OCR
            from .watch import Watch

            if set(packet) - {"cmd", "op", "seq"}:
                raise ValueError("warm-up payload")
            if self.watcher is None:
                self.watcher = Watch(self.models, self.confirm)
            if cancel():
                raise Cancelled()
            if self.reader is None:
                self.reader = OCR(self.base, threads=1)
            # Allocate kernels on a blank image only. Never acquire or retain
            # samples from the user's window for this operation.
            self.watcher.index.reader.read(
                np.zeros((32, 96), np.uint8), [(0, 0, 96, 32)]
            )
            if cancel():
                raise Cancelled()
            self.reader.read(np.zeros((32, 96, 3), np.uint8), [(0, 0, 96, 32)])
            return {"op": "prepare_watch", "error": None}
        if packet.get("op") == "watch":
            from .watch import Watch

            if "choose_row" in packet and (
                packet["choose_row"] is not True or "rgb" not in packet
            ):
                raise ValueError("row selection requires a complete RGB frame")
            photo = unpack(packet, display=True)
            if cancel():
                raise Cancelled()
            if self.watcher is None:
                self.watcher = Watch(self.models, self.confirm)
            if "spoken" in packet:
                from .spoken_screen import search

                return search(self.watcher, photo, packet, cancel)
            return self.watcher.locate(
                photo,
                packet.get("stream"),
                packet.get("target"),
                cancel,
                hint=packet.get("hint", False),
                choose_row=packet.get("choose_row", False),
            )
        if self.watcher is not None:
            self.watcher.reset()
        if packet.get("op") == "calibrate":
            from .calibration import estimate

            photo = unpack(packet)
            if cancel():
                raise Cancelled()
            quad, quality, error = estimate(
                photo,
                packet.get("monitor"),
                packet.get("marker_px"),
                packet.get("inset_px"),
            )
            return {
                "quad": quad.tolist() if quad is not None else None,
                "calibration": True,
                "confidence": round(quality, 5),
                "objects": [],
                "ocr": "",
                "text": "Границы монитора определены." if quad is not None else "",
                "error": error,
            }
        target = packet.get("target", "")
        if (
            not isinstance(target, str)
            or len(target) > 128
            or type(packet.get("repeat", False)) is not bool
        ):
            raise ValueError("search")
        exact = plain(target, 128)
        target = normalized(exact)
        repeated = bool(packet.get("repeat") and exact)
        if repeated and not target:
            return {"error": "Введи подпись с буквами или цифрами."}
        photo = unpack(packet)
        if cancel():
            raise Cancelled()
        manual = packet.get("quad") is not None
        if manual:
            values = packet["quad"]
            if (
                not isinstance(values, list)
                or len(values) != 4
                or any(
                    not isinstance(p, list)
                    or len(p) != 2
                    or any(type(n) not in (float, int) for n in p)
                    for p in values
                )
            ):
                raise ValueError("corners")
            quad = polygon(values)
        else:
            if self.panel is None:
                self.panel = Panel(self.models / "panel.onnx")
            if self.verifier is None and (self.models / "window_panel.npz").is_file():
                from .window_panel import WindowPanel

                self.verifier = WindowPanel(self.models, panel=self.panel)
            quad = (
                self.verifier.find(photo, cancel)
                if self.verifier is not None
                else self.panel.find(photo)
            )
            if quad is None:
                return {
                    "error": "Не могу уверенно определить границы экрана. Укажи четыре угла по часовой стрелке от верхнего левого."
                }
        if cancel():
            raise Cancelled()
        sides = np.linalg.norm(
            (np.roll(quad, -1, axis=0) - quad) * photo.shape[1::-1], axis=1
        )
        width = 1280 if max(sides[0], sides[2]) < 950 else 1600
        calibrated = packet.get("calibrated", False)
        if type(calibrated) is not bool or (calibrated and not manual):
            raise ValueError("calibration")
        aspect = 16 / 9
        if calibrated:
            from .calibration import dimensions, shifted

            w, h = dimensions(packet.get("monitor"))
            aspect = w / h
            if shifted(photo, quad):
                return {
                    "error": "Кажется, камера сдвинулась. Повтори калибровку.",
                    "moved": True,
                }
        if repeated:
            from .window_caption import supported

            if supported(exact) and (self.models / "window_read.onnx").is_file():
                from .window_caption import WindowCaption

                if self.caption is None:
                    self.caption = WindowCaption(self.models)
                view = self.caption.observe(
                    photo, quad, cancel, aspect=aspect if calibrated else 1.64
                )
                checked = self.caption.search(view, [exact], self.confirm, cancel)[0]
                if checked.ambiguous or checked.item is not None:
                    return self._caption_result(quad, view[2], checked)
        screen, inv = rectify(photo, quad, width, aspect)
        del photo
        screen = cv2.addWeighted(
            screen, 1.65, cv2.GaussianBlur(screen, (5, 5), 1.05), -0.65, 0
        )
        parts = self.read(screen, cancel)
        if cancel():
            raise Cancelled()
        if repeated:
            from .window_caption import full_match

            return self._caption_result(quad, inv, full_match(exact, parts))
        message = (
            "Экран откалиброван."
            if calibrated
            else ("Углы заданы вручную." if manual else "Нашла экран.")
        )
        lines = [p[4] for p in parts if p[5] >= 0.62]
        message += f" Прочитано фрагментов — {len(lines)}."
        if not lines:
            message += " Приблизь камеру и проверь фокус."
        elif min(sides[0], sides[2]) < 640:
            message += " Для мелких букв лучше подойти ближе."
        if target:
            path = self.models / "read_target.npz"
            if self.ranker is None and path.is_file():
                self.ranker = ReadTarget(path)
            if self.ranker is None:
                ranked = sorted(
                    ((similarity(target, normalized(p[4])), p) for p in parts),
                    key=lambda e: (e[0], e[1][5]),
                    reverse=True,
                )
                matches = [(s, p) for s, p in ranked if s >= 0.74 and p[5] >= 0.60]
            else:
                ranked = self.ranker.rank(target, parts)
                matches = [(s, p) for s, p in ranked if s >= self.ranker.threshold]
            exact = [p for _, p in matches if normalized(p[4]) == target]
            if exact:
                message += f" Совпадений по тексту — {len(exact)}."
            elif matches:
                message += " Вижу похожую надпись. Проверь её."
            else:
                message += " Не вижу нужной надписи."
            hits = [p for _, p in matches[:24]]
        else:
            hits = [p for p in parts if p[5] >= 0.75 and len(p[4]) >= 2][:24]
        roles = self.role_labels(screen, hits)
        objects = []
        for p, role in zip(hits, roles):
            objects.append(
                {
                    "label": ((role + " · " if role else "") + p[4])[:90],
                    "confidence": round(p[5], 4),
                    "bbox": photo_box(inv, p[:4]),
                }
            )
        return {
            "text": message,
            "quad": quad.tolist(),
            "ocr": "\n".join(lines)[:4500],
            "objects": objects,
            "error": None,
        }


class CameraLink:
    """A single replaceable slot outside the planner, audio and initiative queues."""

    def __init__(self, base, models, emit):
        self.reader = Camera(base, models)
        self.emit = emit
        self.gate = threading.Condition()
        self.seq = None
        self.latest = None
        self.cancelled = threading.Event()
        self.closed = False
        self.thread = None
        self.reset_needed = False

    def submit(self, packet):
        seq = packet.get("seq")
        if type(seq) is not int or not 0 < seq < 2**64:
            raise ValueError("sequence")
        with self.gate:
            if self.closed:
                return
            op = packet.get("op")
            if op == "cancel":
                if seq == self.seq:
                    self.cancelled.set()
                    self.latest = None
                    self.reset_needed = True
                    self.gate.notify()
                return
            if op not in ("inspect", "calibrate", "watch", "prepare_watch"):
                raise ValueError("operation")
            self.cancelled.set()
            self.cancelled = threading.Event()
            self.seq = seq
            self.latest = (packet, self.cancelled)
            if self.thread is None:
                self.thread = threading.Thread(
                    target=self._run, name="camera-reader", daemon=True
                )
                self.thread.start()
            self.gate.notify()

    def _run(self):
        while True:
            with self.gate:
                fresh = self.gate.wait_for(
                    lambda: self.closed or self.reset_needed or self.latest is not None,
                    timeout=8
                    if self.reader.watcher and self.reader.watcher.stream is not None
                    else None,
                )
                if self.reset_needed or self.closed or not fresh:
                    if self.reader.watcher:
                        self.reader.watcher.reset()
                    self.reset_needed = False
                if self.closed:
                    return
                if self.latest is None:
                    continue
                packet, flag = self.latest
                self.latest = None
            try:
                self._one(packet, flag)
            finally:
                del packet, flag

    def _one(self, packet, flag):
        start = time.monotonic()
        try:
            result = self.reader.inspect(packet, flag.is_set)
        except Cancelled:
            return
        except (ValueError, TypeError, OverflowError):
            result = {"error": "Проверь размер кадра и порядок углов экрана."}
        except Exception:  # noqa: BLE001 -- keep camera content and private paths out of logs
            result = {
                "error": "Не удалось прочитать кадр. Проверь локальные модели камеры и распознавания."
            }
        if not flag.is_set():
            if packet.get("op") == "prepare_watch" and "op" not in result:
                result = {
                    "op": "prepare_watch",
                    "error": "Не удалось подготовить модель экрана.",
                }
            if packet.get("op") == "watch" and "op" not in result:
                from .watch import verdict

                result.update(verdict("Не удалось проверить кадр."))
                result["error"] = "Проверь окно, запрос и файлы модели экрана."
            if packet.get("op") == "calibrate" and "calibration" not in result:
                result.update(
                    calibration=True,
                    quad=None,
                    confidence=0.0,
                    objects=[],
                    ocr="",
                    text="",
                )
            self.emit(
                {
                    "event": "camera",
                    "seq": packet["seq"],
                    "ms": round((time.monotonic() - start) * 1000),
                    **result,
                }
            )

    def close(self):
        with self.gate:
            self.closed = True
            self.cancelled.set()
            self.latest = None
            self.gate.notify_all()
        if self.thread is not None:
            self.thread.join(timeout=2)
