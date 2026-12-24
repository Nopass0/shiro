"""Local OCR for controls without accessibility names, using PP-OCR ONNX."""

from __future__ import annotations

import numpy as np

from .language import Element


def session(path, threads=3):
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = threads
    opts.inter_op_num_threads = 1
    opts.enable_cpu_mem_arena = False
    opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
    return ort.InferenceSession(
        str(path), sess_options=opts, providers=["CPUExecutionProvider"]
    )


class OCR:
    def __init__(self, folder, threads=3):
        self.det = session(folder / "det.onnx", threads)
        self.rec = session(folder / "rec.onnx", threads)
        self.charset = (
            [""]
            + (folder / "dict.txt").read_text(encoding="utf-8").splitlines()
            + [" "]
        )
        assert self.rec.get_outputs()[0].shape[-1] == len(self.charset)

    def detect(self, bgr, side=1152):
        import cv2

        h, w = bgr.shape[:2]
        scale = min(2.0, side / max(h, w))
        nw, nh = [max(32, round(v * scale / 32) * 32) for v in [w, h]]
        src = (
            cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_LINEAR).astype(np.float32)
            / 255.0
        )
        src = (src - np.array([0.485, 0.456, 0.406], np.float32)) / np.array(
            [0.229, 0.224, 0.225], np.float32
        )
        score = self.det.run(
            None, {self.det.get_inputs()[0].name: src.transpose(2, 0, 1)[None]}
        )[0][0, 0]
        contours, _ = cv2.findContours(
            (score > 0.30).astype("uint8"), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE
        )
        boxes = []
        for c in contours:
            x, y, a, b = cv2.boundingRect(c)
            if a < 3 or b < 3 or a / b < 0.36 or a / b > 75:
                continue
            conf = score[y : y + b, x : x + a].mean()
            if conf < 0.48:
                continue
            # DB shrink-map inverse for an axis-aligned line of text.
            delta = 1.55 * a * b / (2 * (a + b))
            left = max(0, int((x - delta) * w / nw))
            top = max(0, int((y - delta) * h / nh))
            right = min(w, int(np.ceil((x + a + delta) * w / nw)))
            bottom = min(h, int(np.ceil((y + b + delta) * h / nh)))
            if right - left >= 5 and bottom - top >= 5:
                boxes.append((left, top, right, bottom))
        return sorted(boxes, key=lambda b: (b[2] - b[0]) / (b[3] - b[1]))[:220]

    def read(self, bgr, boxes):
        import cv2

        if not boxes:
            return []
        parts = []
        for left, top, right, bottom in boxes:
            pix = bgr[top:bottom, left:right]
            width = min(640, max(8, round(pix.shape[1] * 48 / pix.shape[0])))
            parts.append(cv2.resize(pix, (width, 48)).astype(np.float32) / 127.5 - 1.0)
        out = []
        for i in range(0, len(parts), 10):
            batch = parts[i : i + 10]
            w = max(32, ((max(p.shape[1] for p in batch) + 7) // 8) * 8)
            x = np.zeros((len(batch), 3, 48, w), np.float32)
            for j, p in enumerate(batch):
                x[j, :, :, : p.shape[1]] = p.transpose(2, 0, 1)
            y = self.rec.run(None, {self.rec.get_inputs()[0].name: x})[0]
            for ids, probs in zip(y.argmax(-1), y.max(-1)):
                keep = (ids != 0) & (ids != np.r_[0, ids[:-1]])
                text = "".join(self.charset[j] for j in ids[keep]).strip()
                out.append((text, float(probs[keep].mean()) if keep.any() else 0.0))
        return out

    def __call__(self, bgr, side=1152):
        h, w = bgr.shape[:2]
        boxes = self.detect(bgr, side)
        results = []
        for (x, y, r, b), (text, conf) in zip(boxes, self.read(bgr, boxes)):
            if len(text) > 0 and conf > 0.52:
                results.append(
                    Element(text, "text", (x / w, y / h, r / w, b / h), source="ocr")
                )
        return results
