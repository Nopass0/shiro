"""Streaming Russian CTC recognition and acoustic event classification."""

from __future__ import annotations

import csv
import json

import numpy as np

from .ocr import session


class Listener:
    # All input is mono 16 kHz signed little-endian PCM, not saved to disk.
    def __init__(self, folder, threads=2, with_events=True):
        self.asr = session(folder / "tone.onnx", threads)
        self.events = session(folder / "yamnet.onnx", 1) if with_events else None
        vocab = json.loads((folder / "asr_vocab.json").read_text(encoding="utf8"))
        self.symbols = {v: k.replace("|", " ") for k, v in vocab.items()}
        with (folder / "events.csv").open(encoding="utf8") as f:
            self.labels = [r["display_name"] for r in csv.DictReader(f)]
        self.reset()

    def reset(self):
        self.state = np.zeros((1, 219729), np.float16)
        self.prev = 34
        self.buffer = ""
        self.quiet = 0
        self.frames = 0
        # No waveform. At most 12 blocks (race), 18 (technical question),
        # or 27 (private dictation). The largest holds 37,800 bytes of float32.
        self.score_limit = 12
        self.turn_scores = None

    def recognize(self, pcm):
        if len(pcm) != 4800:
            raise ValueError("expected 300 ms at 16 kHz")
        # 4-tap low pass before decimating to the telephony front-end.
        x = np.asarray(pcm, dtype=np.float32)
        x = np.convolve(
            np.pad(x, (1, 2)),
            np.asarray([0.125, 0.375, 0.375, 0.125], np.float32),
            "valid",
        )[::2]
        pred, self.state = self.asr.run(
            None,
            {"signal": x.astype(np.int32).reshape(1, 2400, 1), "state": self.state},
        )
        if self.turn_scores is not None:
            if self.frames < self.score_limit and pred.shape == (1, 10, 35):
                self.turn_scores.append(pred[0].copy())
            else:
                self.turn_scores = None
        for i in pred[0].argmax(-1).tolist():
            if i != self.prev and i != 34:
                self.buffer += self.symbols[i]
                self.quiet = 0
            else:
                self.quiet += 1
            self.prev = i
        self.frames += 1
        return self.buffer.strip()

    def tag(self, pcm, top=3):
        x = np.asarray(pcm, dtype=np.float32) / 32768.0
        if len(x) < 15600:
            x = np.pad(x, (0, 15600 - len(x)))
        y = self.events.run(["output_0"], {"waveform": x})[0].mean(0)
        return [(self.labels[i], round(float(y[i]), 4)) for i in np.argsort(-y)[:top]]

    def transcribe(self, pcm):
        self.reset()
        chunk = 4800
        data = np.pad(pcm, (0, (-len(pcm)) % chunk + 3 * chunk))
        for start in range(0, len(data), chunk):
            self.recognize(data[start : start + chunk])
        return self.buffer.strip()
