"""Local, cancellable 16 kHz VITS streaming. No Torch or network requests."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .pronounce import Pronouncer, chunks


def session(path, threads):
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = threads
    opts.inter_op_num_threads = 1
    opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
    return ort.InferenceSession(
        str(path), sess_options=opts, providers=["CPUExecutionProvider"]
    )


def inputs(session, style, **values):
    if any(k.name == "mood" for k in session.get_inputs()):
        values["mood"] = np.array(
            [[float(style == "bright"), float(style == "calm")]], dtype=np.float32
        )
    return values


class Voice:
    def __init__(self, folder=Path(".local/models"), threads=2, accent=None):
        self.reader = Pronouncer(accent or folder / "accent.bin")
        self.enc = session(folder / "say.onnx", threads)
        self.dec = session(folder / "wave.onnx", threads)

    def prior(self, text, rng, rate=1.0, style="neutral"):
        ids = self.reader.encode(text)
        if len(ids) < 5:
            return None
        if len(ids) > 420:
            raise ValueError("too many symbols")
        speed, noise, timing = {
            "calm": (0.92, 0.43, 0.15),
            "bright": (1.05, 0.6, 0.42),
            "neutral": (1.0, 0.51, 0.25),
        }.get(style, (1.0, 0.51, 0.25))
        mean, logs, logd = self.enc.run(
            None,
            inputs(
                self.enc,
                style,
                ids=ids[None],
                noise=rng.standard_normal((1, 2, len(ids)), dtype=np.float32) * timing,
            ),
        )
        repeats = (
            np.ceil(np.exp(logd[0]) / np.clip(rate * speed, 0.72, 1.4))
            .clip(1, 36)
            .astype(np.int64)
        )
        if repeats.sum() > 1200:
            raise ValueError("speech duration out of bounds")
        means = np.repeat(mean[0], repeats, axis=0)
        std = np.exp(np.repeat(logs[0], repeats, axis=0))
        z = means + noise * rng.standard_normal(means.shape, dtype=np.float32) * std
        return np.ascontiguousarray(z.T[None], dtype=np.float32)

    def stream(
        self,
        text,
        rate=1.0,
        style="neutral",
        seed=None,
        cancel=None,
        frame_chunk=64,
        margin=22,
    ):
        rng = np.random.default_rng(seed)
        first = True
        for sentence in chunks(text[:1500]):
            pending = [sentence]
            while pending:
                if cancel and cancel():
                    return
                part = pending.pop(0)
                if len(self.reader.encode(part)) > 420:
                    if len(part) <= 1:
                        continue
                    pending = chunks(part, max(1, len(part) // 2)) + pending
                    continue
                prior = self.prior(part, rng, rate, style)
                if prior is None:
                    continue
                if not first:
                    yield np.zeros(2600, np.int16)
                first = False
                end = prior.shape[2]
                i = 0
                while i < end:
                    if cancel and cancel():
                        return
                    count = min(24, frame_chunk) if i == 0 else frame_chunk
                    j = end if end - i <= count + 12 else i + count
                    start = max(0, i - margin)
                    stop = min(end, j + margin)
                    y = self.dec.run(
                        None,
                        inputs(
                            self.dec,
                            style,
                            prior=np.ascontiguousarray(prior[..., start:stop]),
                        ),
                    )[0][0]
                    y = y[(i - start) * 256 : (j - start) * 256].copy()
                    if i == 0:
                        y[:80] *= np.linspace(0.0, 1.0, 80)
                    if j == end:
                        y[-128:] *= np.linspace(1.0, 0.0, 128)
                    if cancel and cancel():
                        return
                    yield np.clip(y * 32000, -32767, 32767).astype("<i2")
                    i = j

    def synthesize(self, text, **kw):
        return np.concatenate([np.empty(0, np.int16), *self.stream(text, **kw)])
