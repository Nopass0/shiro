"""mmap inputs, a single quantized session, and bounded prompt-state reuse."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from .ocr import session
from .text_codec import denoise


class TextRuntime:
    def __init__(self, path, threads=4, refresh=1, backend="cpu"):
        from tokenizers import Tokenizer

        self.path = Path(path)
        self.tokenizer = Tokenizer.from_file(str(self.path / "tokenizer.json"))
        self.emb = np.load(
            self.path / "embedding.npy", mmap_mode="r", allow_pickle=False
        )
        self.scales = np.load(
            self.path / "scale.npy", mmap_mode="r", allow_pickle=False
        )
        self.backend = "cpu"
        self.session = None
        if backend in ("cuda", "auto"):
            import onnxruntime as ort

            if "CUDAExecutionProvider" in ort.get_available_providers():
                try:
                    opts = ort.SessionOptions()
                    opts.intra_op_num_threads = threads
                    self.session = ort.InferenceSession(
                        str(self.path / "text.onnx"),
                        sess_options=opts,
                        providers=[
                            (
                                "CUDAExecutionProvider",
                                {
                                    "gpu_mem_limit": str(2304 * 1024**2),
                                    "arena_extend_strategy": "kSameAsRequested",
                                },
                            ),
                            "CPUExecutionProvider",
                        ],
                    )
                    if "CUDAExecutionProvider" in self.session.get_providers():
                        self.backend = "cuda"
                except (ValueError, RuntimeError):
                    self.session = None
        if self.session is None:
            self.session = session(self.path / "text.onnx", threads)
        pos = np.arange(1024, dtype=np.float32)[:, None]
        inv = 1 / (1_000_000.0 ** (np.arange(0, 128, 2, dtype=np.float32) / 128))
        freq = np.tile(pos * inv, (1, 2))[None].astype(np.float32)
        self.cos, self.sin = np.cos(freq), np.sin(freq)
        self.empty = np.empty((28, 2, 8, 0, 128), np.float32)
        self.refresh = max(1, refresh)
        self.reset()

    def reset(self):
        self.prefix = 0
        self.round = 0
        self.cache = None

    def logits(self, ids, positions):
        first = self.round % self.refresh == 0 or self.cache is None
        if self.round == 0:
            self.prefix = int(positions[0])
        p = 0 if first else self.prefix
        current = ids[p:]
        values = {
            "hidden": self.emb[current].astype(np.float32) * self.scales[current],
            "cos": self.cos[:, p : len(ids)],
            "sin": self.sin[:, p : len(ids)],
            "past": self.empty if first else self.cache,
            "positions": np.asarray(positions, dtype=np.int64) - p,
        }
        if first and self.refresh > 1:
            logits, kv = self.session.run(["logits", "present"], values)
            self.cache = kv[:, :, :, : self.prefix, :].copy(order="C")
        else:
            logits = self.session.run(["logits"], values)[0]
        self.round += 1
        return logits

    def reply(self, query, context="", **options):
        self.reset()
        try:
            return denoise(self, self.tokenizer, query, context, **options)
        finally:
            self.reset()


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--path", type=Path, default=Path(".local/q4"))
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--steps", type=int, default=16)
    p.add_argument("--length", type=int, default=32)
    p.add_argument("--refresh", type=int, default=1)
    p.add_argument("questions", nargs="+")
    a = p.parse_args()
    t = time.perf_counter()
    m = TextRuntime(a.path, a.threads, a.refresh)
    print("loaded in", time.perf_counter() - t, "s")
    for q in a.questions:
        start = time.perf_counter()
        s, tr = m.reply(q, length=a.length, steps=a.steps)
        print(q, repr(s), len(tr), round(time.perf_counter() - start, 3), flush=True)
