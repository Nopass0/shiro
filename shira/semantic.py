"""Text embeddings used by semantic routing, fast replies, and local lessons."""

import numpy as np

from .ocr import session


class Meaning:
    def __init__(self, folder, threads=1):
        from tokenizers import Tokenizer

        self.tok = Tokenizer.from_file(str(folder / "ru_tokens.json"))
        self.tok.enable_truncation(max_length=96)
        self.table = np.load(folder / "ru_table.npy", mmap_mode="r", allow_pickle=False)
        self.scale = np.load(folder / "ru_scale.npy", mmap_mode="r", allow_pickle=False)
        self.net = session(folder / "semantic.onnx", threads)

    def tokenize(self, texts):
        tokens = [self.tok.encode(text[:1500]).ids for text in texts]
        ids = np.zeros((len(texts), max(len(t) for t in tokens)), dtype=np.int64)
        for row, x in zip(ids, tokens):
            row[: len(x)] = x
        return ids

    def embed(self, ids):
        data = self.table[ids].astype(np.float32) * self.scale[ids]
        return self.net.run(None, {"x": data, "mask": (ids != 0).astype(np.float32)})[0]

    def encode(self, texts):
        return self.embed(self.tokenize(texts))
