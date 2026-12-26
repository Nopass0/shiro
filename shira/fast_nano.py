"""Local streaming speech from the exported acoustic model. No Torch at runtime."""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np

from .codec import Codec
from .speech import session

STYLE = {"neutral": 0, "bright": 1, "calm": 2, "playful": 3}
BOOKS = np.arange(16)


def clean_text(text):
    s = re.sub(r"\bshiro\b", "Широ", str(text), flags=re.IGNORECASE)
    return " ".join(s.split())


class FastNano:
    sample_rate = 16000

    def __init__(
        self, folder=Path(".local/models/nano"), threads=2, local_threads=1, cache=True
    ):
        import sentencepiece as sp

        folder = Path(folder)
        self.spm = sp.SentencePieceProcessor(model_file=str(folder / "tokenizer.model"))
        with np.load(folder / "tables.npz", allow_pickle=False) as pack:
            self.text = pack["text"]
            self.audio = pack["audio"]
            self.styles = pack["styles"]
            self.before = pack["prefix"].tolist()
            self.after = pack["after"].tolist()
            self.suffix = pack["suffix"].tolist()
            self.ref = pack["ref"].astype(np.int32)
        if (
            self.text.shape != (16384, 768)
            or self.audio.shape != (16, 1024, 768)
            or self.styles.shape not in ((3, 768), (4, 768))
            or not (2 <= len(self.ref) <= 200)
            or self.ref.shape[1:] != (16,)
            or self.ref.min() < 0
            or self.ref.max() >= 1024
        ):
            raise ValueError("bad acoustic checkpoint")
        self.g = session(folder / "global.onnx", threads)
        self.l = session(folder / "local.onnx", local_threads)
        self.codec = Codec(folder, threads=1)
        self._keys = [i.name for i in self.g.get_inputs()[4:]]
        self._none = (np.empty((12, 0, 64), np.float32),) * 24
        self._prefix = {}
        self.cache = cache
        ang = np.arange(2048, dtype=np.float32)[:, None] * (
            10000.0 ** (-np.arange(0, 64, 2, dtype=np.float32) / 64.0)
        )
        self._cos = np.cos(ang)[None, :, None, :]
        self._sin = np.sin(ang)[None, :, None, :]
        self.settings = (0.8, 0.95, 1.2)
        if "capacity" in {s.name for s in self.g.get_inputs()}:
            from .nano_cache import SharedGlobal

            SharedGlobal(self.g, capacity=1200).attach(self)

    def _style(self, style):
        i = STYLE.get(style, 0)
        return i if i < len(self.styles) else 1

    def reset(self):
        self._prefix.clear()

    def _step(self, x, past):
        n = len(x)
        start = past[0].shape[1]
        end = start + n
        if end > 2048 or n < 1:
            raise ValueError("speech context exceeded")
        mask = np.zeros((n, end), np.float32)
        if n > 1:
            mask[:, start:] = np.triu(np.full((n, n), -1.0e4, np.float32), 1)
        feed = dict(zip(self._keys, past))
        feed.update(
            x=x, mask=mask, cos=self._cos[:, start:end], sin=self._sin[:, start:end]
        )
        y = self.g.run(None, feed)
        return y[0], y[1:]

    def prepare(self, style="neutral"):
        s = self._style(style)
        if s in self._prefix:
            return self._prefix[s]
        ids = [4] + self.before + [6] + [8] * len(self.ref) + [7] + self.after
        x = self.text[ids].astype(np.float32)
        i = 2 + len(self.before)
        for j in range(16):
            x[i : i + len(self.ref)] += self.audio[j, self.ref[:, j]]
        x[i - 1 : i + len(self.ref)] += self.styles[s]
        _, state = self._step(x, self._none)
        if self.cache:
            self._prefix[s] = state
        return state

    def generate(self, text, style="neutral", seed=17, cancel=None, limit=275):
        text = clean_text(text)
        if not text or (cancel and cancel()):
            return
        ids = self.spm.encode(text)
        if len(ids) > 512:
            raise ValueError("speech chunk too long")
        s = self._style(style)
        z = self.styles[s]
        past = self.prepare(style)
        x = self.text[ids + self.suffix + [6]].astype(np.float32)
        x[-1] += z
        rng = np.random.default_rng(seed)
        seen = np.zeros((16, 1, 1024), bool)
        settings = np.asarray(self.settings, np.float32)
        for i in range(min(limit, 26 + len(text) * 3)):
            if cancel and cancel():
                return
            h, past = self._step(x, past)
            if cancel and cancel():
                return
            more, codes = self.l.run(
                ["more", "codes"],
                {
                    "hidden": h,
                    "seen": seen,
                    "random": rng.random(17, dtype=np.float32),
                    "settings": settings,
                },
            )
            if not more.item():
                break
            row = codes[0].astype(np.int32)
            seen[BOOKS, 0, row] = True
            x = self.audio[BOOKS, row].sum(axis=0, keepdims=True, dtype=np.float32)
            x += self.text[9]
            x += z
            yield row

    def frames(
        self, text, style="neutral", seed=17, cancel=None, limit=275, first=1, batch=3
    ):
        codes = self.generate(text, style=style, seed=seed, cancel=cancel, limit=limit)
        yield from self.codec.frames(codes, first=first, batch=batch, cancel=cancel)
