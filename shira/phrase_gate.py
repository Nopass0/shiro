"""Distinguish a request for phrasing from an edit and unrelated conversation."""

from __future__ import annotations
import re
import numpy as np
from .phrasing import checked

# A broad domain gate. Do not require the writing verb and its object to
# be adjacent; data determines whether they belong to the same clause.
MAY_WRITE = re.compile(
    r"\b(?:напис\w*|пиш\w*|напиш\w*|сочин\w*|накида\w*|накин\w*|состав\w*|"
    r"предлож\w*|придума\w*|сформулир\w*|формулиров\w*|наброс\w*|помо\w*|подготов\w*|"
    r"подскаж\w*|подбери|подобрать|текст\w*|просьб\w*|пару слов|сообщени\w*|ответ\w*|"
    r"объявлени\w*|письм\w*|переписк\w*|черновик\w*|фраз\w*|заготовк\w*)\b"
)
FOR_WRITING = re.compile(
    r"\b(?:сообщени\w*|письм\w*|формулир\w*|сформулир\w*|уведомлени\w*|фраз\w*|чат\w*|"
    r"ответ\w*|пару строк|пару слов|объявлени\w*|переписк\w*|написать|напиш\w*|черновик\w*|текст\w*)\b"
)


class Gate:
    def __init__(self, w, encoder):
        self.mode = str(w["mode"].item())
        if self.mode not in ("joint", "lexical", "context"):
            raise ValueError("invalid message gate")
        self.encoder = encoder
        size = 624 if self.mode == "joint" else 312
        for key, shape in dict(
            center=(2, 312), inp=(size, 48), b1=(48,), out=(48, 3), b2=(3,)
        ).items():
            setattr(self, key, checked(w, key, shape))

    def predict(self, q):
        enc = self.encoder
        ids = enc.tokenize([q])
        if not 3 <= ids.shape[1] <= 88:
            return (0, 1.0)
        vectors = []
        if self.mode != "lexical":
            vectors.append(enc.embed(ids)[0] - self.center[0])
        if self.mode != "context":
            num = ids[0, 1:-1]
            x = enc.table[num].astype(np.float32) * enc.scale[num]
            vectors.append(x.mean(0) - self.center[1])
        v = np.concatenate([x / max(float(np.linalg.norm(x)), 1e-6) for x in vectors])
        y = np.maximum(0, v @ self.inp + self.b1) @ self.out + self.b2
        k = int(y.argmax())
        p = float(1 / np.exp(y - y[k]).sum())
        return (k, p) if np.isfinite(p) else (0, 0.0)
