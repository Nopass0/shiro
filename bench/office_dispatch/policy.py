"""Малая политика по наблюдаемому состоянию. Тексты и координаты сюда не входят."""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np

from .command import Halt

MOVES = (
    "stop",
    "scan",
    "up",
    "open",
    "back",
    "fetch",
    "less",
    "same",
    "more",
    "next",
    "finish",
)
BINS = {"less": "Недостача", "same": "Сходится", "more": "Избыток"}


@dataclass(frozen=True)
class Observation:
    phase: str
    # Браузер. Первая и последняя метки, состояние обнаруженной записи.
    bottom: bool = False
    complete: bool = False
    seen: int = 0
    visible: bool = False
    correct: bool = False
    # Рабочее окно. Расчёт по двум независимо прочитанным числам.
    difference: int = 0
    aligned: bool = False
    # Общие состояния. Повтор разрешается только после изменения наблюдения.
    attempts: int = 0
    ambiguous: bool = False
    conflict: bool = False
    cancelled: bool = False
    verified: bool = False

    def vector(self):
        return [
            *(float(self.phase == q) for q in ("queue", "detail", "card", "review")),
            float(self.bottom),
            float(self.complete),
            float(self.seen == 0),
            float(self.seen == 1),
            float(self.seen >= 2),
            float(self.visible),
            float(self.correct),
            float(self.difference < 0),
            float(self.difference == 0),
            float(self.difference > 0),
            float(self.aligned),
            float(self.attempts == 1),
            float(self.attempts >= 2),
            float(self.ambiguous),
            float(self.conflict),
            float(self.cancelled),
            float(self.verified),
        ]


class Controller:
    def __init__(self, path="models/office_dispatch.npz"):
        with np.load(path, allow_pickle=False) as data:
            self.parts = [data[k] for k in ("a", "b", "c", "d")]
        n = len(Observation("queue").vector())
        for x, shape in zip(
            self.parts, [(n, 48), (48,), (48, len(MOVES)), (len(MOVES),)], strict=True
        ):
            if x.shape != shape or x.dtype != np.float32 or not np.isfinite(x).all():
                raise Halt("model")

    def predict(self, observation):
        t = time.perf_counter_ns()
        a, b, c, d = self.parts
        x = np.array(observation.vector(), dtype=np.float32)
        logits = np.maximum(0, x @ a + b) @ c + d
        k = int(logits.argmax())
        prob = float(1 / np.exp(logits - logits[k]).sum())
        self.microseconds = round((time.perf_counter_ns() - t) / 1000, 2)
        if not prob >= 0.90:
            return "stop", prob
        return MOVES[k], prob
