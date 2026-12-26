"""Streaming global MOSS decoder with per-utterance in-place ONNX Runtime KV."""

from __future__ import annotations

import numpy as np


def _phases(capacity):
    angles = np.arange(capacity, dtype=np.float32)[:, None] * (
        10000.0 ** (-np.arange(0, 64, 2, dtype=np.float32) / 64.0)
    )
    return np.cos(angles), np.sin(angles)


class _SharedState:
    """Bound storage belongs to one utterance. A cached prefix remains immutable."""

    def __init__(self, owner, prefix=None):
        self.owner = owner
        self.pos = 0
        if prefix is not None:
            if len(prefix) != 24 or prefix[0].ndim != 3:
                raise ValueError("Expected 24 key and value arrays")
            self.pos = prefix[0].shape[1]
            shape = (12, self.pos, 64)
            if self.pos > owner.capacity or any(p.shape != shape for p in prefix):
                raise ValueError("Incompatible global prefix")
        self.io = owner.session.io_binding()
        self.end = np.zeros(1, np.int32)
        self.io.bind_cpu_input("end", self.end)
        self.io.bind_cpu_input("capacity", np.array([owner.capacity], np.int32))
        self.io.bind_cpu_input("cos", owner.cos)
        self.io.bind_cpu_input("sin", owner.sin)
        self.storage = []
        for layer in range(12):
            for before, after in (("k", "key"), ("v", "val")):
                buf = np.zeros((1, 12, owner.capacity, 64), np.float32)
                if prefix is not None and self.pos:
                    buf[0, :, : self.pos] = prefix[len(self.storage)]
                self.storage.append(buf)
                self.io.bind_cpu_input(f"{before}{layer}", buf)
                self.io.bind_output(
                    f"{after}{layer}", "cpu", 0, np.float32, buf.shape, buf.ctypes.data
                )
        self.hidden = np.empty((1, 768), np.float32)
        self.io.bind_output(
            "hidden", "cpu", 0, np.float32, self.hidden.shape, self.hidden.ctypes.data
        )

    def append(self, x):
        if x.ndim != 2 or x.shape[1] != 768:
            raise ValueError("Expected an array of shape [rows, 768]")
        stop = self.pos + len(x)
        if not len(x) or stop > self.owner.capacity:
            raise ValueError("Speech context exceeded")
        self.end[0] = stop - 1
        self.io.bind_cpu_input("x", np.ascontiguousarray(x, dtype=np.float32))
        self.owner.session.run_with_iobinding(self.io)
        self.pos = stop
        return self.hidden.copy()

    def snapshot(self):
        result = tuple(buf[0, :, : self.pos].copy() for buf in self.storage)
        for array in result:
            array.flags.writeable = False
        return result


class SharedGlobal:
    """Callable for FastNano._step using a file path or an existing CPU session.

    Instantiate once and attach before the first utterance. Prefix generation
    returns a snapshot. All subsequent appends use a private mutable cache.
    """

    def __init__(self, model, threads=1, capacity=2048):
        if not 1 <= capacity <= 2048:
            raise ValueError("Expected a context between 1 and 2048 rows")
        if hasattr(model, "io_binding"):
            self.session = model
        else:
            from .speech import session

            self.session = session(model, threads)
        names = [i.name for i in self.session.get_inputs()]
        if names[:5] != ["x", "end", "capacity", "cos", "sin"] or len(names) != 29:
            raise ValueError("Expected a Shiro shared KV global model")
        self.capacity = capacity
        self.cos, self.sin = _phases(capacity)

    def __call__(self, x, past=None):
        if isinstance(past, _SharedState):
            if past.owner is not self:
                raise ValueError("State belongs to a different session")
            return past.append(x), past
        state = _SharedState(self, past)
        is_prefix = state.pos == 0
        hidden = state.append(x)
        return hidden, state.snapshot() if is_prefix else state

    def attach(self, voice):
        """Replace the global session on this idle benchmark instance only."""
        voice.reset()
        voice.g = self.session
        voice._step = self
        return voice
