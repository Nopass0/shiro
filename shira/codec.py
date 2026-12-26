"""Streaming MOSS audio codes to mono float32 PCM. Runtime needs NumPy and ORT."""

from __future__ import annotations

import operator
from pathlib import Path

import numpy as np

MODEL = "codec16.onnx"
SOURCE = "moss_audio_tokenizer_decode_step.onnx"
FORMAT = "mono16-v1"
SAMPLE_RATE = 16000
FRAME_SAMPLES = 1280
# Per code frame: time steps, transformer layers, attention window in steps.
STAGES = ((4, 4, 500), (8, 2, 800), (16, 2, 1200), (32, 4, 1600))
MAX_BLOCK = 8
# Leave space for several appends between cache compactions.
RESERVE = MAX_BLOCK * 2


def _empty():
    return np.empty(0, dtype=np.float32)


def _positive(value):
    if isinstance(value, (bool, np.bool_)) or operator.index(value) < 1:
        raise ValueError("Expected a positive integer")
    return int(value)


def _matrix(codes):
    x = np.asarray(codes)
    if x.ndim == 1 and x.size == 0:
        return np.empty((0, 16), np.int32)
    if x.ndim == 3 and x.shape[0] == 1:
        x = x[0]
    if x.ndim == 1:
        x = x[None]
    if x.ndim != 2 or x.shape[1] != 16 or x.dtype.kind not in "iu":
        raise ValueError("Expected [N, 16] or [1, N, 16] integer codes")
    # Validate before narrowing or adding table offsets. ORT Gather accepts
    # negative indices, which would otherwise read a different codebook.
    if x.size and (x.min() < 0 or x.max() >= 1024):
        raise ValueError("Codes must be in 0..1023")
    return np.ascontiguousarray(x, dtype=np.int32)


def _join(parts):
    if not parts:
        return _empty()
    return parts[0] if len(parts) == 1 else np.concatenate(parts)


def _fir():
    """Same 61 taps as resample_poly(1, 3) with its default Kaiser window."""
    h = np.sinc((np.arange(61) - 30) / 3) * np.kaiser(61, 5.0)
    return h / h.sum()


class _Resampler:
    """Fallback for the original model's channels-first 48 kHz stereo."""

    def __init__(self):
        self.fir = _fir().astype(np.float32)
        self.history = np.zeros(30, np.float32)

    def _filter(self, x):
        return np.ascontiguousarray(np.convolve(x, self.fir, "valid")[::3])

    def add(self, stereo):
        x = np.concatenate((self.history, stereo.mean(axis=0)))
        self.history = x[-60:].copy()
        return self._filter(x)

    def finish(self):
        if len(self.history) == 30:
            return _empty()
        return self._filter(np.pad(self.history, (0, 30)))


class _Overlap:
    """Each 40-sample output block includes a 10-sample halo on both sides."""

    def __init__(self):
        self.tail = None

    def add(self, blocks):
        pcm = blocks[:, :40].copy()
        pcm[1:, :20] += blocks[:-1, 40:]
        trim = 10 if self.tail is None else 0
        if self.tail is not None:
            pcm[0, :20] += self.tail
        self.tail = blocks[-1, 40:].copy()
        return pcm.ravel()[trim:]

    def finish(self):
        return _empty() if self.tail is None else self.tail[:10].copy()


class _Original:
    def __init__(self, session):
        self.session = session
        self.state = {
            k.name: np.full(
                k.shape,
                -1 if "positions" in k.name else 0,
                np.float32 if k.type == "tensor(float)" else np.int32,
            )
            for k in session.get_inputs()[2:]
        }
        self.audio = _Resampler()

    def step(self, codes):
        pcm, size, *carry = self.session.run(
            None,
            dict(
                audio_codes=codes[None],
                audio_code_lengths=np.array([len(codes)], np.int32),
                **self.state,
            ),
        )
        if int(size[0]) != len(codes) * FRAME_SAMPLES * 3:
            raise ValueError("Unexpected MOSS output length")
        self.state = dict(zip(self.state, carry, strict=True))
        return self.audio.add(pcm[0, :, : size[0]])


class _Cache:
    """One time scale. All layers share lengths and rotary tables."""

    def __init__(self, io, stage, start_layer):
        self.rate, depth, self.window = STAGES[stage]
        capacity = self.window + RESERVE * self.rate
        self.length = 0
        self.end = np.zeros(1, np.int32)
        self.cos = np.zeros((capacity, 32), np.float32)
        self.sin = np.zeros_like(self.cos)
        io.bind_cpu_input(f"end{stage}", self.end)
        io.bind_cpu_input(f"capacity{stage}", np.array([capacity], np.int32))
        io.bind_cpu_input(f"cos{stage}", self.cos)
        io.bind_cpu_input(f"sin{stage}", self.sin)
        self.kv = []
        for layer in range(start_layer, start_layer + depth):
            for name in ("k", "v"):
                # GQA can append in place when past and present share storage.
                # Keep the arrays alive for the full lifetime of the binding.
                buf = np.zeros((1, 4, capacity, 64), np.float32)
                self.kv.append(buf)
                io.bind_cpu_input(f"{name}{layer}", buf)
                io.bind_output(
                    f"{name.upper()}{layer}",
                    "cpu",
                    0,
                    np.float32,
                    buf.shape,
                    buf.ctypes.data,
                )

    def append(self, pos, n, freq):
        steps = n * self.rate
        if self.length + steps > len(self.cos):
            # Keep the most recent window. Attention masks earlier positions.
            width = self.window
            for buf in self.kv:
                buf[:, :, :width] = buf[:, :, self.length - width : self.length].copy()
            self.length = width
        # Keys in the cache already have rotary embeddings. Only new absolute
        # positions need sin/cos rows, including after a cache compaction.
        t = pos * self.rate
        theta = np.arange(t, t + steps, dtype=np.float32)[:, None] * freq
        stop = self.length + steps
        np.cos(theta, out=self.cos[self.length : stop])
        np.sin(theta, out=self.sin[self.length : stop])
        self.end[0] = stop - 1
        self.length = stop


class _Fast:
    def __init__(self, session, freq):
        self.session, self.freq = session, freq
        self.io = session.io_binding()
        self.caches = []
        layer = 0
        for stage, (_, depth, _) in enumerate(STAGES):
            self.caches.append(_Cache(self.io, stage, layer))
            layer += depth
        self.pos = 0
        self.blocks = np.empty((1, MAX_BLOCK * 32, 60), np.float32)
        self.audio = _Overlap()

    def step(self, codes):
        n = len(codes)
        for cache in self.caches:
            cache.append(self.pos, n, self.freq)
        self.io.bind_cpu_input("audio_codes", codes[None])
        z = self.blocks[:, : n * 32]
        self.io.bind_output("blocks", "cpu", 0, np.float32, z.shape, z.ctypes.data)
        self.session.run_with_iobinding(self.io)
        self.pos += n
        return self.audio.add(z[0])


class Stream:
    """An independent, single-consumer utterance with bounded cache storage."""

    def __init__(self, decoder):
        self._decoder = decoder

    def push(self, codes):
        """Process one or more rows. The first block holds back ten FIR samples."""
        if self._decoder is None:
            raise RuntimeError("Stream is closed")
        rows = _matrix(codes)
        try:
            return _join(
                [
                    self._decoder.step(rows[i : i + MAX_BLOCK])
                    for i in range(0, len(rows), MAX_BLOCK)
                ]
            )
        except Exception:
            # An ORT failure can leave partially written keys in the cache.
            self._decoder = None
            raise

    def finish(self):
        """Flush the last ten samples, release all caches. Repeated calls are empty."""
        decoder, self._decoder = self._decoder, None
        return _empty() if decoder is None else decoder.audio.finish()


class Codec:
    """One CPU session, reusable across independent utterances.

    If folder/codec16.onnx is absent, use the original step model with the
    same mono FIR. Pass model=... to select an exported graph explicitly.
    """

    sample_rate = SAMPLE_RATE
    frame_samples = FRAME_SAMPLES

    def __init__(self, folder=Path("data/raw/moss"), threads=1, *, model=None):
        import onnxruntime as ort

        folder = Path(folder)
        if model is None:
            model = folder / MODEL if (folder / MODEL).is_file() else folder / SOURCE
        self.path = Path(model)
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = _positive(threads)
        opts.inter_op_num_threads = 1
        opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
        if self.path.name != SOURCE:
            # The exported graph is already fused. Keep CPU weight prepacking.
            opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
        self.session = ort.InferenceSession(
            str(self.path), sess_options=opts, providers=["CPUExecutionProvider"]
        )
        meta = self.session.get_modelmeta().custom_metadata_map
        self.optimized = meta.get("shiro.codec") == FORMAT
        if self.optimized:
            self.freq = np.fromstring(meta["shiro.invfreq"], dtype=np.float32, sep=",")
            if self.freq.shape != (32,) or not np.isfinite(self.freq).all():
                raise ValueError("Invalid rotary frequencies in codec model")
        elif self.path.name != SOURCE:
            raise ValueError("Unknown codec model format")

    def stream(self):
        """Create fresh attention and filter state. No context leaks across calls."""
        decoder = (
            _Fast(self.session, self.freq)
            if self.optimized
            else _Original(self.session)
        )
        return Stream(decoder)

    def frames(self, codes, first=1, batch=4, cancel=None):
        """Yield contiguous mono float32 chunks from an array or lazy code generator.

        The last short chunk flushes the FIR. Cancellation discards buffered audio
        and avoids requesting the next row from the upstream generator.
        """
        first, batch = _positive(first), _positive(batch)
        if cancel and cancel():
            return
        if isinstance(codes, (np.ndarray, list, tuple)):
            codes = _matrix(codes)
        end = object()
        rows = iter(codes)
        stream = None
        pending = []
        size = first
        while True:
            if cancel and cancel():
                return
            row = next(rows, end)
            if row is not end:
                # Some generators reuse their output array on every step.
                values = np.asarray(row)
                if values.shape != (16,):
                    raise ValueError("Expected one row of 16 codes")
                pending.append(values.copy())
                if len(pending) < size:
                    continue
            if pending:
                if cancel and cancel():
                    return
                if stream is None:
                    stream = self.stream()
                pcm = stream.push(pending)
                pending.clear()
                size = batch
                if cancel and cancel():
                    return
                yield pcm
            if row is end:
                break
        if stream is not None and not (cancel and cancel()):
            yield stream.finish()

    def decode(self, codes, first=1, batch=4, cancel=None):
        """Concatenate frames. A complete utterance contains 1280 samples per row."""
        return _join(list(self.frames(codes, first=first, batch=batch, cancel=cancel)))
