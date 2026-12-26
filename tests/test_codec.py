"""No private fixtures required for graph algebra, streaming or cancellation tests."""

from pathlib import Path

import numpy as np
import pytest
from scipy import signal

from scripts.codec_export import _check_source, _synthesis_matrix, _upsample, export
from shira.codec import (
    FRAME_SAMPLES,
    MAX_BLOCK,
    MODEL,
    SOURCE,
    Codec,
    Stream,
    _matrix,
    _Overlap,
    _Resampler,
)

ROOT = Path(__file__).resolve().parents[1]
FOLDER = ROOT / "data/raw/moss"
EXPORTED = ROOT / "runs/codec" / MODEL
TOKENS = ROOT / "data/raw/voice2/tokens.npz"


def _assert_pcm(parts, ref, tol=5e-7):
    for x in parts:
        assert x.dtype == np.float32 and x.ndim == 1 and x.flags.c_contiguous
    np.testing.assert_allclose(np.concatenate(parts), ref, atol=tol, rtol=0)


@pytest.mark.parametrize("factor", [2, 4])
def test_shuffle_fusion(factor):
    rng = np.random.default_rng(factor)
    x = rng.normal(size=(7, 6))
    a = rng.normal(size=(6, 5 * factor))
    b = rng.normal(size=(5, 9))
    expected = (x @ a).reshape(-1, 5, factor).transpose(0, 2, 1) @ b
    y = x @ _upsample(a, b, factor)
    np.testing.assert_allclose(y.reshape(expected.shape), expected, atol=1e-12)


def test_streaming_fir_matches_whole_signal_at_every_boundary():
    rng = np.random.default_rng(47)
    frames = [1, 2, 7, 1, 5]
    stereo = rng.uniform(-0.3, 0.3, (2, 3840 * sum(frames))).astype(np.float32)
    stereo[:, 3839:3842] = 1
    ref = signal.resample_poly(stereo.mean(0), 1, 3)
    folded, fallback = _Overlap(), _Resampler()
    fast_parts, original_parts = [], []
    offset = 0
    for n in frames:
        x = stereo[:, offset : offset + n * 3840]
        blocks = x.mean(0).reshape(-1, 120) @ _synthesis_matrix().astype(np.float32)
        fast_parts.append(folded.add(blocks))
        original_parts.append(fallback.add(x))
        offset += n * 3840
    fast_parts.append(folded.finish())
    original_parts.append(fallback.finish())
    _assert_pcm(fast_parts, ref)
    _assert_pcm(original_parts, ref)
    assert [len(x) for x in fast_parts] == [1270, 2560, 8960, 1280, 6400, 10]


def test_filter_rejects_alias_above_nyquist():
    # Without the low-pass, 12 kHz would alias to an audible 4 kHz tone.
    x = np.sin(2 * np.pi * 12000 / 48000 * np.arange(3840)).astype(np.float32)
    folded = _Overlap()
    y = folded.add(x.reshape(-1, 120) @ _synthesis_matrix().astype(np.float32))
    assert abs(y[20:-20]).max() < 0.002


class _Synthetic:
    def __init__(self):
        self.audio = _Overlap()
        self.calls = []

    def step(self, rows):
        self.calls.append(rows.copy())
        return self.audio.add(np.zeros((len(rows) * 32, 60), np.float32))


class _TestCodec(Codec):
    def __init__(self):
        self.backend = None

    def stream(self):
        self.backend = _Synthetic()
        return Stream(self.backend)


def test_row_shapes_chunks_and_flush():
    rows = np.arange(16 * 21).reshape(1, 21, 16).astype(np.int16)
    engine = _TestCodec()
    parts = list(engine.frames(rows, first=2, batch=4))
    assert [len(p) for p in parts] == [2550, *[5120] * 4, 3840, 10]
    assert sum(map(len, parts)) == 21 * FRAME_SAMPLES
    assert len(engine.decode(rows[0])) == len(engine.decode(rows))
    assert len(engine.decode([])) == 0
    stream = engine.stream()
    assert len(stream.push([])) == 0
    first = stream.push(rows[0, 0])
    assert len(first) == 1270
    assert len(stream.push(rows[:, 1:])) == 20 * FRAME_SAMPLES
    assert max(map(len, engine.backend.calls)) <= MAX_BLOCK
    assert len(stream.finish()) == 10
    assert len(stream.finish()) == 0
    with pytest.raises(RuntimeError):
        stream.push(rows)


@pytest.mark.parametrize("value", [-1, 1024, 2**32, 0.5, True])
def test_reject_invalid_code_before_mutating_cache(value):
    engine = _TestCodec()
    stream = engine.stream()
    with pytest.raises(ValueError):
        stream.push(np.full((1, 16), value))
    assert not engine.backend.calls
    assert len(stream.push(np.full((1, 16), 1023))) == 1270


@pytest.mark.parametrize("shape", [(1, 15), (2, 1, 16), (1, 1, 16, 1)])
def test_reject_wrong_code_shape(shape):
    with pytest.raises(ValueError):
        _matrix(np.zeros(shape, np.int32))


def test_lazy_rows_are_copied_before_generator_reuses_buffer():
    engine = _TestCodec()

    def generate():
        row = np.zeros(16, np.int32)
        for value in range(5):
            row[:] = value
            yield row

    engine.decode(generate(), first=3)
    np.testing.assert_array_equal(np.vstack(engine.backend.calls)[:, 0], np.arange(5))


def test_cancellation_never_consumes_next_row_or_flushes():
    engine = _TestCodec()
    stopped = False
    consumed = []

    def generate():
        for i in range(8):
            consumed.append(i)
            yield np.zeros(16, np.int16)

    frames = engine.frames(generate(), cancel=lambda: stopped)
    assert len(next(frames)) == 1270
    stopped = True
    assert list(frames) == []
    assert consumed == [0]
    assert list(engine.frames(generate(), cancel=lambda: True)) == []
    assert consumed == [0]


def test_corrupt_source_fails_before_export(tmp_path):
    (tmp_path / SOURCE).write_bytes(b"wrong source")
    with pytest.raises(ValueError, match="checksum"):
        _check_source(tmp_path)
    with pytest.raises(ValueError, match="separate"):
        export(tmp_path, tmp_path / SOURCE)
    assert (tmp_path / SOURCE).read_bytes() == b"wrong source"


@pytest.mark.skipif(
    not EXPORTED.exists() or not TOKENS.exists(),
    reason="local export and codes unavailable",
)
def test_local_stream_isolation_and_compaction():
    engine = Codec(EXPORTED.parent)
    assert engine.optimized
    with np.load(TOKENS, allow_pickle=False) as data:
        codes = np.concatenate([data[f"a{i}"] for i in range(8)])[:148]
    ref = engine.decode(codes, first=1, batch=8)
    # Two streams interleaved on one session must have disjoint attention state.
    one, two = engine.stream(), engine.stream()
    a = [one.push(codes[:1])]
    b = [two.push(codes[:3])]
    a.extend((one.push(codes[1:90]), one.push(codes[90:]), one.finish()))
    b.extend((two.push(codes[3:5]), two.finish()))
    _assert_pcm(a, ref, 1e-5)
    _assert_pcm(b, engine.decode(codes[:5]), 1e-5)


@pytest.mark.skipif(
    not (FOLDER / SOURCE).exists() or not EXPORTED.exists() or not TOKENS.exists(),
    reason="local source, export and codes unavailable",
)
def test_local_fallback_and_export_match_original():
    from bench.codec_quality import Reference

    with np.load(TOKENS, allow_pickle=False) as data:
        codes = data["a0"][:9].astype(np.int32)
    ref = Reference(FOLDER)(codes)
    for model in (FOLDER / SOURCE, EXPORTED):
        engine = Codec(model=model)
        _assert_pcm(list(engine.frames(codes)), ref, 1e-5)
