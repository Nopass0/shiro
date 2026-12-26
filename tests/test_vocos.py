"""CPU contract, overlap arithmetic and optional parity with pinned Vocos."""

from __future__ import annotations

import hashlib
import io

import numpy as np
import pytest

from shira.vocos import (
    BINS,
    FFT,
    HOP,
    LICENSE,
    RADIUS,
    Vocoder,
    _istft,
    _validate,
)


class _Analytical(Vocoder):
    """Output hop j depends on exactly j-28 to j+29 input frames."""

    def __init__(self):
        self.calls = []

    def _block(self, mel):
        self.calls.append(len(mel))
        before, after = RADIUS + 1, RADIUS + 2
        x = np.pad(mel[:, 0], (before, after))
        values = np.arange(len(mel) - 1)
        wave = x[values] + 2 * x[values + before] + 3 * x[values + before + after]
        return np.repeat(wave, HOP)


@pytest.mark.parametrize(
    "size", [0, 1, 2, 24, 25, 26, 44, 53, 54, 55, 128, 207, 320, 605]
)
@pytest.mark.parametrize("first,batch", [(1, 1), (7, 31), (24, 128)])
def test_every_hop_including_last_has_full_left_and_right_context(size, first, batch):
    mel = np.random.default_rng(1).standard_normal((size, 100), dtype=np.float32)
    expected = _Analytical().render(mel)
    v = _Analytical()
    blocks = list(v.stream(mel, first=first, batch=batch))
    assert len(expected) == max(size - 1, 0) * 256
    if size < 2:
        assert not blocks and not v.calls
        return
    assert blocks[0].size == min(first, size - 1) * HOP
    assert all(b.ndim == 1 and b.dtype == np.float32 for b in blocks)
    np.testing.assert_array_equal(np.concatenate(blocks), expected)
    assert v.calls[0] == min(size, first + RADIUS + 2)
    if v.calls[0] == size:
        assert len(v.calls) == 1


def test_cancellation_prevents_call_or_discards_current_block():
    v = _Analytical()
    x = np.zeros((500, 100), np.float32)
    assert list(v.stream(x, cancel=lambda: True)) == []
    assert v.calls == []
    assert list(v.stream(x, cancel=lambda: bool(v.calls))) == []
    assert len(v.calls) == 1
    v = _Analytical()
    stop = False
    stream = v.stream(x, cancel=lambda: stop)
    assert len(next(stream)) > 0
    stop = True
    assert list(stream) == [] and len(v.calls) == 1
    assert len(v.render(x)) == 499 * HOP


@pytest.mark.parametrize("value", [0, -1, True, 1.25, None])
def test_invalid_stream_block_size(value):
    with pytest.raises((TypeError, ValueError)):
        list(_Analytical().stream(np.zeros((20, 100), np.float32), batch=value))


def test_strict_log_mel_shape_and_finiteness():
    x = np.zeros((7, 100), np.float32)
    assert _validate(x[::-1]).flags.c_contiguous
    for bad in (x[:, 1:], x.T, x[None], x.astype("f8"), x[0]):
        with pytest.raises(ValueError):
            _validate(bad)
    for value in (np.nan, np.inf, -np.inf):
        x[-1, -1] = value
        with pytest.raises(ValueError):
            _validate(x)


@pytest.mark.parametrize("n", [2, 3, 4, 8, 65, 257])
def test_overlap_add_matches_centered_torch_istft(n):
    torch = pytest.importorskip("torch")
    rng = np.random.default_rng(n)
    coeff = rng.standard_normal((n, 2 * BINS), dtype=np.float32)
    coeff[0, 3] = 1000  # exp clamp
    a, b = torch.from_numpy(coeff).chunk(2, dim=1)
    matrix = torch.polar(a.exp().clamp(max=100), b)
    window = torch.hann_window(FFT)
    expected = torch.istft(matrix.T, FFT, hop_length=HOP, window=window)
    actual = _istft(coeff, window.numpy())
    assert actual.dtype == np.float32
    np.testing.assert_allclose(actual, expected.numpy(), atol=2e-7, rtol=2e-5)


def test_checkpoint_is_verified_before_deserialization(tmp_path, monkeypatch):
    import urllib.request

    pytest.importorskip("onnx")
    from scripts import vocos_export as ex

    path = tmp_path / "source.pt"
    payload = b"test checkpoint"
    monkeypatch.setattr(ex, "SIZE", len(payload))
    monkeypatch.setattr(ex, "SHA256", hashlib.sha256(payload).hexdigest())
    calls = []

    def fetch(url, timeout):
        calls.append((url, timeout))
        return io.BytesIO(payload + b"overlong")

    monkeypatch.setattr(urllib.request, "urlopen", fetch)
    with pytest.raises(FileNotFoundError):
        ex._verified(path)
    assert not calls
    with pytest.raises(ValueError, match="SHA-256"):
        ex._verified(path, download=True)
    assert not path.exists() and calls == [(ex.URL, 180)]
    monkeypatch.setattr(
        urllib.request, "urlopen", lambda *_a, **_kw: io.BytesIO(payload)
    )
    assert ex._verified(path, download=True) == payload
    assert path.read_bytes() == payload
    path.write_bytes(b"altered weights")
    with pytest.raises(ValueError, match="SHA-256"):
        ex._verified(path, download=True)
    assert path.read_bytes() == b"altered weights"
    with pytest.raises(FileExistsError):
        ex.export(path, path)


def test_real_runtime_quality_and_license():
    pytest.importorskip("onnx")
    pytest.importorskip("torch")
    from scripts import vocos_export as ex

    if not (ex.DEFAULT.is_file() and ex.OUTPUT.is_file()):
        pytest.skip("local export and pinned reference required")
    voc = Vocoder(ex.OUTPUT)
    meta = voc.model.get_modelmeta()
    assert LICENSE.strip() in meta.description
    assert meta.custom_metadata_map["sha256"] == ex.SHA256
    assert meta.custom_metadata_map["source"] == ex.URL
    assert "2023 Charactr Inc." in LICENSE
    checked = 0
    for name, mel, reference in ex.examples():
        if name not in ("hello", "confirm", "n12", "n12_noisy_mel"):
            continue
        row = ex.measure(voc, mel, reference)
        assert row["snr_db"] >= 65
        assert row["stream_snr_db"] >= 90
        assert row["stream_peak_error"] < 2e-5
        assert row["seam_error"] < 2e-5
        assert row["samples"] == HOP * (len(mel) - 1)
        assert row["blocks"] >= 2
        checked += 1
    assert checked >= 2


def test_architecture_rejects_unknown_precision():
    pytest.importorskip("onnx")
    from scripts.vocos_export import build

    with pytest.raises(ValueError):
        build({}, "other")
