import numpy as np
import pytest

from bench.far_audio import pcm
from scripts.tone_cpu import main, packed


def test_float_wav_conversion_does_not_turn_quiet_room_into_silence():
    x = pcm(np.array([0.0, 0.02, -0.02, 0.5, 1.0, -1.0, 3.0, -4.0], dtype=np.float32))
    assert x.tolist() == [0, 655, -655, 16384, 32767, -32768, 32767, -32768]
    assert x.dtype == np.dtype("<i2")
    with pytest.raises(ValueError):
        pcm(np.array([np.inf]))
    with pytest.raises(ValueError):
        pcm(np.zeros((3, 2)))


@pytest.mark.parametrize("bits", [7, 8])
def test_per_output_scaling_bounds_error_and_pair_sum(bits):
    x = np.random.default_rng(71).normal(size=(384, 768)).astype("f4")
    x[:, 0] = 0
    q, s = packed(x, bits)
    assert np.isfinite(s).all() and np.all(s > 0)
    assert q.dtype == np.int8
    assert (abs(x - q * s) <= 0.5001 * s).all()
    assert int(np.abs(q.astype("i4")).max()) == 2 ** (bits - 1) - 1
    if bits == 7:
        assert 2 * 255 * int(np.max(np.abs(q))) <= 32767
    assert not np.any(q[:, 0])


def test_refuse_bad_graph_or_overwrite(tmp_path):
    pytest.importorskip("onnx")
    source = tmp_path / "unrecognized.onnx"
    source.write_bytes(b"fixture")
    with pytest.raises(ValueError, match="unexpected"):
        main(source, tmp_path / "out.onnx", 7)
    with pytest.raises(FileExistsError):
        main(source, source, 7)
    assert source.read_bytes() == b"fixture"
    with pytest.raises(ValueError):
        packed(np.ones((3, 3)), 4)
    with pytest.raises(ValueError):
        packed(np.full((2, 3), np.nan), 7)
