"""CPU export checks with tiny synthetic graphs, no network or voice fixtures."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path

import numpy as np
import pytest

onnx = pytest.importorskip("onnx")
from onnx import TensorProto as T
from onnx import helper as h
from onnx import numpy_helper as nh

from scripts import nano_accel as accel


def test_unsigned_shift_is_exact_including_extremes_and_scalar_zero():
    w = np.arange(-128, 128, dtype=np.int8).reshape(8, 32)
    tensor = nh.from_array(w, "weights")
    zero = nh.from_array(np.asarray(0, np.int8), "zero")
    accel._shift(tensor)
    accel._shift(zero)
    assert tensor.name == "weights" and tensor.data_type == T.UINT8
    assert tuple(zero.dims) == () and nh.to_array(zero).item() == 128
    recovered = nh.to_array(tensor).astype(np.int32) - int(nh.to_array(zero))
    np.testing.assert_array_equal(w, recovered)
    a = np.random.default_rng(3).integers(0, 256, (4096, 8), dtype=np.int32)
    np.testing.assert_array_equal(a @ w, a @ recovered)
    with pytest.raises(ValueError, match="signed"):
        accel._shift(tensor)


def _small_global():
    """Same operation layout and ports, with synthetic 4x4 projection weights."""
    rng = np.random.default_rng(11)
    input_names = ["x", "end", "capacity", "cos", "sin", *[f"p{i}" for i in range(24)]]
    inputs = [h.make_tensor_value_info(k, T.FLOAT, [1, 4]) for k in input_names]
    output_names = ["hidden", *[f"v{i}" for i in range(24)]]
    outputs = [h.make_tensor_value_info(k, T.FLOAT, [1, 4]) for k in output_names]
    initializers = [nh.from_array(np.asarray(0, np.int8), "zero")]
    nodes = []
    for i in range(48):
        name = f"w{i}"
        w = rng.integers(-12, 13, (4, 4), dtype=np.int8)
        initializers.append(nh.from_array(w, name + "_Q"))
        initializers.append(nh.from_array(np.full(4, 0.125, np.float32), name + "_S"))
        nodes.append(
            h.make_node(
                "DynamicQuantizeMatMul",
                ["x", name + "_Q", name + "_S", "zero"],
                [name],
                domain="com.microsoft",
            )
        )
    nodes.append(h.make_node("Sum", [f"w{i}" for i in range(48)], ["hidden"]))
    nodes.extend(h.make_node("Identity", [f"p{i}"], [f"v{i}"]) for i in range(24))
    return h.make_model(
        h.make_graph(nodes, "global", inputs, outputs, initializers),
        opset_imports=[h.make_opsetid("", 17), h.make_opsetid("com.microsoft", 1)],
        ir_version=10,
    )


def test_cpu_roundtrip_does_not_replace_the_source(tmp_path):
    from shira.speech import session

    original = tmp_path / "source.onnx"
    out = tmp_path / "cpu" / "global.onnx"
    model = _small_global()
    onnx.save_model(model, original)
    before = original.read_bytes()
    marker = accel.export(original, out)
    assert marker == hashlib.sha256(out.read_bytes()).hexdigest()
    assert original.read_bytes() == before
    assert accel.NOTICE in onnx.load(out).doc_string
    x = np.array([[0.0, -2.5, 4.25, 3.0]], np.float32)
    feed = {k.name: x for k in model.graph.input}
    a = session(original, 1).run(None, feed)
    b = session(out, 1).run(None, feed)
    for u, v in zip(a, b, strict=True):
        np.testing.assert_array_equal(u, v)
    for target in (original, out):
        with pytest.raises(FileExistsError):
            accel.export(original, target)
    assert original.read_bytes() == before
    with pytest.raises(ValueError):
        accel.export(out, tmp_path / "again.onnx")


def test_bad_topology_rejected_before_export(tmp_path):
    model = _small_global()
    model.graph.node.append(h.make_node("Cast", ["zero"], ["other"], to=T.FLOAT))
    with pytest.raises(ValueError, match="shared"):
        accel.convert(model)
    model = _small_global()
    model.graph.input[0].name = "unexpected"
    with pytest.raises(ValueError, match="expected a Shiro"):
        accel.convert(model)
    model = _small_global()
    model.graph.initializer[1].data_location = T.EXTERNAL
    f = tmp_path / "invalid.onnx"
    f.write_bytes(model.SerializeToString())
    with pytest.raises(ValueError, match="standalone"):
        accel.export(f, tmp_path / "broken.onnx")
    assert not (tmp_path / "broken.onnx").exists()


def test_export_cannot_replace_a_competing_file_or_leave_truncated_data(
    tmp_path, monkeypatch
):
    src, out = tmp_path / "source.onnx", tmp_path / "competing.onnx"
    onnx.save_model(_small_global(), src)
    real_convert = accel.convert

    def competing(*args, **kwargs):
        out.write_bytes(b"other export")
        return real_convert(*args, **kwargs)

    monkeypatch.setattr(accel, "convert", competing)
    with pytest.raises(FileExistsError):
        accel.export(src, out)
    assert out.read_bytes() == b"other export"

    def interrupted(_model, stream):
        stream.write(b"truncated")
        raise OSError("disk full")

    broken = tmp_path / "broken.onnx"
    monkeypatch.setattr(accel, "convert", real_convert)
    monkeypatch.setattr(onnx, "save_model", interrupted)
    with pytest.raises(OSError):
        accel.export(src, broken)
    assert not broken.exists()


def test_trim_only_unused_first_query():
    prefix = accel.LOCAL_QKV
    params = {}
    for i, (name, shape) in enumerate(
        (("_Q", (768, 2304)), ("_S", (2304,)), (".bias", (2304,)))
    ):
        values = np.arange(
            np.prod(shape), dtype=np.int8 if not i else np.float32
        ).reshape(shape)
        k = prefix + name
        params[k] = nh.from_array(values, k)
    expected = {k: nh.to_array(v)[..., 768:].copy() for k, v in params.items()}
    nodes = [
        h.make_node("Add", ["z", prefix + ".bias"], ["qkv"]),
        h.make_node("Split", ["qkv"], ["q", "k", "v"], axis=-1),
    ]
    graph = h.make_graph(nodes, "first", [], [])
    graph.node.append(h.make_node("Identity", ["q"], ["query"]))
    with pytest.raises(ValueError, match="still in use"):
        accel._kv_only(graph, params)
    del graph.node[-1]
    accel._kv_only(graph, params)
    assert list(graph.node[1].output) == ["k", "v"]
    for k, w in params.items():
        np.testing.assert_array_equal(nh.to_array(w), expected[k])


@pytest.mark.skipif(
    os.environ.get("SHIRO_TEST_NANO_ACCEL") != "1", reason="optional local MOSS export"
)
def test_actual_local_trim_does_not_change_unsigned_codes():

    path = Path("runs/fast/local.onnx")
    if not path.is_file():
        pytest.skip("local export unavailable")
    samples = []
    rng = np.random.default_rng(19)
    for _ in range(20):
        samples.append(
            {
                "hidden": rng.standard_normal((1, 768), np.float32),
                "seen": rng.random((16, 1, 1024)) < 0.075,
                "random": rng.random(17, dtype=np.float32),
                "settings": np.asarray([0.8, 0.95, 1.2], np.float32),
            }
        )

    # The same unsigned arithmetic on both sides isolates the query removal.
    def trial(trim):
        import onnxruntime as ort

        so = ort.SessionOptions()
        so.intra_op_num_threads = so.inter_op_num_threads = 1
        model = accel.convert(onnx.load(path), trim=trim)
        s = ort.InferenceSession(
            model.SerializeToString(), so, providers=["CPUExecutionProvider"]
        )
        return [
            (more.item(), codes.tobytes())
            for more, codes in (s.run(None, feed) for feed in samples)
        ]

    assert trial(False) == trial(True)


def test_streaming_startup_delay_collects_only_queue_deficits():
    from bench.nano_accel import startup_delay

    assert startup_delay([130], [80]) == 0
    assert startup_delay([100, 107, 80], [80, 240, 160]) == 27
    assert startup_delay([100, 60, 125], [80, 80, 160]) == 25
    assert startup_delay([100, 60, 125], [80, 160, 160]) == 0
    with pytest.raises(ValueError):
        startup_delay([100], [])
    for invalid in (-1, np.nan, np.inf):
        with pytest.raises(ValueError):
            startup_delay([0, invalid], [100, 100])
        with pytest.raises(ValueError):
            startup_delay([100, 100], [invalid, 0])


def test_bad_batches_and_missing_final_step_rejected_before_decode():
    from bench.nano_accel import _schedule

    for schedule in ((), (0,), (1.5,), (True,), (1, -1)):
        with pytest.raises(ValueError):
            _schedule(None, [1], [10, 10], schedule)
    for codes, steps in (([], [10]), ([1], [10]), ([1], [10, 10, 10])):
        with pytest.raises(ValueError):
            _schedule(None, codes, steps, (1,))


@pytest.mark.parametrize("length", [1, 2, 3, 4, 5, 11])
def test_scheduled_blocks_preserve_all_samples_and_pay_for_eos(length):
    from bench.nano_accel import BATCHES, _schedule

    class Dummy:
        def stream(self):
            self.first = True
            return self

        def push(self, frames):
            n = 1280 * len(frames) - 10 * int(self.first)
            self.first = False
            return np.ones(n, np.float32)

        def finish(self):
            return np.ones(10, np.float32)

    steps = [20.0] * length + [300.0]
    for schedule in BATCHES:
        pcm, metrics = _schedule(Dummy(), list(range(length)), steps, schedule)
        assert len(pcm) == length * 1280
        assert metrics["cpu_rtf"] >= sum(steps) / (len(pcm) / 16)
        assert metrics["extra_buffer_ms_at_1_5x_cost"] >= metrics["extra_buffer_ms"]
