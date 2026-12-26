"""Small synthetic checkpoints exercise both student architectures offline."""

from __future__ import annotations

import hashlib
import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")
onnx = pytest.importorskip("onnx")
ort = pytest.importorskip("onnxruntime")
safetensors = pytest.importorskip("safetensors.numpy")

from scripts.mel_export import build, checkpoint, export
from shira.mel import Synth, durations
from shira.mel_model import Voice
from shira.mel_stream import StreamingSynth, _contract, _Prefix


@pytest.fixture(scope="module", autouse=True)
def one_cpu():
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(old)


def _source(path, residual=False, precision=np.float16, change=None, melody=False):
    cfg = {"width": 16, "depth": 7, "residual": residual}
    if melody:
        cfg.update(acting=True, melody=True)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(5541)
        net = Voice(**cfg).eval()
        if melody:
            with torch.no_grad():
                net.tune[-1].weight.normal_(0, 0.07)
                net.tune[-1].bias.normal_(0, 0.03)
    data = {
        k: v.detach().numpy().astype(precision) for k, v in net.state_dict().items()
    }
    net.load_state_dict({k: torch.from_numpy(v) for k, v in data.items()})
    if change:
        change(data, cfg)
    safetensors.save_file(data, path, metadata={"config": json.dumps(cfg)})
    return net.requires_grad_(False)


def _session(payload):
    opts = ort.SessionOptions()
    opts.inter_op_num_threads = 1
    opts.intra_op_num_threads = 1
    return ort.InferenceSession(
        payload, sess_options=opts, providers=["CPUExecutionProvider"]
    )


@pytest.mark.parametrize("residual", [True, False])
@pytest.mark.parametrize("precision", [np.float16, np.float32])
@pytest.mark.parametrize("mix", ["taps", "conv"])
@pytest.mark.parametrize("melody", [True, False])
def test_graphs_match_student(tmp_path, residual, precision, mix, melody):
    path = tmp_path / "test.safetensors"
    net = _source(path, residual, precision, melody=melody)
    graphs = build(path, conv=mix)
    assert set(graphs) == {"text.onnx", "prior.onnx", "flow.onnx"}
    for part, payload in graphs.items():
        graph = onnx.load_from_string(payload)
        meta = {kv.key: kv.value for kv in graph.metadata_props}
        assert meta["residual"] == str(int(residual))
        assert meta["part"] + ".onnx" == part
        assert meta["source_sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
        assert all(not w.external_data for w in graph.graph.initializer)
        assert all(not node.domain for node in graph.graph.node)
    enc, prior, flow = [
        _session(graphs[p + ".onnx"]) for p in ("text", "prior", "flow")
    ]
    rng = np.random.default_rng(129)
    for n, pairs in ((1, 1), (7, 2), (23, 113)):
        ids = rng.integers(80, size=(1, n), dtype=np.int64)
        hints = rng.standard_normal((1, n, 12), dtype=np.float32)
        ctrl = rng.standard_normal((1, 10 if melody else 4), dtype=np.float32)
        x, d = net.encode(
            *map(torch.from_numpy, (ids, hints, ctrl)), torch.ones(1, n, 1)
        )
        ox, od = enc.run(None, {"ids": ids, "hints": hints, "style": ctrl})
        np.testing.assert_allclose(ox, x.numpy(), atol=3e-6)
        np.testing.assert_allclose(od, d.numpy(), atol=2e-6)
        np.testing.assert_array_equal(
            durations(d.numpy(), hints[0]), durations(od, hints[0])
        )
        indices = rng.integers(n, size=(1, pairs * 2), dtype=np.int64)
        phase = rng.standard_normal((1, pairs * 2, 8), dtype=np.float32)
        c, g = net.condition(
            x,
            torch.from_numpy(indices),
            torch.from_numpy(phase),
            torch.ones(1, pairs * 2, 1),
        )
        oc, og = prior.run(None, {"features": ox, "indices": indices, "phase": phase})
        np.testing.assert_allclose(oc, c.numpy(), atol=5e-6)
        np.testing.assert_allclose(og, g.numpy(), atol=6e-6)
        state = rng.standard_normal((1, pairs, 200), dtype=np.float32)
        for t in (0, 0.5, 0.81, 1):
            time = np.full((1, 1, 1), t, np.float32)
            vel = net.predict(
                c,
                torch.from_numpy(state),
                torch.from_numpy(time),
                torch.ones(1, pairs, 1),
            )
            ov = flow.run(None, {"context": oc, "state": state, "time": time})[0]
            np.testing.assert_allclose(ov, vel.numpy(), atol=9e-6)


@pytest.mark.parametrize(
    "issue",
    [
        "nonfinite",
        "missing",
        "extra",
        "shape",
        "wrong_type",
        "cfg",
        "width",
        "zero_depth",
    ],
)
def test_rejects_unusable_source(tmp_path, issue):
    def change(data, cfg):
        if issue == "nonfinite":
            data["freq"][0] = np.inf
        elif issue == "missing":
            del data["freq"]
        elif issue == "extra":
            data["extra"] = np.zeros(1, np.float32)
        elif issue == "shape":
            data["emb.weight"] = data["emb.weight"][1:]
        elif issue == "wrong_type":
            data["freq"] = data["freq"].astype(np.int64)
        elif issue == "cfg":
            cfg["residual"] = 1
        elif issue == "width":
            cfg["width"] = 0
        elif issue == "zero_depth":
            cfg["depth"] = 0

    path = tmp_path / "bad.safetensors"
    _source(path, change=change)
    with pytest.raises(ValueError):
        export(path, tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_export_only_creates_new_files_and_pins_sha(tmp_path):
    path = tmp_path / "source.safetensors"
    _source(path)
    dest = tmp_path / "out"
    with pytest.raises(ValueError, match="SHA-256"):
        export(path, dest, sha256="0" * 64)
    dest.mkdir()
    protected = dest / "prior.onnx"
    protected.write_bytes(b"original")
    with pytest.raises(FileExistsError):
        export(path, dest)
    assert list(dest.iterdir()) == [protected]
    assert protected.read_bytes() == b"original"
    with pytest.raises(FileNotFoundError):
        export(path, dest, vocos=tmp_path / "missing")
    with pytest.raises(ValueError, match="Vocos"):
        export(path, dest, vocos=protected)
    wrong = tmp_path / "wrong.onnx"
    wrong.write_bytes(build(path)["text.onnx"])
    with pytest.raises(ValueError, match="Vocos"):
        export(path, dest, vocos=wrong)
    with pytest.raises(ValueError):
        checkpoint(protected)
    with pytest.raises(ValueError):
        build(path, conv="wrong")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    export(path, tmp_path / "new", sha256=digest)
    assert (tmp_path / "new" / "text.onnx").read_bytes() == build(path)["text.onnx"]


class _Flow:
    def __init__(self, radius):
        self.r = radius
        self.calls = []

    def run(self, _, feed):
        x = feed["state"]
        r = self.r
        self.calls.append(x.shape[1])
        h = np.pad(x, ((0, 0), (r, r), (0, 0)))
        z = (
            0.25 * h[:, : -2 * r]
            - 0.1 * x
            + 0.2 * h[:, 2 * r :]
            + feed["context"]
            + feed["time"]
        )
        return [z]


@pytest.mark.parametrize("radius", [1, 3, 31, 32])
@pytest.mark.parametrize("steps", [1, 2, 6, 9])
def test_incremental_flow_is_exact_including_short_edges(radius, steps):
    rng = np.random.default_rng(1983)
    flow = _Flow(radius)
    n = 401
    cond = rng.standard_normal((1, n, 9), dtype=np.float32)
    state = rng.standard_normal(cond.shape, dtype=np.float32)
    ts = np.linspace(0, 1, steps + 1, dtype=np.float32) ** np.float32(0.85)
    full = _Prefix(flow, cond, state.copy(), ts, radius, radius)
    assert full.advance(n, lambda: False)
    flow.calls.clear()
    partial = _Prefix(flow, cond, state.copy(), ts, radius, radius)
    for count in [1, 1, 2, 7, 24, 53, 160, 161, 399, 401]:
        assert partial.advance(count, lambda: False)
        np.testing.assert_array_equal(partial.state[:, :count], full.state[:, :count])
    assert flow.calls[0] == 1 + steps * radius
    for bad in [n - 1, n + 1, 0]:
        with pytest.raises(ValueError):
            partial.advance(bad, lambda: False)


def test_stop_in_flow_discards_velocity():
    flow = _Flow(1)
    x = np.ones((1, 47, 10), np.float32)
    solve = _Prefix(flow, x, x.copy(), np.linspace(0, 1, 7, dtype=np.float32), 1, 1)
    assert not solve.advance(3, lambda: bool(flow.calls))
    assert len(flow.calls) == 1
    np.testing.assert_array_equal(solve.state, x)


@pytest.mark.parametrize("residual", [False, True])
def test_real_synth_api_multiple_segments_and_cancel(tmp_path, monkeypatch, residual):
    import shira.vocos

    class Voc:
        def __init__(self, path, threads):
            pass

        def render(self, mel):
            return np.repeat((mel[:-1, 0] + mel[1:, 0]) * 0.5, 256)

        def stream(self, mel, cancel):
            yield self.render(mel)

    monkeypatch.setattr(shira.vocos, "Vocoder", Voc)
    ckpt = tmp_path / "small.safetensors"
    _source(ckpt, residual)
    export(ckpt, tmp_path / "graphs")
    net = StreamingSynth(
        tmp_path / "graphs",
        threads=1,
        steps=3,
        first=11,
        batch=24,
        rate=1.12,
        schedule=0.81,
        gain=0.71,
    )
    text = "Вот эта картинка мне особенно нравится. " * 4

    def compare():
        expected = np.concatenate(list(Synth.stream(net, text, "joy", 17)))
        actual = np.concatenate(list(net.stream(text, "joy", 17)))
        np.testing.assert_allclose(actual, expected, atol=2e-5)

    compare()
    stop = False
    it = net.stream(text, "joy", 17, cancel=lambda: stop)
    assert len(next(it)) == 11 * 256
    stop = True
    assert list(it) == []
    assert list(net.stream(text, cancel=lambda: True)) == []
    compare()
    net.settings["steps"] = 0
    compare()
    net.settings["steps"] = 1
    net.settings["controls"] = [0, 1, np.nan, 0]
    with pytest.raises(ValueError):
        list(net.stream(text))


@pytest.mark.parametrize(
    "name,bad",
    [
        ("steps", -1),
        ("steps", True),
        ("temperature", np.nan),
        ("rate", -0.1),
        ("gain", np.inf),
        ("schedule", 0),
    ],
)
def test_invalid_speech_controls_are_rejected_before_inference(name, bad):
    net = object.__new__(StreamingSynth)
    net.settings = {
        "steps": 3,
        "temperature": 0.72,
        "rate": 1.09,
        "gain": 1,
        "schedule": 1,
    }
    net.settings[name] = bad
    with pytest.raises(ValueError):
        list(net.stream("Тест."))


def test_metadata_mismatch_fails_before_inference(tmp_path):
    path = tmp_path / "any.safetensors"
    _source(path)
    net = type("N", (), {})()
    graphs = build(path)
    net.enc = _session(graphs["text.onnx"])
    net.prior = _session(graphs["prior.onnx"])
    net.flow = _session(graphs["flow.onnx"])
    assert _contract(net) == 19
    net.prior = net.flow
    with pytest.raises(ValueError):
        _contract(net)
