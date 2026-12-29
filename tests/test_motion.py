"""The motion policy consumes pixels in causal order. No game or external data."""

import hashlib
import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
import torch

from bench.motion_cache import kernel
from bench.motion_eval import apply, dump, eval_net, load, output
from bench.motion_java import compare, compile_java, replay
from bench.train_motion import fit_step, metric
from scripts.vpt_stream import actions, cache_path, source
from shira.motion import (
    AUX,
    HORIZON,
    MOTOR,
    WIDTH,
    decode,
    mirror,
    quantize,
    targets,
    torch_model,
)
from shira.optim import optimizer


def test_axes_and_tick_alignment():
    data = [
        {"pose": {"pitch": -2, "yaw": 178}, "mouse": [0.5, 4], "forward": 1, "jump": 1},
        {"pose": {"pitch": -1.5, "yaw": -178}, "right": 1},
        {"pose": {"pitch": -1.5, "yaw": -178}},
    ]
    y, accuracy = actions("\n".join(map(json.dumps, data)))
    assert accuracy == [1, 1]
    assert y.tolist() == [
        [1, 0, 0, 0, 1, 0, 0, 0, 0, 0.5, 4],
        [0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0],
        [0] * 11,
    ]
    with pytest.raises(ValueError, match="vocabulary"):
        actions(json.dumps({**data[1], "right": 3}))


def test_split_and_sample_provenance():
    manifest = json.loads(Path("data/vpt_manifest.json").read_text())
    assert len(manifest) == 156
    for k in ("episode", "sha256", "actions_sha256"):
        assert len({s[k] for s in manifest}) == 156
    assert sum(s["bytes"] for s in manifest) == 16715213712
    for part, count, frames in [
        ("train", 130, 722880),
        ("dev", 14, 81341),
        ("test", 12, 64559),
    ]:
        rows = [s for s in manifest if s["part"] == part]
        assert len(rows) == count
        assert sum(s["count"] for s in rows) == frames
        assert all((s["fold"] == "test") == (part == "test") for s in rows)
    for row in manifest:
        assert source(row["group"], row["shard"]).endswith(".tar")
        assert cache_path(Path("cache"), row["episode"]).parent == Path("cache")
    with pytest.raises(ValueError):
        cache_path(Path("cache"), "c07/../data")
    with pytest.raises(ValueError):
        source("c07", -1)


def test_targets_are_future_labels_only():
    y = np.zeros((17, AUX), np.float32)
    y[0, 0] = 1
    y[1, 2] = 1
    y[10, 9:] = [2, -4]
    z = targets(y)
    assert np.all(z[:, 0] == 0)
    assert z[0, 2] == pytest.approx(1 / HORIZON)
    assert z[1, 2] == 0
    assert np.allclose(z[0, -3:-1], np.tanh([0.1, -0.2]))
    assert np.all(z[-HORIZON:] == 0)
    assert not targets(y[:5]).any()


def test_angles_symmetry_mirror():
    a = np.array([0, 0.06, 0.08, 0.4, 0.78, 0.85, 6, 16], dtype="f")
    assert list(quantize(a)) == [7, 7, 8, 9, 9, 10, 12, 14]
    assert np.all(quantize(a) + quantize(-a) == 14)
    rng = np.random.default_rng(123)
    x, y = rng.normal(size=(2, 10, WIDTH)), rng.normal(size=(2, 10, AUX))
    u, v = mirror(x, y)
    assert np.array_equal(u[..., 5], -x[..., 55])
    assert np.array_equal(v[..., 2], y[..., 3])
    assert np.array_equal(v[..., -1], -y[..., -1])
    assert np.array_equal(u[..., -4], -x[..., -4])
    for m, n in zip(mirror(u, v), (x, y), strict=True):
        assert np.array_equal(m, n)


def test_joint_only_counts_correct_direction_and_tick():
    y = np.zeros((4, 11), "f")
    y[:2, 0] = y[:2, 4] = 1
    y[:, -1] = [-1, 1, 4, -3]
    mouse = -y[:, 9:].copy()
    mouse[0] *= -1
    key = y[:, :9].copy()
    key[1, 4] = 0
    got = metric(y, key, mouse)
    assert got["forward_jump_turn"] == [0.66667, 1, 1, 2]
    assert got["yaw"] == [0.25, 1, 4, 4]


def test_no_opposed_keys_clamped_look():
    k = np.ones((2, 9), "f")
    k[0, 1] = 0.7
    k[1, 0] = k[1, 2] = 0.7
    pred, angle = apply(
        k, np.array([[30, -30], [-1, 9]], "f"), {"keys": [0.5] * 7, "angles": [1, 1]}
    )
    assert list(pred[0, :7]) == [1, 0, 1, 0, 1, 0, 1]
    assert list(pred[1, :7]) == [0, 1, 0, 1, 1, 0, 1]
    assert np.array_equal(angle, [[9, -14], [-1, 9]])


def test_gru_is_causal_updates_weights_and_chunk_invariant():
    torch.manual_seed(12)
    net = torch_model(12, 10)
    rng = np.random.default_rng(7)
    x = rng.normal(size=(157, WIDTH)).astype("f")
    y = rng.integers(2, size=(157, AUX)).astype("f")
    z = output(net, x)
    x[81:] += 3
    z2 = output(net, x)
    assert z.shape == (157, MOTOR + AUX)
    assert np.array_equal(z2[:81], z[:81])
    assert not np.allclose(z2[81:], z[81:])
    assert np.allclose(output(net, x[:81]), z[:81], atol=1e-6)
    opt = optimizer("shira", net.parameters(), 0.003)
    before = net.motor.weight.detach().clone()
    loss = fit_step(net, opt, (x[None], y[None], targets(y)[None]), 0.65, True, 0.25)
    assert np.isfinite(loss) and not torch.equal(before, net.motor.weight)
    assert np.allclose(decode(z)[2].sum(-1), 1, atol=1e-6)


def test_test_requires_dev_calibration(tmp_path):
    np.savez(
        tmp_path / "c07-00001.npz",
        x=np.zeros((8, WIDTH), "f"),
        y=np.zeros((8, AUX), "f"),
        meta=np.frombuffer(b'{"part":"test","group":"c07","episode":"c07/00001"}', "B"),
    )
    with pytest.raises(ValueError, match="thresholds"):
        eval_net(torch_model(8, 8), tmp_path, "test")


def test_export_is_exact_and_split_is_disjoint():
    path = Path("models/motion-v2.npz")
    export = Path("integrations/motion/resources/shiro/motion.bin")
    a = json.loads(Path("reports/motion_v2_dev.json").read_text())
    b = json.loads(Path("reports/motion_v2_test.json").read_text())
    assert a["decision"] == b["decision"]
    assert (
        b["calibration"]
        == hashlib.sha256(Path("reports/motion_v2_dev.json").read_bytes()).hexdigest()
    )
    assert b["manifests"] == {
        key: hashlib.sha256(Path("data", filename).read_bytes()).hexdigest()
        for key, filename in (
            ("original", "vpt_manifest.json"),
            ("expanded", "vpt_expanded.json"),
            ("unseen", "vpt_expanded_test.json"),
        )
    }
    assert b["combined"]["frames"] == 114813
    assert len(b["extra"]["episodes"]) == 10
    assert a["combined"]["frames"] == 220734
    assert a["weights"] == b["weights"] == hashlib.sha256(path.read_bytes()).hexdigest()
    assert a["export"] == b["export"] == hashlib.sha256(export.read_bytes()).hexdigest()
    assert not {p["episode"] for p in a["combined"]["episodes"]} & {
        p["episode"] for p in b["combined"]["episodes"]
    }
    assert dump(load(path), a["decision"]) == export.read_bytes()


@pytest.mark.skipif(not shutil.which("g++"), reason="g++ unavailable")
def test_flow_direction_and_no_future(tmp_path):
    n, _ = kernel(tmp_path)
    a = np.random.default_rng(999).integers(16, 235, size=(3, 3456), dtype=np.uint8)
    a[1, :2304] = np.roll(a[0, :2304].reshape(36, 64), -2, axis=1).ravel()
    x = n(a)
    assert np.array_equal(x[:2], n(a[:2]))
    assert not x[0, -4:].any()
    assert x[1, -4] == pytest.approx(2, abs=0.1)
    assert abs(x[1, -3]) < 0.1
    with pytest.raises(ValueError):
        n(a[:, :99])


@pytest.mark.skipif(
    not (shutil.which("java") and shutil.which("g++")), reason="needs JDK 21 and g++"
)
def test_java_replay(tmp_path):
    jdk = subprocess.run(
        ["java", "--list-modules"], text=True, capture_output=True, check=False
    )
    if (
        "jdk.compiler@21" not in jdk.stdout
        or "x86" not in __import__("platform").machine().lower()
    ):
        pytest.skip("benchmark JVM requires x86-64 JDK 21")
    d = json.loads(Path("reports/motion_v2_dev.json").read_text())["decision"]
    net = load(Path("models/motion-v2.npz"))
    compile_java(tmp_path, dump(net, d))
    frames = np.random.default_rng(22).integers(
        16, 236, size=(108, 3456), dtype=np.uint8
    )
    p = tmp_path / "a.yuv"
    frames.tofile(p)
    a, t = replay(tmp_path, p, "yuv", 8)
    assert t["frames"] == len(frames)
    gap = compare(net, frames, d, a)
    assert gap["frames_different_keys"] == 0
    assert gap["angle_abs_max_deg"] < 0.001
    p = tmp_path / "a.rgb"
    np.zeros((4, 128 * 72 * 3), np.uint8).tofile(p)
    a, _ = replay(tmp_path, p, "rgb", 1)
    assert not a[0, 50:].any()
