"""Offline streaming tests. No footage, network or compiler required."""

import hashlib
import json

import numpy as np
import pytest

from bench import motion_stream as stream


@pytest.fixture()
def episode(monkeypatch, tmp_path):
    calls = []
    raw = b"synthetic clip"
    labels = [{"pose": {"pitch": 0, "yaw": 0}, "jump": i == 1} for i in range(3)]
    data = b"\n".join(json.dumps(d).encode() for d in labels)
    row = {
        "group": "c08",
        "shard": 3,
        "episode": "c08/00123",
        "bytes": len(raw),
        "count": 3,
        "fold": "train",
        "part": "dev",
        "offset": 0,
        "start": 100,
        "sha256": hashlib.sha256(raw).hexdigest(),
        "actions_sha256": hashlib.sha256(data).hexdigest(),
        "axis_agreement": [1.0, 1.0],
    }
    header = {
        k: v for k, v in row.items() if k not in ("part", "sha256", "axis_agreement")
    }
    file = tmp_path / "manifest.json"
    file.write_text(json.dumps([row]))

    def split():
        calls.append("split")
        return {row["episode"]: "train"}

    def fetch(path, start, count):
        calls.append((start, count))
        return raw

    def decode(path, count):
        assert path.read_bytes() == raw
        return np.zeros((count, 3456), "B")

    monkeypatch.setattr(
        stream,
        "kernel",
        lambda: (lambda frame: np.ones((len(frame), stream.FEATURES), "f"), "kernel-A"),
    )
    monkeypatch.setattr(stream, "scan", lambda *args: (header, data))
    monkeypatch.setattr(stream, "split", split)
    monkeypatch.setattr("scripts.vpt_stream.piece", fetch)
    monkeypatch.setattr(stream, "decode", decode)
    return tmp_path / "dest", file, row, calls


def test_stream_retains_arrays_only_and_reuses_offline(episode):
    root, file, row, calls = episode
    assert stream.build(root, file) == (row["bytes"], 3)
    p = stream.cache_path(root, row["episode"])
    assert list(root.iterdir()) == [p]
    with np.load(p, allow_pickle=False) as z:
        assert set(z.files) == {"meta", "kernel", "x", "y"}
        assert z["x"].shape == (3, 244) and z["x"].dtype == np.float16
        assert z["y"][:, 4].tolist() == [0, 1, 0]
    assert stream.build(root, file) == (0, 3)
    assert calls == ["split", (100, row["bytes"])]
    file.write_text(json.dumps([dict(row, start=112)]))
    with pytest.raises(RuntimeError, match="00123"):
        stream.build(root, file)
    assert list(root.iterdir()) == [p]


@pytest.mark.parametrize(
    "change",
    [
        {"sha256": "a" * 64},
        {"actions_sha256": "b" * 64},
        {"axis_agreement": [0.4, 0.5]},
        {"count": 2},
        {"shard": 4},
        {"bytes": 5},
    ],
)
def test_stream_fails_closed_and_discards_partial_data(episode, change):
    root, file, row, _calls = episode
    file.write_text(json.dumps([{**row, **change}]))
    with pytest.raises(RuntimeError, match="00123"):
        stream.build(root, file)
    assert not list(root.iterdir())


def test_stream_does_not_train_on_test_or_duplicates(episode):
    root, file, row, calls = episode
    for entries in (
        [row, dict(row, episode="c08/00203", part="train")],
        [row, row],
        [dict(row, fold="test")],
        [dict(row, part="test")],
        [dict(row, part="leak")],
    ):
        file.write_text(json.dumps(entries))
        with pytest.raises(ValueError):
            stream.build(root, file)
    assert calls == [] and not root.exists()


def test_stream_discards_nan_before_publish(episode, monkeypatch):
    root, file, _, _ = episode
    monkeypatch.setattr(
        stream,
        "kernel",
        lambda: (lambda frame: np.full((len(frame), 244), np.nan), "test"),
    )
    with pytest.raises(RuntimeError):
        stream.build(root, file)
    assert not list(root.iterdir())
