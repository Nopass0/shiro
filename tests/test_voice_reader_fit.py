"""Tests of the private teacher-label recognizer used during adaptation."""

import json
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from bench import voice_reader_fit as reader


def test_alignment_treats_punctuation_as_one_space_and_keeps_timing():
    text = "под+ожди, ещё."
    duration = np.array([0 if c == "+" else 5 for c in text], dtype="i4")
    values = reader.align(text, duration)
    assert "".join(reader.characters[k] for k in values[:, 0]) == "подожди еще"
    assert values[:, 1].sum() == duration.sum()
    assert reader.decode([1, 1, 0, 1, 1, 0]) == "аа"
    assert reader.dist("когда", "куда") == 2
    with pytest.raises(ValueError):
        reader.align("+а", [3, 4])
    with pytest.raises(ValueError):
        reader.align("?", [1])


def test_masked_neural_reader_pads_odd_lengths_and_trains_both_heads():
    def row(text, n):
        phones = reader.align(text, n)
        mel = np.full((sum(n), 50), 129, dtype="u1")
        return mel, phones[:, 0], phones[:, 1]

    batch = reader.make_batch([row("ш+иро", [6, 0, 7, 4, 2]), row("ой", [5, 4])])
    x, ids, frames, counts, anchors, mask = batch
    assert x.shape == (2, 20, 50)
    assert ids.shape == (2, 4)
    assert frames.tolist() == [10, 5] and counts.tolist() == [4, 2]
    assert mask.sum(1).tolist() == [10, 5]
    assert not anchors[1, 5:].any()
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(4)
        model = reader.Ear(h=16, depth=2)
        value, stats, pred = reader.objective(model, batch)
        value.backward()
        assert torch.isfinite(stats).all()
        assert pred.shape == (2, 10)
        for layer in (model.anchor, model.classifier):
            assert torch.isfinite(layer.weight.grad).all()
            assert layer.weight.grad.abs().sum() > 0


def test_reader_checkpoint_shape_and_aggregate_report():
    reports = json.loads(Path("reports/voice_reader_fit.json").read_text())
    assert reports["parameters"] == sum(p.numel() for p in reader.Ear().parameters())
    assert all("demo" not in row["dev"] for row in reports["epochs"])
    a, b = (reports["epochs"][n]["dev"] for n in (0, -1))
    assert b["letters"] == a["letters"] > 1000
    assert b["cer"] < a["cer"] and b["wer"] < a["wer"]


def test_cache_uses_manifest_and_partitions_and_no_empty_shard(tmp_path, monkeypatch):
    info = tmp_path / "manifest.json"
    info.write_text("{}")
    monkeypatch.setattr(reader, "REFERENCE", info)
    mel = np.full((7, 50), 130, dtype="u1")
    ids = np.array([1, 2], dtype="u1")
    d = np.array([4, 3], dtype="u2")

    def source():
        for i in range(1024):
            yield ("valid" if i < 2 else "train"), "calm", mel, ids, d

    monkeypatch.setattr(reader, "rows", source)
    reader.collect(tmp_path)
    assert len(list(tmp_path.glob("z*.npz"))) == 1
    assert sum(1 for _ in reader.records(tmp_path, True)) == 2
    assert sum(1 for _ in reader.records(tmp_path)) == 1022
    info.write_text('{"new":true}')
    with pytest.raises(ValueError):
        next(reader.records(tmp_path))
