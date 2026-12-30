"""Receptive-field isolation and validation for frozen cl15 stop residuals."""

from pathlib import Path
from threading import Event

import numpy as np
import pytest

from bench.voice_groups import alternatives
from bench.voice_velar_board import board
from bench.voice_velar_fit import inputs, spots
from bench.voice_velar_profile import VERSION, Velar
from shira.language import clean
from shira.mel_emphasis import SOURCE
from shira.mel_sampler import DesktopVoice


def profile():
    centre = np.stack([np.full(256, v, dtype="f") for v in (0.8, -0.8)])
    return Velar(SOURCE, centre, np.full_like(centre, 0.04))


def test_held_out_partitions_cannot_shift_the_training_centres():
    import torch

    # Columns contain independent hidden values with unique addresses.
    x = torch.arange(24, dtype=torch.float32).view(4, 6, 1)
    j = torch.tensor([3, 2, 5, 1])
    bounds = torch.tensor([[1, 3, 6]] * 4)
    y = torch.zeros(4, 64, 100)
    labels = torch.tensor([0, 1, 0, 1])
    valid = torch.tensor([False, False, True, True])
    for amount in (0.0, 1.0, 700.0):
        x[valid] += amount
        data, pools, centre = inputs(
            (x, None, None, y, torch.tensor([64] * 4), j, bounds, labels, valid)
        )
        np.testing.assert_array_equal(centre[:, 0].numpy(), [3.0, 8.0])
        np.testing.assert_array_equal(data[5].sum(-1).numpy(), [1, 2, 1, 2])
        assert len(pools) == 4
        assert [int(pools["train", k][0]) for k in (0, 1)] == [0, 1]
        np.testing.assert_allclose(data[-1].sum(1).numpy(), 1.0, atol=1e-6)


def test_training_clocks_require_spoken_stop_and_vowel():
    d = np.full(23, 5)
    plain = "погоди, город и гора."
    assert list(spots(plain, d)) == [(0, 2), (1, 8), (1, 16)]
    for k in (2, 3, 8, 9, 16, 17):
        d[k] = 1
        assert len(list(spots(plain, d))) == 2
        d[k] = 5


def test_profile_keys_and_ranges(tmp_path):
    p = profile()
    f = tmp_path / "sample.npz"
    assert Velar.load(f, SOURCE) is None
    np.savez(f, version=VERSION, source=SOURCE, centre=p.centre, delta=p.delta)
    assert Velar.load(f, SOURCE)
    assert Velar.load(f, "a" * 64) is None
    for z in (p.delta[:, :-1], p.delta.astype(float), p.delta * np.nan, p.delta + 25):
        with pytest.raises(ValueError):
            Velar(SOURCE, p.centre, z)
    with pytest.raises(ValueError):
        p.encode("x", np.zeros((1, 1, 256), "f"), mode="any")


def test_only_the_stop_changes_for_explicit_target_forms():
    p = profile()

    def altered(t, mode):
        x = np.zeros((1, len(t), 256), "f")
        y = p.encode(t, x, mode=mode)
        np.testing.assert_array_equal(x, 0)
        return np.flatnonzero(y[0, :, 0]).tolist()

    line = "погоди, гонка идёт. голос с горы!"
    assert altered(line, "learned") == [2, 8]
    assert altered(line, "transfer") == [2, 8, 20, 28]
    for kind, _, text, _ in board():
        plain = clean(text)
        if kind != "other":
            assert alternatives(kind, plain)
            assert altered(plain, "transfer")
        if kind in ("race", "wait"):
            for mode in ("mean", "learned"):
                (j,) = altered(plain, mode)
                assert plain[j : j + 2] == "го"
        if kind == "transfer_go" or kind == "other" and "\u0301" not in text:
            assert not altered(plain, "learned")


def test_live_scope_preserves_emphasis_accents_and_interruptions(tmp_path):
    base = Path("runs/mel90-base")
    if not (base / "mel/flow.onnx").is_file():
        pytest.skip("requires local cl15")
    try:
        for name in ("mel", "accent.bin"):
            (tmp_path / name).symlink_to(
                (base / name).resolve(), target_is_directory=name == "mel"
            )
        for f in Path("models").glob("voice_*.npz"):
            if f.name != "voice_velar.npz":
                (tmp_path / f.name).symlink_to(f.resolve())
    except OSError:
        pytest.skip("requires local cl15 profiles")
    v = DesktopVoice(tmp_path, threads=1, groups="clear", entry="narrow")
    if not v.clusters:
        pytest.skip("cl15 profile required")
    w = profile()
    v.fast_cpu = False

    def speak(t, mode, delivery="auto"):
        if mode:
            with w.use(v, mode):
                return np.concatenate(list(v.stream(t, mode=delivery, seed=302)))
        return np.concatenate(list(v.stream(t, mode=delivery, seed=302)))

    sample = "Погоди, я ещё не закончила!"
    expected = speak(sample, False)
    changed = speak(sample, "learned")
    assert len(expected) == len(changed)
    assert not np.array_equal(expected, changed)
    cancel = Event()
    with w.use(v, "learned"):
        stream = v.stream(sample, seed=302, cancel=cancel.is_set)
        y = next(stream)
        np.testing.assert_array_equal(y, changed[: len(y)])
        cancel.set()
        assert list(stream) == []
    for t, d in [
        (sample, "angry"),
        ("Погоди́.", "auto"),
        ("Мы пропустили старт.", "auto"),
        ("Начинаем гонку!", "elated"),
    ]:
        np.testing.assert_array_equal(speak(t, False, d), speak(t, "learned", d))
    np.testing.assert_array_equal(speak(sample, "learned"), changed)
