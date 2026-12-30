"""No downloaded assets are needed for the local clock and locality checks."""

from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from bench.voice_flow_probe import voice
from bench.voice_repair import ROWS, skip
from shira import mel_contact as mc


def sample(text="я так р+ада, что тебе понр+авилось!", first=(10, 1, 16, 7)):
    d = np.full(len(text.replace("+", "")), 7, "i4")
    d[: len(first)] = first
    m = (d.sum() + 1) // 2
    return d, np.zeros((1, m, 200), "f")


def test_middle_band_dip_prevents_duplicate_stop():
    text = "я так р+ада, что тебе понр+авилось!"
    d, p = sample()
    edited = mc.reassign(text, d, p)
    assert edited[:4].tolist() == [16, 4, 7, 7]
    assert d[:4].tolist() == [10, 1, 16, 7]
    assert edited.sum() == d.sum()
    np.testing.assert_array_equal(edited[4:], d[4:])
    p.reshape(-1, 100)[14:16, 16:52] = -1.0
    assert mc.reassign(text, d, p) is None
    p.fill(0)
    p.reshape(-1, 100)[14:16, :16] = -1.0
    assert mc.reassign(text, d, p) is not None
    assert mc.reassign(text, d, p[:, :-1]) is None
    assert mc.reassign(text, d.astype("f"), p) is None


@pytest.mark.parametrize(
    "text",
    [
        "я т+ихо откр+ыла окно.",
        "я т+оже так м+ыслю.",
        "я т+огда не зн+ала.",
        "я т+еперь пон+яла.",
        "+я так скуч+ала!",
        "ур+а, мы вм+есте!",
        "ур+ок к+ончился.",
        "ур+а!",
        "я так+ая разн+ая.",
        "я тар+елку убрал+а.",
        "я танц+ую.",
    ],
)
def test_neighboring_context_is_unchanged(text):
    assert mc.reassign(text, *sample(text)) is None


def test_first_trill_is_preserved():
    t = "ур+а! мы усп+ели на авт+обус!"
    assert mc.reassign(t, *sample(t, (16, 17, 10))) is None


@pytest.mark.parametrize("odd", [0, 1])
def test_finite_halo_and_cancellation(odd):
    t = "я так р+ада, что тебе понр+авилось!"
    d, p = sample(t)
    d[-1] += odd
    m = (d.sum() + 1) // 2
    x = np.zeros((1, len(d), 256), "f")
    c = np.zeros((1, m, 256), "f")
    p = np.zeros((1, m, 200), "f")

    class Encoder:
        def run(self, _, feed):
            assert feed["ids"].shape == (1, len(d)) and feed["hints"][0, 0, 2]
            return x + 1, None

    class Prior:
        def run(self, _, feed):
            assert feed["indices"].shape == (1, 66)
            assert feed["phase"].shape == (1, 66, 8)
            assert np.all(feed["features"][:, 4:] == 0)
            return c[:, :33] + 1, p[:, :33] + 1

    args = t, d, x, c, p, Encoder(), Prior(), None
    z, a, b = mc.opening(*args, lambda: False)
    assert z.sum() == d.sum()
    for v in a, b:
        assert np.all(v[:, :25] == 1) and np.all(v[:, 25:] == 0)
    assert not c.any() and not p.any() and not x.any()
    for start in range(3):
        states = iter([False] * start + [True])
        assert mc.opening(*args, states.__next__) is None


def test_unique_board():
    assert len({t for _, _, t in ROWS}) == len(ROWS) == 32


def test_cl15_cancellation_and_manual_stress(tmp_path):
    base = Path("runs/mel90-base")
    if not (base / "mel/flow.onnx").is_file():
        pytest.skip("requires local cl15")
    try:
        for name in ("mel", "accent.bin"):
            (tmp_path / name).symlink_to(
                (base / name).resolve(), target_is_directory=name == "mel"
            )
        for f in Path("models").glob("voice_*.npz"):
            (tmp_path / f.name).symlink_to(f.resolve())
    except OSError:
        pytest.skip("requires symlink support")
    v = voice(tmp_path)
    text = "Я так соскучилась по нашему рыжему коту!"

    def say(t, **kw):
        return np.concatenate(list(v.stream(t, style="joy", **kw)))

    baseline = say(text)
    keep = [
        ("Я та́к соскучилась по нашему рыжему коту!", {}),
        ("Ура! Мы успели на последний автобус!", {}),
        ("Я тихо открою дверь.", {}),
        (text, {"mode": "elated"}),
    ]
    checks = [say(t, **kw) for t, kw in keep]
    with patch.object(mc, "opening", skip):
        old = say(text)
        assert len(old) == len(baseline) and not np.array_equal(old, baseline)
        for (t, kw), ref in zip(keep, checks, strict=True):
            np.testing.assert_array_equal(say(t, **kw), ref)
    live = True
    it = v.stream(text, style="joy", cancel=lambda: not live)
    first = next(it)
    live = False
    assert list(it) == []
    np.testing.assert_array_equal(first, baseline[: len(first)])
    np.testing.assert_array_equal(baseline, say(text))
