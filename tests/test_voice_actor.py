"""Public numerical checks, independent of recordings or frozen voice weights."""

from types import SimpleNamespace

import numpy as np
import pytest

from bench.voice_actor import BOUNDS, SIZES, VERSION, Actor, letter_marks
from shira.mel import letters
from shira.mel_emphasis import SOURCE


def arrays(seed=61):
    rng = np.random.default_rng(seed)
    z = {k: rng.normal(0, 0.05, s).astype("f") for k, s in SIZES.items()}
    z["bounds"] = BOUNDS.copy()
    return z


def test_marks_distinguish_question_and_stress():
    t = "а т+ы?"
    plain = t.replace("+", "")
    cues = letters(t)[1]
    marks = letter_marks(plain, cues, np.arange(10, dtype="f"))
    assert marks.shape == (len(plain), 37) and marks.dtype == np.float32
    np.testing.assert_array_equal(marks[:, 11:23], cues)
    np.testing.assert_array_equal(marks[-1, 23:27], [1.0, 0.0, 1.0, 0.0])
    assert marks[-1, 28] == 1.0 and np.all(np.diff(marks[:, 28]) > 0)
    np.testing.assert_array_equal(
        marks[:, -4:], np.broadcast_to(np.arange(4), (len(plain), 4))
    )
    with pytest.raises(ValueError):
        letter_marks(t, cues, np.arange(10, dtype="f"))


def test_no_extra_encoder_at_zero_or_invalid_mix():
    def forbidden(*args, **kwargs):
        raise AssertionError("unexpected secondary encoder")

    a = Actor(SOURCE, arrays())
    ids, cues = letters("м+ир?")
    raw = np.zeros((1, len(ids), 256), "f")
    args = ("мир?", ids[None], cues[None], np.zeros((1, 10), "f"), raw, forbidden)
    np.testing.assert_array_equal(a.predict(*args, 0.0), raw)
    for value in (-0.01, 1.001, float("nan")):
        with pytest.raises(ValueError):
            a.predict(*args, value)


@pytest.mark.parametrize("field", ["missing", "nan", "bounds", "dim", "type"])
def test_invalid_profile(field):
    w = arrays()
    if field == "missing":
        del w["extra.bias"]
    if field == "nan":
        w["axis"][2, 6] = np.nan
    if field == "bounds":
        w["bounds"][0] = 12
    if field == "dim":
        w["base"] = w["base"][:3]
    if field == "type":
        w["axis"] = w["axis"].astype("f8")
    with pytest.raises(ValueError):
        Actor(SOURCE, w)


def test_actor_only_for_specific_frozen_graph(tmp_path):
    z = tmp_path / "actor.npz"
    assert Actor.load(z, SOURCE) is None
    np.savez(z, version="unknown", source=SOURCE, **arrays())
    assert Actor.load(z, SOURCE) is None
    np.savez(z, version=VERSION, source=SOURCE, **arrays())
    assert Actor.load(z, "unrelated") is None
    assert Actor.load(z, SOURCE).source == SOURCE
    np.savez(z, version=VERSION, source="unrelated", **arrays())
    assert Actor.load(z, SOURCE) is None


@pytest.mark.parametrize(
    ("t", "mix"), [("д+а?", 0.67), ("д+обрый в+ечер, ш+иро!", 1.0)]
)
def test_numpy_prediction_matches_torch_with_frozen_clock(t, mix, tmp_path):
    torch = pytest.importorskip("torch")
    from bench.voice_actor_fit import Brush, export

    raw_weights = arrays()
    with torch.random.fork_rng():
        net = Brush(torch.tensor(raw_weights["axis"]))
    net.load_state_dict(
        {k: torch.tensor(x) for k, x in raw_weights.items() if k != "axis"}
    )
    path = tmp_path / "profile.npz"
    export(net, path)
    a = Actor.load(path, SOURCE)
    ids, cues = letters(t)
    plain = t.replace("+", "")
    n = len(ids)
    code = np.linspace(-2.0, 2.0, 10, dtype="f")[None]
    code[0, 3] = 2.0
    rng = np.random.default_rng(71)
    bias = rng.normal(0, 1, (1, n, 256)).astype("f")
    world = rng.normal(0, 0.1, (10, 256)).astype("f")
    raw = bias + code @ world
    backup = code.copy()
    seen = []

    def encoder(_, feed):
        np.testing.assert_array_equal(ids[None], feed["ids"])
        np.testing.assert_array_equal(cues[None], feed["hints"])
        np.testing.assert_array_equal(backup[:, 4:], feed["style"][:, 4:])
        assert np.all(np.abs(feed["style"]) <= 2)
        seen.append(feed["style"].copy())
        return bias + feed["style"] @ world, None

    class Stub:
        def encode(self, i, hints, ctrl, valid):
            return torch.tensor(bias) + ctrl @ torch.tensor(world), None

        def condition(self, x, ix, phase, mask):
            return x, x[:, :, :200]

    actual = a.predict(plain, ids[None], cues[None], code, raw, encoder, mix)
    np.testing.assert_array_equal(code, backup)
    assert len(seen) == 1
    sess = SimpleNamespace(cl=Stub(), readout=torch.zeros(257, 4))
    c = torch.tensor(raw)
    p = c[:, :, :200]
    b = {
        "ids": torch.tensor(ids)[None, :, None],
        "h": torch.tensor(cues)[None],
        "style": torch.tensor(code)[:, None],
        "valid": torch.ones(1, n, 1),
        "features": torch.tensor(letter_marks(plain, cues, code[0]))[None],
        "x": c,
        "c": c,
        "p": p,
        "m": torch.ones(1, n, 1),
        "p0": p,
        "c0": c,
        "ix": torch.arange(n)[None],
        "phase": torch.zeros(1, n, 8),
    }
    with torch.no_grad():
        trained, *_ = net(sess, b, mix)
    np.testing.assert_allclose(actual + raw, trained.numpy(), atol=1e-6)
