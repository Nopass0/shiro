"""Scope and geometry of the offline pause and register experiment."""

from __future__ import annotations

import hashlib

import numpy as np
import pytest

from bench.voice_gaps import SHAPES, edits, load_weights, sample, trim
from bench.voice_gaps_features import boundaries, extract, quiet_range, summary
from bench.voice_gaps_fit import apply, target
from shira.mel import letters


class Fixed:
    def logit(self, gap):
        return -3.7


def params():
    weights = {k: np.zeros(shape, "f") for k, shape in SHAPES.items()}
    weights["scale"][:] = 1.0
    return weights


def test_check_weights_shape_hash_and_no_overflow(tmp_path):
    w = params()
    digest = hashlib.sha256(b"".join(w[k].tobytes() for k in sorted(w))).hexdigest()
    report = {"training": {"residual": {"weights": digest}}}
    path = tmp_path / "sample.npz"

    def write():
        np.savez(path, **{f"residual_{k}": v for k, v in w.items()})

    write()
    result, key = load_weights(path, report)
    assert key == digest and sorted(result) == sorted(w)
    w["mean"][-1] = 1.0
    write()
    with pytest.raises(ValueError, match="checkpoint"):
        load_weights(path, report)
    w["scale"][0] = 0.0
    write()
    with pytest.raises(ValueError, match="invalid transition"):
        load_weights(path, report)
    w["scale"] = w["scale"][:-1]
    write()
    with pytest.raises(ValueError):
        load_weights(path, report)


def setup(text="можешь позвон+ить?"):
    _, hints = letters(text)
    plain = text.replace("+", "")
    d = np.full(len(hints), 6, dtype="i4")
    d[plain.index(" ")] = 12
    n = d.sum()
    desc = np.ones((n, 4), "f")
    desc[:, 0] = 0
    pause = plain.index(" ") * 6
    desc[pause : pause + 12, 1] = -1
    desc[pause + 12 :, 0] = 1.32
    power = np.full(n, -1.0, "f")
    power[pause : pause + 12] = -42.0
    return text, plain, d, desc, power, pause


def test_pause_reference_uses_separate_clock_without_target_in_features():
    t, plain, d, q, e, i = setup()
    rd = d.copy()
    rd[plain.index(" ")] = 20
    r = (
        rd,
        np.insert(e, i, np.full(8, -45.0)),
        np.insert(q, i, np.full((8, 4), -1.0), axis=0),
    )
    a = (d, e, q)
    one = next(extract(Fixed(), "neutral", t, a, a))
    two = next(extract(Fixed(), "neutral", t, a, r))
    np.testing.assert_array_equal(one[0], two[0])
    assert np.all(np.abs(two[0]) <= 3)
    assert two[0].shape == (75,)
    assert one[1][0] == 12 and two[1][0] == 20
    assert one[2][0] == two[2][0] == 12
    y, init, mask = target({"base": one[2][None], "target": two[1][None]})
    assert y[0, 0] == 20 and init[0, 0] == 12 and mask.min() == 1
    np.testing.assert_array_equal(apply(params(), one[0][None], init, "residual"), init)
    with pytest.raises(ValueError, match="clocks"):
        next(extract(Fixed(), "neutral", t, a, (rd[:-1], e, q)))


def test_remove_only_a_quiet_core_and_never_a_letter_or_comma():
    _, plain, _, q, e, i = setup()
    g = next(boundaries(plain))
    a, b = i, i + 12
    assert quiet_range(e, a, b) == (a, b)
    desc = summary(q, e, a, b)
    span = trim(e, g, a, b, desc, -4.0, 2.0)
    assert span and (a + 2 <= span[0] < span[1] <= b - 2)
    assert trim(e, g, a, b, desc, -1.0, 0.0) is None
    assert trim(e, g._replace(mark=","), a, b, desc, -4.0, 0.0) is None
    assert (
        trim(e, g._replace(words=g.words._replace(right="что")), a, b, desc, -4.0, 0.0)
        is None
    )
    assert trim(e, g, a, b, desc, -4.0, 2.0) == span
    e[a + 6] = -21
    assert trim(e, g, a, b, desc, -4.0, 0.0) in (None, (a + 2, a + 4))
    e[a:b] = -26
    assert trim(e, g, a, b, desc, -4.0, 2.0) is None


def test_voicing_and_gates_limit_joint_prediction():
    _, plain, d, q, e, i = setup()
    model = params()
    model["2.bias"][:] = [-0.53, -1.8, 1.2]
    prior = (
        np.broadcast_to((e * (np.log(10.0) / 40))[:, None], (len(e), 100))
        .reshape(1, -1, 200)
        .astype("f")
    )
    rows, power = sample(Fixed(), "neutral", plain, d, prior, q[::2], model)
    cuts, steps, pitch, level, mapping = edits(rows, power, q[::2])
    assert cuts and steps and mapping is not None
    assert mapping[0] == 0 and mapping[-1] == len(e) - 1
    assert np.all(np.diff(mapping) > 0)
    assert len(mapping) == len(e) - sum(b - a for a, b in cuts)
    assert np.max(abs(pitch)) <= 0.889 and np.max(abs(level)) <= 1.333
    for v in (pitch, level):
        assert v.any() and not v[:7].any() and not v[-14:].any()
        assert not v[i // 2 : i // 2 + 6].any()
    np.testing.assert_allclose(rows[0][-1], [6.7, rows[0][3][7] - 5.4, 4.8], atol=1e-5)


def test_forbid_timing_on_hard_boundary_or_unrelated_context():
    text = "вижу солнце. ты уже здесь? дома, да."
    a, b, c, d, e, f = boundaries(text)
    assert a.words.previous == "" and a.words.following == ""
    assert b.mark == "." and b.words.previous == "вижу" and b.words.following == "уже"
    assert c.mark == " " and d.mark == " " and e.mark == "?" and f.mark == ","
