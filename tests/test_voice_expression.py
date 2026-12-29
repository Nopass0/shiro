"""Properties of the conditional pitch transport, intent mixing and fallbacks."""

import shutil
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from bench.voice_expression import fit, paired
from shira.affect import DELIVERY
from shira.mel import Synth, delivery_code
from shira.mel_expression import (
    BLEND,
    PITCH,
    PROGRESS,
    STYLES,
    VERSION,
    Expression,
    blend,
    progress,
)
from shira.mel_sampler import INTENTS, DesktopVoice, interpretation

SOURCE = "a" * 64


def example():
    y = np.linspace(-0.83, 0.44, len(PITCH), dtype="f")
    return Expression(SOURCE, np.tile(y, (len(STYLES), len(PROGRESS), 1)))


def test_missing_incompatible_and_invalid(tmp_path):
    p = tmp_path / "voice_expression.npz"
    assert Expression.load(p, SOURCE) is None
    np.savez(p, source=SOURCE, version=VERSION, curves=example().curves)
    assert Expression.load(p, "b" * 64) is None
    loaded = Expression.load(p, SOURCE)
    np.testing.assert_array_equal(loaded.curves, example().curves)
    for v in (np.nan, np.inf, -1.1, 3.0):
        z = example().curves
        z[-1, 0, -1] = v
        with pytest.raises(ValueError):
            replace(loaded, curves=z)
    with pytest.raises(ValueError):
        replace(loaded, source="Z" * 64)
    with pytest.raises(ValueError):
        replace(loaded, curves=loaded.curves[:, :2])
    np.savez(p, source=SOURCE, version="unknown", curves=loaded.curves)
    assert Expression.load(p, SOURCE) is None


def test_position_is_finite_per_clause_including_empty_last_slot():
    text = "где? вон там. всё!"
    spans = np.full(len(text), 5)
    spans[-1] = 0
    u = progress(text, spans, (int(spans.sum()) + 1) // 2)
    assert np.isfinite(u).all() and np.all((u >= 0) & (u <= 1))
    assert (np.diff(u) < 0).sum() == 2
    assert progress("а.", np.array([2, 0]), 1).item() == 0.5


def test_voicing_gates_tiny_and_long_contexts():
    rng = np.random.default_rng(731)
    for n in (1, 3, 5, 13, 67):
        q = rng.uniform(-1.8, 1.8, (n, 4)).astype("f")
        spans = np.array([n, n])
        for style in (*STYLES, "annoyed", "serious", "focused", "sad"):
            t = example().contour("да", spans, q, style)
            np.testing.assert_array_equal(t[:, 1:], q[:, 1:])
            muted = q[:, 1] <= -0.2
            np.testing.assert_array_equal(t[muted], q[muted])
            assert np.max(abs(t[:, 0] - q[:, 0])) <= 0.33001
            assert t.dtype == np.float32


def test_transport_uses_only_own_training_sample():
    rng = np.random.default_rng(123)
    samples = []
    for style in range(len(STYLES)):
        for part in PROGRESS:
            f = rng.normal(size=40)
            samples.append(
                np.column_stack(
                    [
                        f - 0.2,
                        f,
                        f,
                        np.full(40, style),
                        np.full(40, part),
                        np.full(40, style + 1),
                        f - 0.2,
                    ]
                )
            )
    dataset = np.concatenate(samples)
    W = fit(dataset)
    np.testing.assert_allclose(W, -0.2, atol=1e-5)
    baseline = paired(dataset)
    assert baseline["after"]["frame_st"] == 0
    assert baseline["before"]["quantiles_st"] > 0.8
    dataset[:, 6] = 123
    np.testing.assert_array_equal(fit(dataset), W)


def test_fully_covered_labels_and_calm_is_never_a_victory():
    intents = {v[2] for v in DELIVERY.values()}
    assert intents - INTENTS.keys() - BLEND.keys() == {"ровно"}
    profile = SimpleNamespace(controls=lambda _, x: x)
    for label in intents:
        state = {"intent": label, "delivery": "calm", "strength": 0.65, "tone": -0.5}
        kind, ctrl = interpretation("calm", 0.1, state)
        assert kind == "calm"
        adapted, code = blend(profile, kind, ctrl, state, 0.1, interpretation)
        assert np.max(abs(adapted)) <= 2
        if code is not None:
            assert code.shape == (6,) and np.isfinite(code).all()
            assert code[:3].sum() == 0 and code.sum() <= 3.00001


@pytest.mark.parametrize("bad", [[1], [-1] * 6, [1] * 6, [np.inf] * 6, [np.nan] * 6])
def test_mixed_acting_code_shape_and_limits(bad):
    v = SimpleNamespace(settings={"acting_code": bad}, acting=True)
    with pytest.raises(ValueError):
        Synth.controls(v, "calm")
    v.acting = False
    assert Synth.controls(v, "calm").shape == (1, 4)


def test_interpolated_style_retains_manual_tint_and_delivery():
    profile = SimpleNamespace(controls=lambda _, x: x)
    expr = {"intent": "с досадой", "delivery": "calm", "strength": 0.6, "tone": -0.3}
    values = []
    for tint in (0.0, 0.1):
        kind, ctrl = interpretation("neutral", tint, expr)
        v, code = blend(profile, kind, ctrl, expr, tint, interpretation)
        values.append(v)
        assert code[4] > 0 and code[5] > 0
        assert np.max(abs(v)) <= 2
    np.testing.assert_allclose(
        values[1] - values[0], np.array([0.115, 0.012, 0.008, 0]), atol=1e-6
    )
    v = SimpleNamespace(settings={}, acting=True)
    np.testing.assert_array_equal(
        Synth.controls(v, "serious")[0, 4:], delivery_code("serious")
    )


BASE = Path("runs/mel90-base")


@pytest.mark.skipif(
    not (BASE / "mel/flow.onnx").is_file(), reason="local cl15 exports required"
)
def test_real_stream_modes_unset_state_and_interrupt(tmp_path):
    for name in ("accent.bin", "mel"):
        (tmp_path / name).symlink_to(
            (BASE / name).resolve(), target_is_directory=name == "mel"
        )
    for name in ("voice_profile.npz", "voice_dialogue.npz", "voice_expression.npz"):
        shutil.copyfile(Path("models") / name, tmp_path / name)
    live = DesktopVoice(tmp_path, threads=1)
    before = DesktopVoice(tmp_path, threads=1, expressive=False)
    assert live.expression and not before.expression

    def wav(net, **opts):
        return np.concatenate(list(net.stream("Я тебя слышу.", seed=731, **opts)))

    state = {"intent": "с досадой", "delivery": "calm", "strength": 0.62, "tone": -0.52}
    assert not np.array_equal(
        wav(live, expression=state), wav(before, expression=state)
    )
    assert live.synth.settings["acting_code"] is not None
    assert live.synth.settings["automatic"] is live.expression
    for flags in (
        {},
        {"expression": state, "mode": "calm"},
        {"expression": {**state, "nuance": False}},
    ):
        np.testing.assert_allclose(wav(live, **flags), wav(before, **flags), atol=1)
        assert live.synth.settings["acting_code"] is None
        assert live.synth.settings["automatic"] is None
    stop = []
    stream = live.stream(
        "Нет, я хочу попробовать ещё раз.", expression=state, cancel=lambda: bool(stop)
    )
    assert len(next(stream)) > 0
    stop.append(True)
    assert not list(stream)
