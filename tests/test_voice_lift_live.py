"""Integrated question contour. No turn state, pitch-shifted WAVs or UI state."""

import hashlib
import json
from pathlib import Path
from threading import Event

import numpy as np
import pytest

from shira.mel import letters
from shira.mel_lift import WEIGHTS, adjust, anchor, contour, registers
from shira.mel_links import curve
from shira.mel_questions import segments
from shira.mel_sampler import DesktopVoice


def test_shipped_shape_and_reproducible_strict_head():
    result = json.loads(
        Path("reports/voice_lift_strict.json").read_text(encoding="utf-8")
    )
    assert result["clause_overlap"]["excluded"]
    assert WEIGHTS.shape == tuple(result["matrix_shape"]) == (64, 2)
    assert WEIGHTS.dtype == np.float32
    assert (
        hashlib.sha256(WEIGHTS.tobytes()).hexdigest() == result["matrices"]["balanced"]
    )


def test_cached_weighted_filter_reproduces_edge_padding():
    rng = np.random.default_rng(819)
    for n in (1, 11, 128, 431):
        for dtype in ("f", "d"):
            x = rng.normal(size=(n, 4)).astype(dtype)[:, 2]
            w = rng.random(n).astype("f")
            w[: 3 * n // 4] = 0
            for half in (3, 4, 5, 8, 9, 10, 13, 15, 16, 21, 29, 35):
                t = np.arange(-half, half + 1, dtype="f") / half
                kernel = (1 - t * t) ** 2
                z = np.convolve(np.pad(w, half, mode="edge"), kernel, "valid")
                y = np.convolve(np.pad(x * w, half, mode="edge"), kernel, "valid")
                np.testing.assert_array_equal(
                    curve(x, w, half), y / np.maximum(0.01, z)
                )


def case(text):
    _, h = letters(text)
    plain = text.replace("+", "")
    d = np.full(len(plain), 6)
    n = int(d.sum()) // 2
    q = np.zeros((n, 4), "f")
    q[:, 1:3] = 1
    q[-9:-6, 1:3] = -1
    return plain, h, d, q


def test_change_tapered_at_start_bounded_and_only_on_voiced_rows():
    plain, h, d, q = case("перейдём к сл+едующей зад+аче?")
    q[:, 0] = np.linspace(-1.0, 1.7, len(q))
    _, u, kind, geo = next(segments(plain, h, d, q))
    sl = q[u]
    clock = anchor(plain, h, d, u, sl)
    src = registers(sl)
    for style in ("playful", "surprised", "serious"):
        shift, level = contour(sl, kind, geo, clock, src, style)
        assert abs(shift).max() <= 2.861 and abs(level).max() <= 2.101
        assert shift.any() and level.any()
        assert not shift[:5].any() and not level[:5].any()
        assert not shift[sl[:, 1] < 0].any() and not level[sl[:, 1] < 0].any()


def test_short_fragment_or_protected_question_does_not_apply_spectrum():
    for text in ("а?", "куд+а мне постав+ить кр+есло?", "т+ы гот+ов."):
        p, h, d, q = case(text)

        class Fake:
            def estimate(self, _, data=q):
                return data.copy()

        c, y = object(), object()
        assert adjust("playful", p, h, d, c, y, Fake(), object()) == (c, y)
        assert adjust("calm", p, h, d, c, y, Fake(), object()) == (c, y)
        assert adjust("curious", p, h, d, c, y, Fake(), None) == (c, y)


def test_colour_setting_roles_explicit_stress_and_interruption(tmp_path):
    base = Path("runs/mel90-base")
    if not (base / "mel/flow.onnx").is_file():
        pytest.skip("local calibrated cl15 unavailable")
    try:
        for key in ("mel", "accent.bin"):
            (tmp_path / key).symlink_to(
                (base / key).resolve(), target_is_directory=key == "mel"
            )
        for item in Path("models").glob("voice_*.npz"):
            (tmp_path / item.name).symlink_to(item.resolve())
    except OSError:
        pytest.skip("could not link local cl15 profiles")
    voice = DesktopVoice(tmp_path, threads=1)
    assert voice.tint and voice.clusters and voice.boundaries and voice.lift
    voice.lift = False
    voice.fast_cpu = False

    def run(text, **kw):
        return np.concatenate(list(voice.stream(text, seed=402, **kw)))

    t = "Можешь посмотреть на этот рисунок?"
    opts = {"style": "playful"}
    normal = run(t, **opts)
    checks = (
        (t, {}),
        (t, {"style": "curious", "mode": "angry"}),
        (t, {"style": "playful", "mode": "elated"}),
        (t, {"style": "curious", "expression": {"nuance": False}}),
        (t, {"style": "playful", "expression": {"tint": False}}),
        (t, {"style": "playful", "prior_mark": ","}),
        ("Хочешь повтори́ть вопрос?", opts),
        ("Хочешь повтор+ить вопрос?", opts),
        ("Здесь будет новый поворот.", opts),
        ("Зачем тебе этот карандаш?", opts),
        ("Ах, это ты меня позвал?", {"style": "surprised"}),
    )
    before = [run(text, **args) for text, args in checks]
    voice.lift = True
    live = run(t, **opts)
    assert len(live) == len(normal) and not np.array_equal(live, normal)
    stop = Event()
    stream = voice.stream(t, seed=402, cancel=stop.is_set, **opts)
    first = next(stream)
    np.testing.assert_array_equal(first, live[: len(first)])
    stop.set()
    assert list(stream) == []
    for (txt, args), expected in zip(checks, before, strict=True):
        np.testing.assert_array_equal(expected, run(txt, **args))
    np.testing.assert_array_equal(run(t, **opts), live)
    voice.lift = False
    np.testing.assert_array_equal(run(t, **opts), normal)
