"""No reference audio or held-out gradients can leak into spectral rendering."""

from pathlib import Path
from threading import Event
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.ndimage import gaussian_filter1d

from bench.voice_resonance import experiment as compare
from bench.voice_tint import experiment
from bench.voice_tint_fit import fit, train
from shira.mel import letters
from shira.mel_emphasis import SOURCE
from shira.mel_sampler import DesktopVoice
from shira.mel_tint import NODES, PAINT, VERSION, Resonance, Tint, design


def fake_model():
    rng = np.random.default_rng(225821)
    return Tint(SOURCE, rng.normal(0, 0.38, (74, len(NODES))).astype("f"))


def test_target_and_acoustic_transfer_have_disjoint_partitions():
    rng = np.random.default_rng(852)
    n = 108
    u = rng.normal(size=(n, 12))
    r = rng.normal(size=(n, 18))
    selected = np.arange(n) % 3 == 0
    weight = rng.random(n)
    before = train(u, r, selected, weight, 30)
    r[~selected] += 120
    u[~selected] *= -10
    weight[~selected] = 1e9
    np.testing.assert_array_equal(train(u, r, selected, weight, 30), before)
    with pytest.raises(ValueError):
        train(u, r, selected, weight, 0)
    data = {
        "item": np.arange(n) // 2,
        "part": (np.arange(n) % 2).astype("i"),
        "gen": np.zeros((n, 100), "f"),
        "real": np.zeros((n, 100), "f"),
        "q": np.zeros((n, 4), "f"),
        "meta": np.zeros((n, 4), "i"),
        "class_id": np.asarray(list("ия" + "о" * (n - 2))),
    }
    with pytest.raises(ValueError, match="cross-split"):
        fit(data)


def test_load_tint_requires_both_source_and_version(tmp_path):
    path = tmp_path / "weights.npz"
    assert Tint.load(path, SOURCE) is None
    w = fake_model().weights
    np.savez(path, weights=w, source=SOURCE, version=VERSION)
    assert Tint.load(path, "incorrect") is None
    np.testing.assert_array_equal(Tint.load(path, SOURCE).weights, w)
    np.savez(path, weights=w, source=SOURCE, version="incorrect")
    assert Tint.load(path, SOURCE) is None
    for corrupted in [w[:-1], w.astype("d"), w + 20, np.full_like(w, np.nan)]:
        with pytest.raises(ValueError):
            Tint(SOURCE, corrupted)


@pytest.mark.parametrize("n", (1, 2, 25, 126, 600))
def test_runtime_interpolation_matches_training_convolution_and_bounds(n):
    rng = np.random.default_rng(n)
    tint = fake_model()
    h = rng.integers(0, 2, (n, 4)).astype("f")
    chars = rng.choice(list("голос, ехал южнее."), n)
    q = rng.normal(size=(n, 4)).astype("f")
    u = design(chars, h, q)
    assert u.shape == (n, 74) and u.dtype == np.float32
    expected = np.clip((u @ tint.weights) * 1.24, -2.8, 3.2) * np.clip(
        (q[:, 2:3] + 0.75) / 0.62, 0, 1
    )
    reference = gaussian_filter1d(expected, 1.45, axis=0, mode="nearest") @ PAINT.T
    got = tint.residual(chars, h, q, 1.24)
    np.testing.assert_allclose(got, reference, rtol=1e-6, atol=2e-7)
    assert got.dtype == np.float32 and got.shape == (n, 100)
    assert got.max() <= 3.20001 and got.min() >= -2.80001
    q[:, 2] = -1
    np.testing.assert_array_equal(tint.residual(chars, h, q, 1.24), 0)


def test_odd_clock_and_no_inplace_mutation():
    tint = fake_model()
    plain = "мне пора."
    _, hints = letters(plain)
    spans = np.ones(len(plain), dtype=int)
    n = (int(spans.sum()) + 1) // 2
    c = np.zeros((1, n, 256), "f")
    q = np.ones((n, 4), "f")
    p = np.zeros((1, n, 200), "f")
    dialogue = SimpleNamespace(estimate=lambda c: q)
    c1, p1 = tint.adjust("body", dialogue, plain, hints, spans, c, p)
    assert c1 is c and p1.shape == p.shape and p1.dtype == np.float32
    np.testing.assert_array_equal(p, 0)
    assert np.any(p1)
    _, bad = tint.adjust("body", dialogue, plain, hints[:-1], spans, c, p)
    assert bad is p
    _, bad = tint.adjust("body", dialogue, plain, hints, spans + 2, c, p)
    assert bad is p


@pytest.mark.parametrize("tag", ("steady", "joint"))
def test_speech_scope_and_voice_cancel(tmp_path, tag):
    src = Path("runs/mel90-base")
    if not (src / "mel/flow.onnx").is_file():
        pytest.skip("local calibrated cl15 unavailable")
    try:
        for name in ("mel", "accent.bin"):
            (tmp_path / name).symlink_to(
                (src / name).resolve(), target_is_directory=name == "mel"
            )
        for f in Path("models").glob("voice_*.npz"):
            (tmp_path / f.name).symlink_to(f.resolve())
    except OSError:
        pytest.skip("local profile links unavailable")
    v = DesktopVoice(
        tmp_path, threads=1, cadence=False, entry="narrow", groups="clear", tint=False
    )
    if not v.clusters:
        pytest.skip("local cl15 profiles unavailable")
    v.fast_cpu = False
    head = fake_model()
    scope = (
        experiment(head)
        if tag == "steady"
        else compare(Resonance(head.source, head.weights))
    )
    sample = "Мне нравится общаться с тобой по вечерам."

    def play(text, enabled=False, mode="auto"):
        v.cadence = "edges" if enabled else False
        with scope(v, tag):
            return np.concatenate(list(v.stream(text, mode=mode, seed=124)))

    plain = play(sample)
    altered = play(sample, True)
    assert len(plain) == len(altered) and not np.array_equal(plain, altered)
    for t, m in [
        (sample, "angry"),
        ("Что теперь будем делать?", "auto"),
        ("Пора́ идти домой.", "auto"),
    ]:
        np.testing.assert_array_equal(play(t, True, m), play(t, False, m))
    v.cadence = "edges"
    cancel = Event()
    with scope(v, tag):
        it = v.stream(sample, seed=124, cancel=cancel.is_set)
        first = next(it)
        np.testing.assert_array_equal(first, altered[: len(first)])
        cancel.set()
        assert list(it) == []
    np.testing.assert_array_equal(play(sample), plain)
    np.testing.assert_array_equal(play(sample, True), altered)


def test_source_fallback_is_not_shared_with_packaged_or_other_bases(tmp_path):
    from shira.mel_tint import profile_path

    base = tmp_path / ".local" / "models"
    path = Path("models/voice_tint.npz")
    local = base / path.name
    assert profile_path(base) == tmp_path / "models" / path.name
    assert profile_path(tmp_path / "base") == tmp_path / "base" / path.name
    assert profile_path(tmp_path / "other") == tmp_path / "other" / path.name
    base.mkdir(parents=True)
    local.write_bytes(path.read_bytes())
    assert profile_path(base) == local
    assert Resonance.load(profile_path(base), SOURCE) is not None
    assert Resonance.load(local, "another-checkpoint") is None


def test_shipped_profile_selection_cancellation_and_recovery(tmp_path):
    import shutil

    src = Path("runs/mel90-base")
    if not (src / "mel/flow.onnx").is_file():
        pytest.skip("local calibrated cl15 unavailable")
    base = tmp_path / ".local" / "models"
    base.mkdir(parents=True)
    try:
        for name in ("mel", "accent.bin"):
            (base / name).symlink_to(
                (src / name).resolve(), target_is_directory=name == "mel"
            )
    except OSError:
        pytest.skip("local voice links unavailable")
    for path in Path("models").glob("voice_*.npz"):
        target = tmp_path / "models" if path.name == "voice_tint.npz" else base
        target.mkdir(exist_ok=True)
        shutil.copyfile(path, target / path.name)
    enabled = DesktopVoice(base, threads=1)
    disabled = DesktopVoice(base, threads=1, tint=False)
    assert enabled.tint is not None and disabled.tint is None
    enabled.fast_cpu = disabled.fast_cpu = False

    def pcm(voice, text, **kwargs):
        return np.concatenate(list(voice.stream(text, seed=143, **kwargs)))

    t = "Сейчас посмотрю, когда начинается спектакль."
    original = pcm(disabled, t)
    expected = pcm(enabled, t)
    assert len(original) == len(expected) and not np.array_equal(original, expected)
    previous = {"tint": False}
    np.testing.assert_array_equal(pcm(enabled, t, expression=previous), original)
    assert previous == {"tint": False}
    np.testing.assert_array_equal(pcm(enabled, t), expected)
    for protected, mode in (
        ("Мне нра́вятся эти слова.", "auto"),
        ("На котором часу ты освободишься?", "auto"),
        (t, "angry"),
        (t, "elated"),
    ):
        np.testing.assert_array_equal(
            pcm(enabled, protected, mode=mode), pcm(disabled, protected, mode=mode)
        )
    stop = Event()
    stream = enabled.stream(t, cancel=stop.is_set, seed=143)
    first = next(stream)
    np.testing.assert_array_equal(first, expected[: len(first)])
    stop.set()
    assert list(stream) == []
    np.testing.assert_array_equal(pcm(enabled, t, expression=previous), original)
    np.testing.assert_array_equal(pcm(enabled, t), expected)
