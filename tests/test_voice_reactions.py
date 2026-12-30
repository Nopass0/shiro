"""The trained opening adapter cannot splice a recording into mid-word PCM."""

from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
import pytest

from bench.voice_reactions_eval import GUARDS, PROMPTS, Trace, check_pair
from shira.mel_reactions import (
    FIELDS,
    KINDS,
    VERSION,
    Intro,
    Reactions,
    features,
    select,
    warp,
)
from shira.mel_sampler import DesktopVoice

SOURCE = "2" * 64
ASSETS = Path("models")
BASE = Path("runs/mel90-base")


def arrays():
    a = {k: np.zeros(s, "f") for k, s in FIELDS.items()}
    a["std"][:] = 1
    a["frames"] = np.full(len(KINDS), 44, "i4")
    return a


@pytest.mark.parametrize("kind,text", GUARDS)
def test_never_interpret_unrelated_text(kind, text):
    assert select(text, kind) is None


def test_only_explicit_compatible_openings():
    got = [select(head + text, style) for style, head, text in PROMPTS]
    assert set(got) == set(KINDS) and all(got.count(k) == 3 for k in KINDS)
    assert select(" Хи‑хи, привет!", "playful") == "giggle"
    assert select("ХА ХА, привет!", "joy") == "laugh"
    assert select("Хи-хи, приве\u0301т!", "playful") is None
    assert select("Ой, погоди.", "annoyed") is None
    assert select("Угу, да.", "focused") is None
    assert select("В начале. Хм, любопытно.", "curious") is None


def test_prefix_loader_and_alignment(tmp_path):
    path = tmp_path / "voice_reactions.npz"
    assert Reactions.load(path, SOURCE) is None
    info = {"version": VERSION, "source": SOURCE, "kinds": KINDS}
    np.savez(path, **info, **arrays())
    q = Reactions.load(path, SOURCE)
    assert q.source == SOURCE
    assert Reactions.load(path, "7" * 64) is None
    for k, v in (("source", "0" * 64), ("version", "old"), ("kinds", KINDS[::-1])):
        np.savez(path, **{**info, k: v}, **arrays())
        assert Reactions.load(path, SOURCE) is None


@pytest.mark.parametrize(
    "key,value",
    [
        ("std", np.zeros(100, "f")),
        ("means", np.zeros((1, 100), "f")),
        ("frames", np.zeros(len(KINDS), "i8")),
        ("frames", np.full(len(KINDS), 512, "i4")),
        ("frames", np.full(len(KINDS), 33.5, "f")),
        ("hidden_bias", np.full(FIELDS["hidden_bias"], np.nan, "f")),
        ("head_weight", np.full(FIELDS["head_weight"], np.inf, "f")),
        ("head_weight", np.full(FIELDS["head_weight"], -0.3, "f8")),
    ],
)
def test_model_fields_validated(key, value):
    with pytest.raises(ValueError):
        Reactions(SOURCE, {**arrays(), key: value})


def test_decoder_clock_and_warp_bounds():
    t = np.linspace(0.0, 1.0, 47)
    x = features(1, t)
    assert x.shape == (47, len(KINDS) + 25)
    assert np.all(x[:, 1] == 1) and np.all(x[:, : len(KINDS)].sum(1) == 1)
    assert np.all(np.abs(x) <= 1.0)
    y = np.random.default_rng(15).uniform(-6.0, 2.0, (47, 100)).astype("f")
    np.testing.assert_array_equal(warp(y, 0.0), y)
    for d in (-0.075, 0.075):
        z = warp(y, d)
        assert z.min() >= y.min() - 1e-6 and z.max() <= y.max() + 1e-6
        np.testing.assert_array_equal(z[:, -10:], y[:, -10:])
    q = Reactions(SOURCE, arrays())
    assert np.isfinite(q.decode(0, len(t))).all()


def test_intro_length_and_attack_independent_of_chunks():
    i = Intro(20, np.zeros((24, 100), "f"), 52)
    assert i.speech_boundary == 24
    spoken = Intro(2, np.zeros((9, 100), "f"), 12, 31)
    assert spoken.speech_boundary == 38
    assert i.shift == 4
    x = np.full((90, 100), -2, "f")
    y = x.copy()
    i.soften(x, 20)
    for k in range(0, len(y), 7):
        i.soften(y[k : k + 7], 20 + k)
    np.testing.assert_array_equal(x, y)
    assert np.all(x[:32] < -2) and np.all(x[32:] == -2)


def test_plan_requires_following_voicing_and_respects_word():
    t = "хм, погоди."
    spans = np.full(len(t), 6, "i8")
    n = int(spans.sum())
    prior = np.full((1, n // 2, 200), 0.5, "f")
    q = np.zeros((n // 2, 4), "f")
    model = Reactions(SOURCE, arrays())
    assert model.plan("thought", t, spans, q, prior, 1.09) is None
    q[:, 1:3] = 1
    a = model.plan("thought", t, spans, q, prior, 1.09)
    b = model.plan("thought", t, spans, q, prior, 1.25)
    assert a is not None and b is not None
    assert 0 < a.cut <= spans[:4].sum()
    assert a.mel.shape[1] == 100 and 0 < len(a.mel) < len(b.mel)
    assert model.plan("thought", "да. " + t[4:], spans, q, prior, 1.09) is None
    assert model.plan("thought", t, np.ones_like(spans), q, prior, 1.09) is None


@pytest.mark.skipif(
    not (BASE / "mel/flow.onnx").is_file()
    or not (ASSETS / "voice_reactions.npz").is_file(),
    reason="matching cl15 inference graphs and optional reaction profile required",
)
def test_live_alignment_shorter_longer_cancel_and_explicit_override(tmp_path):
    for name in ("accent.bin", "mel"):
        (tmp_path / name).symlink_to(
            (BASE / name).resolve(), target_is_directory=name == "mel"
        )
    for name in ("voice_profile.npz", "voice_dialogue.npz", "voice_reactions.npz"):
        shutil.copyfile(ASSETS / name, tmp_path / name)
    v = DesktopVoice(tmp_path, threads=1)
    v.fast_cpu = True
    trace = Trace(v.synth)
    assert v.reactions
    assert DesktopVoice(tmp_path, threads=1, reactions=False).reactions is None
    shifts = []
    for text, mode in (
        ("Хи-хи, давай оставим это между нами?", "playful"),
        ("Угу, я тебя поняла. Давай продолжим.", "calm"),
    ):
        trace.intro = None
        raw = np.concatenate(
            list(v.stream(text, mode=mode, expression={"reactions": False}))
        )
        assert not trace.intro
        v.startup = 0
        active = np.concatenate(list(v.stream(text, mode=mode)))
        intro = trace.intro
        shifts.append(intro.shift)
        check_pair(raw.astype("f") / 32768, active.astype("f") / 32768, intro)
        trace.intro = None
        v.startup = 1.0
        slow = np.concatenate(list(v.stream(text, mode=mode)))
        assert len(slow) == len(active)
        assert np.max(np.abs(active.astype("i4") - slow)) <= 2
        assert np.max(np.abs(slow)) < 32000
    assert min(shifts) < 0 < max(shifts)
    trace.intro = None
    stopped = False
    gen = v.stream(
        "Ха-ха, попробуй поймать меня!", mode="playful", cancel=lambda: stopped
    )
    assert len(next(gen)) > 0 and trace.intro is not None
    stopped = True
    assert list(gen) == []
    trace.intro = None
    assert (
        list(v.stream("Ах! Я очень удивлена.", mode="calm", cancel=lambda: True)) == []
    )
    assert not trace.intro
    trace.intro = None
    list(
        v.stream(
            "Хм, вот это новость. " + ("Я проверю таблицу. " * 9) + "Хм, тут разница.",
            mode="curious",
        )
    )
    assert trace.intro is not None
    (tmp_path / "voice_profile.npz").unlink()
    assert DesktopVoice(tmp_path, threads=1).reactions is None
