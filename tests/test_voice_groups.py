"""Envelope fit, CTC alignment, cue isolation and streaming continuity."""

from itertools import product
from pathlib import Path

import numpy as np
import pytest

from bench.voice_groups import alternatives, ctc, gap_pcm, interval
from bench.voice_groups_fit import train
from shira.mel import letters
from shira.mel_groups import (
    BAND_KNOTS,
    COEFFICIENTS,
    ROW_KNOTS,
    Cue,
    basis,
    encode,
    locate,
    timing,
    vowel,
)
from shira.mel_sampler import DesktopVoice
from shira.vocos import HOP


def cues(text):
    _, hints = letters(text)
    return tuple(locate(text.replace("+", ""), hints))


def test_small_contrast_fit_only_uses_train_rows():
    rng = np.random.default_rng(149132)
    x = np.column_stack((np.ones(120), np.tile([-1, 1], 60), rng.normal(size=(120, 7))))
    truth = rng.normal(size=COEFFICIENTS.shape)
    field = basis(ROW_KNOTS, 21) @ truth @ basis(BAND_KNOTS, 100).T
    y = x[:, 1, None, None] * field + 0.2
    keep = np.arange(len(x)) < 94
    y[~keep] = np.nan
    np.testing.assert_allclose(train(x, y, keep, 0), truth, atol=1e-10)
    assert COEFFICIENTS.shape == (5, 13)


@pytest.mark.parametrize(
    "text",
    [
        "пр+ишлое.",
        "пришл+а дом+ой.",
        "всё, я в+ыиграла!",
        "я в+ыигр+аю.",
        "в+ыигра+ю.",
        "он+а игр+ает.",
        "я проигр+аю.",
        "наст+оящие истор+ии.",
        "насто+ящее вр+емя.",
        "общее.",
        "вперед+и сто+ит дом.",
        "сл+ева от стол+а.",
        "сл+ева два окн+а.",
    ],
)
def test_unrelated_or_already_contrasted_spelling(text):
    assert cues(text) == ()


@pytest.mark.parametrize(
    ("text", "kind"),
    [
        ("пришл+ю сп+исок.", "send"),
        ("перешл+ю докум+ент.", "send"),
        ("з+автра в+ышлю отв+ет.", "send"),
        ("в+ыиграю +эту п+артию!", "win"),
        ("насто+ящее +имя.", "singular"),
        ("сл+ева выс+окая стен+а.", "lead"),
    ],
)
def test_positions_in_plain_text(text, kind):
    (group,) = cues(text)
    assert group.kind == kind
    plain = text.replace("+", "")
    assert (
        plain[group.left : group.right]
        == {"send": "шлю", "win": "играю", "singular": "щее", "lead": " "}[kind]
    )


def test_single_alternate_encoding_preserves_all_untouched_frames():
    text = "в+ышлю отв+ет, в+ыиграю и пришл+ю фотогр+афию."
    before = np.zeros((1, len(text.replace("+", "")), 4), "f")
    calls = []

    class Encoder:
        def run(self, destination, feed):
            calls.append(feed)
            return np.ones_like(before), np.zeros(before.shape[:2], "f")

    after = encode(text, cues(text), np.zeros(3), Encoder(), before)
    assert len(calls) == 1
    ids, _ = letters("в+ыбл+ю отв+ет, в+ыигр+аю и прибл+ю фотогр+афию.")
    np.testing.assert_array_equal(calls[0]["ids"][0], ids)
    assert np.all(before == 0)
    expected = np.zeros_like(after)
    for kind in cues(text):
        gains = [0.72, 0.47] if kind.kind == "send" else [0.10, 0.34, 0.81, 0.48]
        expected[:, kind.right - len(gains) : kind.right] = np.array(gains)[
            None, :, None
        ]
    np.testing.assert_array_equal(after, expected)
    assert encode("д+альше.", (), None, None, before) is before


def test_boundary_and_color_are_local():
    text = "вперед+и насто+ящее испыт+ание!"
    plain = text.replace("+", "")
    selected = cues(text)
    assert selected == (Cue(14, 17, "singular"), Cue(7, 8, "lead"))
    old = np.full(len(plain), 5, np.int32)
    old[7] = old[17] = 0
    old[13] = 18
    new = timing(plain, selected, old, 1.09)
    assert new[7] == 8 and new[17] == 3
    assert new[13:17].tolist() == [14, 10, 7, 6]
    assert old[7] == 0 and old[13] == 18 and old[17] == 0
    prior = np.random.default_rng(567).normal(size=(1, new.sum(), 100)).astype("f")
    out = vowel(plain, selected, new, prior)
    lo, hi = new[:14].sum(), new[:17].sum()
    np.testing.assert_array_equal(prior[:, :lo], out[:, :lo])
    np.testing.assert_array_equal(prior[:, hi:], out[:, hi:])
    assert np.isfinite(out).all()
    assert 0.005 < np.max(np.abs(out - prior)) < 0.65
    new[7] = 10
    assert timing(plain, selected, new, 1.09)[7] == 10
    new[16] = 0
    assert vowel(plain, selected, new, prior) is prior


def test_ctc_path_probability_includes_blank_before_repeated_letter():
    p = np.array([[0.25, 0.75], [0.65, 0.35], [0.95, 0.05], [0.30, 0.70]])
    for ref in ([], [0], [0, 0]):
        probability = 0.0
        for v in product([0, 1], repeat=len(p)):
            labels = [c for i, c in enumerate(v) if c != 1 and (not i or c != v[i - 1])]
            if labels == ref:
                probability += np.prod(p[np.arange(len(v)), v])
        assert np.exp(ctc(np.log(p), ref, 1)) == pytest.approx(probability)
    assert ctc(np.log(p[:2]), [0, 0], 1) == -np.inf
    assert "я пришю" in alternatives("send", "я пришлю")
    assert "я выигрю" in alternatives("play", "я выиграю")
    assert not alternatives("play", "я проиграю")
    assert not alternatives("singular", "настоящие истории")
    assert "настоящие имя" in alternatives("singular", "настоящее имя")


def test_aligned_energy_and_interval():
    y = np.full(80 * HOP, 2000, "i2")
    y[28 * HOP : 35 * HOP] = 0
    row = gap_pcm(y, 31)
    assert row["deepest_ms"] == pytest.approx(7 * HOP / 24)
    assert row["midpoint_db"] < -60
    assert gap_pcm(y, 55)["deepest_ms"] == 0
    assert interval([1, 2, 3], [2, 3, 4]) == [2, 3, 1, 1, 1]


def test_local_stream_real_coordinates_and_restart(tmp_path):
    base = Path("runs/mel90-base")
    if not (base / "mel/flow.onnx").is_file():
        pytest.skip("needs local cl15 graphs")
    if not (base / "voice_boundaries.npz").is_file():
        try:
            for name in ("mel", "accent.bin"):
                (tmp_path / name).symlink_to(
                    (base / name).resolve(), target_is_directory=name == "mel"
                )
            for f in Path("models").glob("voice_*.npz"):
                (tmp_path / f.name).symlink_to(f.resolve())
        except OSError:
            pytest.skip("cannot link optional local graphs")
        base = tmp_path
    v = DesktopVoice(
        base, threads=1, cadence=False, groups=False, pacing=False, final_clock=False
    )
    if not v.clusters or not v.boundaries:
        pytest.skip("local cl15 profiles unavailable")
    v.fast_cpu = False
    target = "Вечером пришлю тебе короткое уведомление."
    guards = [
        ("Ой, сейчас пришлю ответ.", {"style": "calm"}),
        ("Пришлю́ список перед самым отъездом.", {}),
        ("Это настоящие испытания!", {}),
        ("Слева от меня лежит тетрадь.", {}),
        (target, {"mode": "elated"}),
    ]

    def run(text, **kw):
        return np.concatenate(list(v.stream(text, **kw)))

    refs = [run(t, **kw) for t, kw in guards]
    original = run(target)
    v.groups = True
    changed = run(target)
    assert not np.array_equal(original, changed)
    assert np.max(np.abs(changed.astype("i4"))) < 32767
    for (t, kw), ref in zip(guards, refs, strict=True):
        np.testing.assert_array_equal(run(t, **kw), ref)
    active = True
    stream = v.stream(target, cancel=lambda: not active)
    block = next(stream)
    np.testing.assert_array_equal(changed[: len(block)], block)
    active = False
    assert list(stream) == []
    np.testing.assert_array_equal(run(target), changed)
    v.groups = False
    np.testing.assert_array_equal(run(target), original)
