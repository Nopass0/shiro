"""Phase alignment and conservative clock tests for Russian clusters."""

from pathlib import Path

import numpy as np
import pytest

from shira.mel import letters
from shira.mel_groups import locate, timing
from shira.mel_links import noise_order
from shira.mel_sampler import DesktopVoice


@pytest.mark.parametrize("rate", [0.70, 0.89, 1.0, 1.09, 1.3, 1.6])
@pytest.mark.parametrize(
    "text",
    [
        "перешл+ю всю почт+у.",
        "в+ышлю одн+у к+опию.",
        "шл+ю прив+ет теб+е.",
        "я в+ыиграю +эту г+онку!",
        "в+ыиграю п+артию и в+ышлю фотогр+афию.",
    ],
)
def test_changed_letter_count_preserves_suffix_phase(text, rate):
    plain = text.replace("+", "")
    _, hint = letters(text)
    cues = tuple(locate(plain, hint))
    assert cues
    rng = np.random.default_rng(7309)
    for _ in range(32):
        d = rng.integers(2, 18, len(plain))
        old = d.copy()
        changed = timing(plain, cues, d, rate, aligned=True)
        np.testing.assert_array_equal(old, d)
        assert changed.min() >= 2
        keep = np.ones(len(d), bool)
        for a, b, kind in cues:
            assert kind in ("win", "send")
            keep[b - 3 : b] = False
            assert (changed[:b].sum() - old[:b].sum()) % 2 == 0
        np.testing.assert_array_equal(old[keep], changed[keep])
        plan = noise_order(old, changed)
        if np.array_equal(old, changed):
            assert plan is None
            continue
        _, order = plan
        assert len(set(order)) == len(order)
        last = max(x.right for x in cues)
        np.testing.assert_array_equal(
            order[changed[:last].sum() : changed.sum()],
            np.arange(old[:last].sum(), old.sum()),
        )


def test_aligned_word_keeps_neighbour_clocks():
    plain = "пришлю ответ."
    _, h = letters("пришл+ю отв+ет.")
    cues = tuple(locate(plain, h))
    d = np.array([4, 6, 7, 8, 7, 9, 5, 6, 9, 8, 7, 8, 9])
    new = timing(plain, cues, d, 1.09, aligned=True)
    np.testing.assert_array_equal(d, new)
    d[4] = 3
    fixed = timing(plain, cues, d, 1.09, aligned=True)
    assert fixed[4] == 7
    assert np.all(fixed[6:] == d[6:])


def test_reject_unsupported_mode_before_use():
    base = Path("runs/mel90-base")
    if not (base / "mel/flow.onnx").is_file():
        pytest.skip("local cl15 graph unavailable")
    with pytest.raises(ValueError, match="group control"):
        DesktopVoice(base, threads=1, groups="not-a-mode")


def test_default_narrow_scope_handles_only_two_controls():
    text = "вперед+и мн+ого. в+ыиграю, пришл+ю, насто+ящее иск+усство."
    plain = text.replace("+", "")
    _, hints = letters(text)
    assert [c.kind for c in locate(plain, hints, narrow=True)] == ["send", "singular"]
    assert "win" in {c.kind for c in locate(plain, hints)}
    text = "вперед+и больш+ая сцен+а."
    _, hints = letters(text)
    assert not list(locate(text.replace("+", ""), hints, narrow=True))


def test_phase_ci_samples_complete_utterances_not_shifts():
    from bench.voice_sync_offsets import contrast

    x = np.zeros((7, 2, 8, 2))
    x[:, 0, :, 0] = 2
    x[:, 1, :, 0] = 1
    x[:, 0, :, 1] = -0.25
    x[:, 1, :, 1] = 0.75
    out = contrast(x)
    assert out["errors"]["means"] == [14, 7]
    assert out["errors"]["delta_ci95"] == [-7, -7]
    assert out["margin"]["means"] == [-0.25, 0.75]
    assert out["losses"]["means"] == [7, 0]
    with pytest.raises(ValueError):
        contrast(x[:, :, :7])
