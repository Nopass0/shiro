from pathlib import Path

import numpy as np
import pytest

from bench.voice_endings import signature
from bench.voice_req_board import SIGNATURE, board
from bench.voice_req_eval import transition
from shira.mel_emphasis import SOURCE
from shira.mel_request import choose, first, middle, output
from shira.mel_sampler import DesktopVoice
from shira.vocos import HOP


class Prior:
    source = SOURCE

    def logit(self, gap):
        return -3.0


def test_selects_initial_verb_without_crossing_punctuation():
    for text in (
        "можешь прочитать рассказ?",
        "будешь играть?",
        "сможешь показать ещё раз?",
        "умеешь летать?",
        "хочешь пройтись?",
        "хочешь встретиться завтра?",
    ):
        found = first(text)
        if text == "будешь играть?":
            # Preserve a following vowel, which may begin earlier than its label.
            assert found is None
        else:
            assert found is not None
            assert found.offset == len(text.split()[0])
    for t in (
        "ты можешь прочитать рассказ?",
        "будешь чай?",
        "хочешь, проверим?",
        "можешь письмо показать?",
        "будешь, правда, читать?",
        "хочешь и ты?",
        "а ты умеешь летать?",
        "позже сможешь прийти?",
        "хочешь. покажу.",
    ):
        assert first(t) is None


def test_preserve_fricatives_and_at_least_two_frames_each_side():
    x = np.full(80, -32.0)
    x[12:22] = -40
    x[26:29] = -45
    assert middle(x, 9, 30, 6) == (15, 19)
    assert middle(x, 9, 30, 4) == (14, 20)
    x[17] = -23
    assert middle(x, 9, 30, 4) is None
    assert middle(x, 11, 19, 6) is None
    assert output(40, None) is None
    assert output(40, (14, 20)).tolist() == [*range(14), *range(20, 40)]
    with pytest.raises(ValueError):
        output(40, (0, 3))


def test_clock_evidence_and_utterance_guards():
    t = "можешь посмотреть на картинку?"
    d = np.full(len(t), 5)
    gap = t.index(" ")
    d[gap] = 12
    if d.sum() % 2:
        d[-1] += 1
    p = np.zeros((1, int(d.sum()) // 2, 200), "f")
    begin = d[:gap].sum()
    x = p.reshape(-1, 100)
    x[begin + 1 : begin + 11] = -3
    net = Prior()
    assert choose(t, d, p, net, 1.09, 4) == (begin + 3, begin + 9)
    assert choose(t, d, p, net, 1.09, 6) == (begin + 4, begin + 8)
    assert choose(t, d, p, net, 1.09, 999) is None
    assert choose(t, d, p, net, 1.8, 4) is None
    assert choose(t, d, p, None, 1.09, 4) is None
    net.source = "unknown"
    assert choose(t, d, p, net, 1.09, 4) is None
    net.source = SOURCE
    net.logit = lambda _: -0.4
    assert choose(t, d, p, net, 1.09, 4) is None


def test_observation_is_pcm_not_prior():
    x = np.full((36, HOP), 4000, np.int16)
    x[9:16] = 0
    a = transition(x.ravel(), [(8, 20, None)])
    assert a["blank"] == 12 and a["removed"] == 0
    assert np.isclose(a["deepest_ms"], 7 * HOP / 24)
    b = transition(np.delete(x, slice(10, 14), 0).ravel(), [(8, 20, (10, 14))])
    assert b["blank"] == 8 and b["removed"] == 4
    assert np.isclose(b["deepest_ms"], 3 * HOP / 24)
    assert transition(x.ravel(), []) is None


def test_reserved_modal_requests_unique():
    rows = list(board())
    assert len(rows) == len({t for _, _, t, _ in rows}) == 96
    assert signature(rows) == SIGNATURE
    for k, _, text, _ in rows:
        if k == "other" and "\u0301" not in text:
            assert first(text.lower()) is None


def test_abort_restarts_cleanly_on_integrated_cl15(tmp_path):
    base = Path("runs/mel90-base")
    if not (base / "mel/flow.onnx").is_file():
        pytest.skip("requires local cl15")
    if not (base / "voice_boundaries.npz").is_file():
        try:
            for name in ("mel", "accent.bin"):
                (tmp_path / name).symlink_to(
                    (base / name).resolve(), target_is_directory=name == "mel"
                )
            for f in Path("models").glob("voice_*.npz"):
                (tmp_path / f.name).symlink_to(f.resolve())
        except OSError:
            pytest.skip("could not link local cl15 profiles")
        base = tmp_path
    voice = DesktopVoice(base, threads=1, request_joins=False)
    if not voice.clusters or not voice.boundaries or not voice.tint:
        pytest.skip("requires calibrated cl15 profiles")
    voice.fast_cpu = False

    def render(t, **kw):
        return np.concatenate(list(voice.stream(t, **kw)))

    _, style, target, rate = next(board())
    cfg = {"style": style, "rate": rate}
    checks = [
        (target.replace("можешь", "мо́жешь").replace("Можешь", "Мо́жешь"), cfg),
        (target, {**cfg, "mode": "elated"}),
        (target, {**cfg, "mode": "angry"}),
        (target, {**cfg, "expression": {"tint": False}}),
        ("Можешь, пожалуйста, проверить?", cfg),
        ("Хочешь вечером прогуляться?", cfg),
    ]
    ref = render(target, **cfg)
    baseline = [render(t, **kw) for t, kw in checks]
    voice.request_joins = True
    changed = render(target, **cfg)
    assert 2 * HOP <= len(ref) - len(changed) <= 7 * HOP
    active = True
    stream = voice.stream(target, **cfg, cancel=lambda: not active)
    first = next(stream)
    np.testing.assert_array_equal(first, changed[: len(first)])
    active = False
    assert list(stream) == []
    np.testing.assert_array_equal(render(target, **cfg), changed)
    for (t, kw), prior in zip(checks, baseline, strict=True):
        np.testing.assert_array_equal(render(t, **kw), prior)
    voice.request_joins = False
    np.testing.assert_array_equal(render(target, **cfg), ref)
