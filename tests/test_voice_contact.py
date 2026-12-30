"""Contact guards, cumulative noise layout and a real stream restart."""

from pathlib import Path

import numpy as np
import pytest

from bench.voice_anchors import cue_clock, cue_text
from bench.voice_pickup import attack
from shira.mel import letters
from shira.mel_contact import Contact, locate, pickup
from shira.mel_links import noise_order
from shira.mel_sampler import DesktopVoice
from shira.vocos import HOP


def cue(text):
    return locate(text.replace("+", ""), letters(text)[1])


def test_narrow_stressed_ending_or_final_station():
    for text in (
        "куп+ила под+арок.",
        "в+ижу ком+арик?",
        "ещё од+ин сух+арик.",
        "нуж+ен фон+арик!",
        "колл+екция м+арок.",
    ):
        assert cue(text) == Contact(tap=True)
    for text in (
        "тёплый к+оврик.",
        "п+омнишь дв+орик?",
        "ты н+осишь пар+ик.",
        "хорош+ий слов+арик.",
        "справа ог+арок.",
        "ты в+идел под+арок под стол+ом?",
        "на вокз+але игр+али.",
        "мой рюкз+ак.",
        "наш под+ар+ок.",
        "что за вокз+альная пл+ощадь?",
        "+я попр+обую.",
        "мой под+арок,",
        "на электр+ичке до автовокз+ала.",
    ):
        assert cue(text) is None
    assert cue("с вокз+ала.") == Contact(stop=4)
    assert cue("я пр+ибыла на вокз+ал.") == Contact(stop=15, attack=True)
    assert cue("я подар+ю под+арок!") == Contact(tap=True, attack=True)


def test_text_branch_replays_moderate_trial_and_never_utters_the_cue():
    class Encoder:
        calls = 0

        def run(self, _, io):
            self.calls += 1
            n = io["ids"].shape[1]
            return np.random.default_rng(311).normal(size=(1, n, 32)).astype("f"), None

    text = "теб+е пришёл под+арок."
    x = np.zeros((1, len(text.replace("+", "")), 32), "f")
    e = Encoder()
    p = cue(text)
    y = p.features(text, None, e, x)
    np.testing.assert_array_equal(y, cue_text(text, None, e, x, False))
    assert e.calls == 2 and y.shape == x.shape and np.isfinite(y).all()
    assert not x.any() and not y[:, :-7].any() and not y[:, -1].any()
    for rate in (1.09 / 1.2, 1.09, 1.09 / 0.82):
        d = np.full(x.shape[1], 8, dtype=int)
        np.testing.assert_array_equal(p.clock(d, rate), cue_clock(d, rate, False))
        assert (d == 8).all()
    d[-5:] = [4, 4, 3, 2, 4]
    d[0] += 2048 - d.sum()
    assert p.clock(d, 1.09) is d


def test_initial_clock_and_replay_never_reuse_noise_after_shortening():
    original = np.array([12, 8, 15, 9, 9, 6, 6, 8, 5, 6, 12, 8, 3])
    for rate in (1.09 / 1.2, 1.09, 1.09 / 0.82):
        changed = pickup(original, rate)
        assert changed[0] == round(11 * rate / 1.09)
        assert changed[1] == 1 and changed[2] >= 1
        total = original[:3].sum()
        earlier = changed[:3].sum()
        assert earlier < total and (total - earlier) % 2 == 0
        count, order = noise_order(original, changed)
        assert len(order) == len(np.unique(order))
        assert max(order) < 2 * count and min(order) >= 0
        np.testing.assert_array_equal(
            order[earlier : changed.sum()], np.arange(total, original.sum())
        )
    assert original[:3].tolist() == [12, 8, 15]
    for d in ((10, 2, 16), (7, 7, 16), (31, 2, 17), (13, 9, 5)):
        old = np.array(d)
        assert pickup(old, 1.09) is old


def test_opening_proxy_needs_a_real_valley_and_a_louder_second_attack():
    signs = np.ones(60, "f")
    signs[4:10] = 350
    signs[16:21] = 1100
    y = np.repeat(signs, HOP).astype("i2")
    assert attack(y, 20)["double"]
    y[10 * HOP : 16 * HOP] = 450
    assert not attack(y, 20)["double"]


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
    voice = DesktopVoice(base, threads=1, contacts=False)
    if not voice.clusters or not voice.boundaries:
        pytest.skip("requires calibrated cl15 profiles")
    voice.fast_cpu = False

    def render(t, **kw):
        return np.concatenate(list(voice.stream(t, **kw)))

    target = "Сегодня из другого города приехал первый подарок."
    checks = [
        ("Твой пода́рок.", {}),
        ("Это мне под+арок?", {}),
        (target, {"mode": "elated"}),
        (target, {"mode": "angry"}),
        ("У входа лежит маленький коврик.", {}),
        ("Я пришлю тебе подарок.", {}),
        ("Я писа́ла тебе письмо.", {}),
        ("Я жду на вокзале поезд.", {}),
    ]
    base_target = render(target)
    baseline = [render(t, **kw) for t, kw in checks]
    voice.contacts = True
    changed = render(target)
    assert not np.array_equal(base_target, changed)
    active = True
    stream = voice.stream(target, cancel=lambda: not active)
    first = next(stream)
    np.testing.assert_array_equal(first, changed[: len(first)])
    active = False
    assert list(stream) == []
    np.testing.assert_array_equal(render(target), changed)
    for (t, kw), ref in zip(checks, baseline, strict=True):
        np.testing.assert_array_equal(render(t, **kw), ref)
    voice.contacts = False
    np.testing.assert_array_equal(render(target), base_target)
