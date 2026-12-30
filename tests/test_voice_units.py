"""Open-syllable terminal cardinals in cl15."""

import numpy as np
import pytest

from bench.voice_clock import BASE
from bench.voice_units import panel
from shira import mel_numbers as mn
from shira.mel import letters


@pytest.mark.parametrize(
    "text",
    (
        "тр+идцать три.",
        "п+ятьдесят два!",
        "получ+ается пятьдес+ят три?",
        "покаж+и тр+идцать три ф+айла.",
        "получ+ается тр+идцать девять.",
        "отв+ет с+орок две.",
        "в+идно с+орок два,",
        "через тр+идцать два, ещё с+орок два.",
        "получ+ается два.",
        "перв+ый. отв+ет тр+идцать два.",
        "получ+ается тр+идцать тр+и",
        "вот тр+идцать-дв+а.",
    ),
)
def test_restrict_new_rule_to_single_short_terminal_group(text):
    assert mn.vowels(text) is None


@pytest.mark.parametrize(
    "ten",
    ("дв+адцать", "тр+идцать", "с+орок", "пятьдес+ят", "в+осемьдесят", "девян+осто"),
)
@pytest.mark.parametrize("unit", ("два.", "три!", "тр+и."))
@pytest.mark.parametrize("rate", (0.91, 1.09, 1.325))
def test_meter_and_vowel_feature_are_local(ten, unit, rate):
    t = f"здесь нап+исано {ten} {unit}"
    group = mn.vowels(t)
    assert group.open_syllable
    plain = t.replace("+", "")
    a, b, c, onset = group
    assert not onset
    assert plain[a:b] == ten.replace("+", "")
    assert plain[b + 1 : c] == unit.replace("+", "")[:-1]
    spans = np.full(len(plain), 18, dtype="i4")
    adjusted = mn.timing(plain, spans, rate, group)
    np.testing.assert_array_equal(spans, np.full_like(spans, 18))
    np.testing.assert_array_equal(adjusted[: a - 1], spans[: a - 1])
    assert (adjusted > 0).all()
    assert adjusted[-2] > adjusted[-3] >= 4
    assert adjusted[-5] <= 3
    assert adjusted.dtype == spans.dtype
    controls = np.ones((1, 4), "f")

    class Encoder:
        def run(self, _, batch):
            assert batch["style"] is controls
            ids = batch["ids"]
            return np.ones((*ids.shape, 7), "f"), np.zeros_like(ids)

    x = np.zeros((1, len(letters(t)[0]), 7), "f")
    y = mn.encode(t, group, controls, Encoder(), x)
    assert y.shape == x.shape and y.dtype == x.dtype
    assert not x.any() and not y[:, :-4].any()
    assert (0 < y[:, -4:]).all() and (y[:, -4:] < 1).all()
    assert y[0, -1, 0] > y[0, -4, 0]


def test_transfer_distribution_is_disjoint_and_balanced():
    sets = [panel(g) for g in ("calibration", "selection", "transfer")]
    assert len({t for group in sets for t, _ in group.values()}) == 80
    for g in sets[1:]:
        assert {t[-3:-1] for t, _ in g.values()} == {
            str(10 * d + u) for d in range(2, 10) for u in (2, 3)
        }
        assert len({o["style"] for _, o in g.values()}) == 8
    assert len({o["rate"] for _, o in sets[2].values()}) == 4


@pytest.mark.skipif(
    not (BASE / "mel/flow.onnx").is_file(), reason="needs local cl15 runtime"
)
def test_full_vowel_stops_at_explicit_marks_or_other_profiles():
    from pathlib import Path

    from bench.voice_emphasis import active
    from shira.mel_clusters import Clusters

    modes = Path("models")
    voice = active(BASE, modes)
    voice.clusters = Clusters.load(modes / "voice_clusters.npz", voice.identity)
    voice.fast_cpu = False

    def onset(text, numbers, **kwargs):
        voice.numbers = numbers
        blocks = voice.stream(text, **kwargs)
        try:
            return next(blocks)
        finally:
            blocks.close()

    for text, options in (
        ("Сейчас 33?", {}),
        ("Сейчас 33.", {"mode": "angry"}),
        ("Сейчас тр+идцать три.", {}),
        ("Сейчас тридцать три́.", {}),
        ("Код 32.", {}),
        ("Осталось 32 часа.", {}),
        ("Нам всего 32 года.", {}),
        ("Сорок три!", {}),
    ):
        np.testing.assert_array_equal(
            onset(text, True, **options), onset(text, False, **options)
        )
    voice.clusters = None
    np.testing.assert_array_equal(onset("Сейчас 33.", True), onset("Сейчас 33.", False))
