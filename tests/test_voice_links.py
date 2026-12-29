"""cl15 long-turn continuation. Short and explicitly marked speech must opt out."""

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from bench.voice_clock import BASE
from bench.voice_emphasis import active
from bench.voice_links import CHALLENGE, TRANSFER, matching, paired
from shira import mel_links as ml
from shira.mel import letters
from shira.mel_boundaries import Boundaries
from shira.mel_clusters import Clusters
from shira.mel_emphasis import SOURCE

MODELS = Path("models")
PROFILE = Boundaries.load(MODELS / "voice_boundaries.npz", SOURCE)


def test_embedded_coefficient_shape_and_fit_reference():
    fit = json.loads(Path("reports/voice_links_fit.json").read_text())
    assert fit["source"] == SOURCE
    assert ml.WEIGHTS.shape == (2, 11, 2)
    np.testing.assert_array_equal(ml.WEIGHTS, np.asarray(fit["weights"], "f"))
    assert fit["outgoing"]["train"] > 1000 and fit["outgoing"]["held"] >= 100
    assert fit["incoming"]["train"] > 1000 and fit["incoming"]["held"] >= 100


def test_matching_counts_the_same_letters_and_rejects_an_extra_boundary():
    def cut(text, pitch):
        return {"text": text, "pitch_st": pitch, "level_db": -4.0, "gap": 80}

    a = {"a": {"parts": [cut("в+от прим+ер,", 2), cut("заметно?", 1)]}}
    b = {"a": {"parts": [cut("вот,", 4), cut("пр+имер,", -0.5), cut("заметно?", 1)]}}
    both = matching(a, b)
    assert both["pairs"] == 1 and both["only_linked"] == 1
    assert both["pitch_st"]["median_difference"] == -1.5
    assert both["gap"]["median_difference"] == 0
    assert len(TRANSFER) == 30
    assert not {t for _, t in CHALLENGE.values()} & {t for _, t in TRANSFER.values()}


def test_optional_punctuation_leaves_tokens_marks_and_authored_pauses_intact():
    text = (
        "как ты д+умаешь получится ли у нас собр+ать все ч+асти этого больш+ого "
        "п+азла без исходной фотогр+афии если сначала выбрать детали по цвету"
    )
    joined = ml.restore(text, PROFILE)
    assert joined.startswith("как ты д+умаешь, получится")
    assert joined.replace(",", "") == text
    assert ml.restore(joined, PROFILE) == joined
    authored = "как ты д+умаешь? получится ли у нас собр+ать все ч+асти"
    assert ml.restore(authored, PROFILE) == authored
    assert ml.restore("о чём ты?", PROFILE) == "о чём ты?"


def test_preposition_features_keep_timing_accent_and_nearby_tokens():
    class Encoder:
        def run(self, _, inputs):
            return (np.ones((*inputs["ids"].shape, 2), "f"), None)

    text = "я д+умаю о м+оре и о с+олнце."
    plain = text.replace("+", "")
    x = np.zeros((1, len(plain), 2), "f")
    spans = np.full(len(plain), 6, "i4")
    y = ml.encode(text, None, Encoder(), x)
    t = ml.clock(text, spans, 1.09, PROFILE)
    assert not np.any(x)
    assert t.dtype == spans.dtype
    for start in [plain.index("о м"), plain.index("о с")]:
        assert np.all(y[:, start] == np.float32(0.31))
        assert t[start] == 8
        assert t[start - 1] < 6
    assert np.all(y[0, :4] == 0)
    assert np.all(t > 0)
    assert ml.encode("когд+а +о м+оре", None, None, x) is x
    assert ml.encode("сл+ово м+оре", None, None, x) is x
    assert ml.encode("о м", None, Encoder(), x[:, :3]).shape == (1, 3, 2)


def test_timing_ignores_punctuation_and_preserves_short_spaces():
    text = "к+ак бы мне отв+етить, если он спр+осит?"
    plain = text.replace("+", "")
    spans = np.full(len(plain), 3, "i4")
    comma = plain.index(",")
    spans[comma : comma + 2] = 20
    np.testing.assert_array_equal(ml.clock(text, spans, 1.09, PROFILE), spans)
    message = "помоги мне найти необходимые документы"
    p = message.index(" необ")
    spans = np.full(len(message), 4, "i4")
    spans[p] = 18
    changed = ml.clock(message, spans, 1.09, SimpleNamespace(logit=lambda _: -10.0))
    assert 3 < changed[p] < 13 and spans[p] == 18
    np.testing.assert_array_equal(np.flatnonzero(changed != spans), [p])


def test_timing_of_hiatus_and_cluster_keeps_the_adjoining_vowel():
    text = "а оригин+алы в отд+ельную п+апку"
    s = text.replace("+", "")
    spans = np.asarray([0 if c == " " else 4 for c in s], dtype="i4")
    t = ml.clock(text, spans, 1.09, PROFILE)
    prep = s.index(" в ")
    assert t[1] >= 2
    assert t[prep] >= 2
    assert t[prep + 1] == spans[prep + 1]
    assert t[prep + 3] == 6
    spans[-1] = 2047 - int(spans[:-1].sum())
    assert ml.clock(text, spans, 1.09, PROFILE) is spans


def test_accent_tracking_stays_quiet_and_does_not_reset_a_question():
    text = "ты изв+естие об откр+ытии ув+идела вчер+а?"
    plain = text.replace("+", "")
    hints = letters(text)[1]
    spans = np.full(len(plain), 8, "i4")
    n = int(spans.sum()) // 2
    q = np.zeros((n, 4), "f")
    q[:, 2] = -2
    quiet = ml.continuation(q, plain, hints, spans, False, False)
    assert all(not np.any(a) for a in quiet)
    q[:, 1:3] = 0.8
    shift, level = ml.continuation(q, plain, hints, spans, False, False)
    assert np.max(shift) > 0.1
    assert np.max(level) > 0.05
    assert np.all(shift[-8:] == 0)
    model = SimpleNamespace(
        estimate=lambda _: q,
        response=np.zeros((36, 456), "f"),
    )
    cond = np.zeros((1, n, 256), "f")
    prior = np.zeros((1, n, 200), "f")
    y, z = ml.apply(
        model, plain, hints, spans, cond, prior, incoming=False, outgoing=False
    )
    assert y.dtype == z.dtype == np.float32
    np.testing.assert_array_equal(y, cond)
    assert z.shape == prior.shape and np.max(z) > 0
    assert np.max(prior) == 0


@pytest.mark.parametrize("n", [1, 8, 11, 38, 80, 350])
def test_contour_is_bounded_on_silence_short_spans_and_extreme_outputs(n):
    x = np.zeros((n, 4), "f")
    x[:, 2] = -2
    spans = np.full(3, 2 * n // 3, "i4")
    shift, level = ml.control(x, "та.", spans, incoming=True, outgoing=False)
    assert not np.any(shift) and not np.any(level)
    assert ml.features(x, True) is None and ml.features(x, False) is None
    rng = np.random.default_rng(n)
    x[:, 0] = rng.normal(0, 2, n)
    x[:, 1] = 0.72
    x[:, 2] = 0.9
    for inc, out in [(False, True), (True, True), (True, False)]:
        shift, level = ml.control(x, "та.", spans, incoming=inc, outgoing=out)
        assert np.all((-2.25 <= shift) & (shift <= 3.45))
        assert np.all((-2.4 <= level) & (level <= 6.2))
        assert shift.shape == (n,) and level.shape == (n,)
    question = ml.control(x, "ту?", spans, incoming=False, outgoing=False)
    assert all(np.all(a[-8:] == 0) for a in question)


def test_bootstrap_treats_offsets_and_words_as_paired_per_turn():
    a = {
        "x": {"words": 10, "errors": 1, "errors_220": 2},
        "y": {"words": 5, "errors": 1, "errors_220": 0},
    }
    b = {
        "y": {"words": 5, "errors": 0, "errors_220": 0},
        "x": {"words": 10, "errors": 2, "errors_220": 0},
    }
    result = paired(a, b)["wer_points"]
    assert result["value"] == pytest.approx(-100 / 15, abs=1e-5)
    assert result["interval_95"] == [-10.0, -5.0]
    with pytest.raises(ValueError):
        paired(a, {"x": b["x"]})


@pytest.mark.skipif(
    not (BASE / "mel/flow.onnx").is_file(), reason="needs local cl15 runtime"
)
def test_desktop_reset_after_links_and_conservative_fallbacks():
    v = active(BASE, MODELS)
    v.clusters = Clusters.load(MODELS / "voice_clusters.npz", v.identity)
    v.boundaries = PROFILE
    v.fast_cpu = False
    first = (
        "Сначала я хотела узнать, о какой картине ты говорил на прошлой неделе, "
        "а потом заметила в правом углу окна подпись незнакомого художника."
    )

    def first_frame(text, links, **kwargs):
        v.links = links
        gen = v.stream(text, seed=1, **kwargs)
        try:
            x = next(gen)
        finally:
            gen.close()
        return x, v.synth.settings.get("links")

    a, p = first_frame(first, True)
    assert p is PROFILE
    b, p = first_frame(first, False)
    assert p is None and a.shape == b.shape and not np.array_equal(a, b)
    for text in (
        "Что скажешь?",
        first.replace("какой", "как+ой"),
        first.replace("какой", "како\u0301й"),
    ):
        a, p = first_frame(text, True)
        assert p is None
        np.testing.assert_array_equal(a, first_frame(text, False)[0])
    v.boundaries = None
    a, p = first_frame(first, True)
    assert p is None
    np.testing.assert_array_equal(a, first_frame(first, False)[0])


def test_centered_remapping_of_the_gaussian_seed_uses_each_row_once():
    rng = np.random.default_rng(87166)
    for n in (1, 3, 18, 84):
        for _ in range(14):
            old, new = rng.integers(0, 11, (2, n))
            if np.array_equal(old, new):
                continue
            count, take = ml.noise_order(old, new)
            assert count == (max(int(new.sum()), int(old.sum())) + 1) // 2
            assert len(take) == 2 * ((int(new.sum()) + 1) // 2)
            assert len(np.unique(take)) == len(take)
            assert np.all((0 <= take) & (take < 2 * count))
            for i in np.flatnonzero((old == new) & (old > 0)):
                left = int(new[:i].sum())
                origin = int(old[:i].sum())
                np.testing.assert_array_equal(
                    take[left : left + new[i]], origin + np.arange(old[i])
                )
    np.testing.assert_array_equal(
        ml.noise_order([5, 2, 3], [3, 2, 3])[1], [1, 2, 3, 5, 6, 7, 8, 9]
    )
    assert ml.noise_order([1, 2, 1], [1, 2, 1]) is None


def test_whole_conjunction_uses_a_separate_threshold_from_at_least():
    model = SimpleNamespace(logit=lambda g: 1.89 if g.right == "хотя" else -10)
    clause = "освобод+илось м+ало м+еста хот+я я удалила несколько сотен фотографий."
    result = ml.restore(clause, model)
    assert result == clause.replace(" хот+я", ", хот+я")
    atleast = "ты смог+ла найт+и хот+я бы одну подходящую деталь этого пазла"
    assert ml.restore(atleast, model) == atleast


def test_initial_interjection_and_question_release_do_not_change_letter_count():
    class Encoder:
        def run(self, _, inputs):
            return (np.ones((*inputs["ids"].shape, 4), "f"), None)

    text = "ог+о, теб+е уже уд+обно?"
    plain = text.replace("+", "")
    x = np.zeros((1, len(plain), 4), "f")
    result = ml.encode(text, None, Encoder(), x)
    assert not x.any()
    assert result.shape == x.shape
    assert np.all(result[0, 1] > result[0, 2])
    assert not result[0, 3:-4].any() and not result[0, -1].any()
    assert np.all(result[0, -2] > 0)
    spans = np.full(len(plain), 3, "i4")
    changed = ml.clock(text, spans, 1.09, PROFILE)
    np.testing.assert_array_equal(changed[:3], [14, 10, 17])
    np.testing.assert_array_equal(changed[-3:], [5, 7, 8])
    assert ml.encode("бы+ло нев+идно.", None, Encoder(), x) is x
    assert ml.encode("+ого, вот так!", None, Encoder(), x) is x
