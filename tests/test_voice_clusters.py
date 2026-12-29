"""Check the optional cl15 vowel-sequence profile and its data boundaries."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from bench.voice_challenge import canonical
from bench.voice_clock import BASE, digest
from bench.voice_clusters import CHECK, InitialClusters, cases
from bench.voice_clusters_data import DATA
from bench.voice_clusters_fit import short_onset
from bench.voice_diction_data import PROMPTS
from bench.voice_emphasis import active
from bench.voice_release_data import CUES
from bench.voice_terminal import INTERNAL, SENTENCES, SegmentOnly
from shira.mel_clusters import VERSION, WORDS, Clusters, locate
from shira.mel_emphasis import SOURCE
from shira.mel_release import Release

FILE = Path("models/voice_clusters.npz")


def test_calibration_source_and_training_set_are_explicit(tmp_path):
    items = list(cases())
    assert len(items) == 48 and tuple(CHECK) == tuple(DATA) == WORDS
    prompts = [
        *PROMPTS,
        *(x for _, lines in CUES for x in lines),
        *(x for lines in DATA.values() for x in lines),
        *(r[3] for r in items),
    ]
    assert len(prompts) == len({canonical(t) for t in prompts})
    assert Clusters.load(tmp_path / "empty", SOURCE) is None
    assert Clusters.load(FILE, "1" * 64) is None
    assert Release.load(FILE, SOURCE) is None
    c = Clusters.load(FILE, SOURCE)
    assert c is not None and c.version == VERSION
    report = json.loads(
        Path("reports/voice_clusters_fit.json").read_text(encoding="utf8")
    )
    assert report["profile"] == digest(FILE)
    assert c.delta.size == report["parameters"] == 6400
    assert (
        report["history"][0]["valid"]["local_mae"]
        > report["history"][-1]["valid"]["local_mae"]
    )
    assert sum(report["train_counts"].values()) == 35
    assert sum(report["valid_counts"].values()) == 11


def test_clusters_require_connected_context_and_do_not_override_accents():
    text = "+анна, я откр+ыла ф+айл. +это я испр+авлю."
    plain = text.replace("+", "")
    found = list(locate(text))
    assert [w for w, _, _ in found] == ["анна", "открыла", "исправлю"]
    mask = np.zeros(len(plain), bool)
    for name, position, block in found:
        assert plain[position] == name and block.stop - block.start == len(name)
        mask[position] = True
    c = Clusters.load(FILE, SOURCE)
    x = np.zeros((1, len(plain), 256), "f")
    z = c.encode(text, x)
    d = np.full(len(plain), 3, "i8")
    y = c.timing(text, d, 1.09)
    assert not x.any() and np.all(d == 3)
    assert not z[:, ~mask].any() and np.all(np.linalg.norm(z[:, mask], axis=2) > 0.0)
    assert y[:4].tolist() == [13, 7, 6, 8] and y[4] == 3 and y[-1] == 3
    assert y[6:8].tolist() == [9, 2]
    assert y[-2] > d[-2]
    for t in (
        "ванна охл+адилась.",
        "ж+анна здесь.",
        "мне +анна отв+етила.",
        "он+а откр+ыла.",
        "семь+я откр+ыла д+ело.",
        "я +открыла д+ело.",
        "испр+авлю т+екст.",
        "угол+ок стол+а.",
        "в+ижу +уголок.",
    ):
        assert not list(locate(t))
        assert c.encode(t, x) is x and c.timing(t, d, 1.09) is d


def test_silence_adjustment_preserves_next_phone_and_word():
    d = np.array([0, 27, 8, 5, 3, 2])
    mel = np.full((int(d.sum()), 100), 211, "u1")
    mel[1:15] = 20
    row = {"stress": "+анна ", "dur": d, "length": len(mel), "mel": mel}
    cropped = short_onset(row)
    assert cropped["length"] == cropped["dur"].sum() == len(mel) - 14
    np.testing.assert_array_equal(cropped["mel"], mel[14:])
    np.testing.assert_array_equal(cropped["dur"], [0, 13, 8, 5, 3, 2])
    assert d[1] == 27
    assert short_onset({**row, "stress": "н+ина "})["dur"] is d
    mel[:] = 211
    assert short_onset(row) is row


@pytest.mark.parametrize("mark", (".", "!", "?", ""))
def test_opened_only_changes_the_vowel_junction_before_a_full_stop(mark):
    final = Clusters.load(FILE, SOURCE)
    original = InitialClusters.load(FILE, SOURCE)
    text = "вот что я откр+ыла" + mark
    width = len(text.replace("+", ""))
    x = np.zeros((1, width, 256), "f")
    d = np.full(width, 3, "i8")
    assert final.encode(text, x) is x
    assert original.encode(text, x) is not x
    changed = final.timing(text, d, 1.09)
    start = text.index("я ")
    assert changed[start : start + 5].tolist() == [10, 2, 7, 8, 7]
    assert np.all(changed[:start] == 3)
    assert np.all(changed[start + 5 :] == 3)
    assert np.all(d == 3)


def test_nonterminal_readings_keep_the_learned_word_profile():
    final = Clusters.load(FILE, SOURCE)
    original = InitialClusters.load(FILE, SOURCE)
    text = "я откр+ыла п+апку."
    n = len(text.replace("+", ""))
    x = np.zeros((1, n, 256), "f")
    d = np.full(n, 4, "i8")
    np.testing.assert_array_equal(final.encode(text, x), original.encode(text, x))
    np.testing.assert_array_equal(
        final.timing(text, d, 1.09), original.timing(text, d, 1.09)
    )
    assert len({canonical(t) for _, t in SENTENCES}) == len(SENTENCES) == 24


@pytest.mark.parametrize("mark", (".", "!", "?"))
def test_closed_internal_question_retains_dental(mark):
    final = Clusters.load(FILE, SOURCE)
    legacy = SegmentOnly.load(FILE, SOURCE)
    text = "вот что я откр+ыла" + mark + " погляд+и."
    n = len(text.replace("+", ""))
    x = np.zeros((1, n, 256), "f")
    d = np.full(n, 3, "i8")
    assert final.encode(text, x) is x
    assert legacy.encode(text, x) is not x
    y = final.timing(text, d, 1.09)
    start = text.index("я ")
    assert y[start : start + 5].tolist() == [10, 2, 7, 8, 7]
    np.testing.assert_array_equal(y[start + 5 :], d[start + 5 :])
    assert len({canonical(t) for _, t in INTERNAL + SENTENCES}) == 44


@pytest.mark.parametrize(
    "text",
    (
        "я откр+ыла? ещё раз.",
        "ты здесь? я откр+ыла. смотри.",
        "вот что я откр+ыла, смотри.",
    ),
)
def test_short_override_and_comma_still_use_the_word_profile(text):
    final = Clusters.load(FILE, SOURCE)
    legacy = SegmentOnly.load(FILE, SOURCE)
    n = len(text.replace("+", ""))
    x = np.zeros((1, n, 256), "f")
    d = np.full(n, 3, "i8")
    assert final.encode(text, x) is not x
    np.testing.assert_array_equal(final.encode(text, x), legacy.encode(text, x))
    np.testing.assert_array_equal(
        final.timing(text, d, 1.09), legacy.timing(text, d, 1.09)
    )


@pytest.mark.skipif(
    not (BASE / "mel/flow.onnx").is_file(), reason="needs local cl15 runtime"
)
def test_turn_is_local_and_cancelable():
    v = active(BASE, Path("models"))
    v.fast_cpu = False
    profile = Clusters.load(FILE, v.identity)

    def render(text, enabled):
        v.clusters = profile if enabled else None
        return np.concatenate(list(v.stream(text, seed=131)))

    for t in (
        "Анна недалеко.",
        "Я открыла список.",
        "Сейчас исправлю.",
        "Покажи уголок.",
    ):
        assert not np.array_equal(render(t, False), render(t, True))
    for t in ("А́нна недалеко.", "Я откр+ыла список.", "Покажи левую часть."):
        np.testing.assert_array_equal(render(t, False), render(t, True))
    interrupted = []
    work = v.stream(
        "Я открыла приложение и подготовила для тебя небольшой отчёт.",
        cancel=lambda: bool(interrupted),
    )
    assert len(next(work))
    interrupted.append(True)
    assert not list(work)
