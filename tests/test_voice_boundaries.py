"""Regression checks for optional pause ranking in long Russian speech."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from bench.voice_boundaries_fit import aligned
from bench.voice_clock import BASE, digest
from bench.voice_emphasis import active
from shira.mel import segment
from shira.mel_boundaries import EXTENDED, WINDOW, Boundaries, gaps
from shira.mel_clusters import Clusters
from shira.mel_emphasis import SOURCE

FILE = Path("models/voice_boundaries.npz")
PROFILE = Boundaries.load(FILE, SOURCE)


def test_only_matching_graphs_load_a_checked_profile(tmp_path):
    assert PROFILE is not None
    assert len(PROFILE.index) == 7887
    assert (
        digest(FILE)
        == "56cc46d2c337e49b738c60ae4717b6084cd2844feb4c179fdf942e4ad46255ef"
    )
    assert Boundaries.load(tmp_path / "missing", SOURCE) is None
    assert Boundaries.load(FILE, "0" * 64) is None
    assert Boundaries.load(Path("models/voice_clusters.npz"), SOURCE) is None
    for bad in (
        {"index": PROFILE.index[::-1]},
        {"coeff": PROFILE.coeff[:-1]},
        {"coeff": PROFILE.coeff.astype("u1")},
        {"step": 0.0},
        {"bias": np.nan},
    ):
        with pytest.raises(ValueError):
            replace(PROFILE, **bad)


def test_hidden_commas_are_not_an_input_feature():
    raw = "тогда я пойму что пора вернуться"
    with_commas = aligned("тогда, я пойму, что пора вернуться")
    assert [r.gap for r in with_commas] == list(gaps(raw))
    assert [r.comma for r in with_commas] == [True, False, True, False, False]
    plain = next(gaps("еще немного времени"))
    marked = next(gaps("ещё немн+ого вр+емени"))
    assert PROFILE.logit(plain) == PROFILE.logit(marked)


def test_authored_short_replies_and_punctuation_are_preserved():
    short = "я ш+иро. а можешь повтор+ить?"
    assert list(PROFILE.segment(short)) == [short]
    clause = "пров+ерь знач+ение в самом левом столбц+е перед переносом д+анных."
    text = clause + " " + clause
    assert list(PROFILE.segment(text)) == list(segment(text)) == [clause, clause]
    extended = " ".join(["слово"] * 21) + "."
    assert WINDOW < len(extended) <= EXTENDED
    assert list(PROFILE.segment(extended)) == [extended]
    assert list(PROFILE.segment(extended + " " + clause)) == [extended, clause]


def test_unpunctuated_text_preserves_all_tokens_and_manual_accent_marks():
    text = (
        "пр+ежде чем показ+ать тебе втор+ую строчк+у я хот+ела прийт+и к реш+ению о том "
        "к+ак мне л+учше поступ+ить с т+ем что мы вы+яснили во вр+емя предыд+ущей встр+ечи."
    )
    left, right = PROFILE.segment(text)
    assert left.endswith("о том,")
    assert left[:-1] + " " + right == text
    oversized = "о+а" * 300
    chunks = list(PROFILE.segment(oversized))
    assert "".join(chunks) == oversized
    assert all(0 < len(p) <= EXTENDED and not p.endswith("+") for p in chunks)
    assert not list(PROFILE.segment("... " * 200))


@pytest.mark.skipif(
    not (BASE / "mel/flow.onnx").is_file(), reason="needs local cl15 runtime"
)
def test_desktop_turn_keeps_short_pcm_and_cancels_during_long_text():
    voice = active(BASE, Path("models"))
    voice.clusters = Clusters.load(Path("models/voice_clusters.npz"), voice.identity)
    voice.fast_cpu = False
    text = "Я вижу первую строку."
    voice.boundaries = None
    old = np.concatenate(list(voice.stream(text, seed=114)))
    voice.boundaries = PROFILE
    new = np.concatenate(list(voice.stream(text, seed=114)))
    np.testing.assert_array_equal(new, old)
    long_text = (
        "Хочешь я посмотрю сколько раз в этой книге упоминается имя капитана "
        "который однажды на маленькой парусной лодке прошёл через всё море "
        "и нашёл остров со старинной крепостью и одиноким маяком?"
    )
    assert len(list(PROFILE.segment(voice.front.stress(long_text)))) > 1
    stop = False
    stream = voice.stream(long_text, cancel=lambda: stop)
    assert len(next(stream)) > 0
    stop = True
    assert not list(stream)
