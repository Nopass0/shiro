"""Check the independent correlated-noise experiments and timing parity."""

from __future__ import annotations

import numpy as np
import pytest

from bench.voice_noise import Noise, aggregate, correlated, timbre


@pytest.mark.parametrize(
    "t,f", [(0.6, 0), (-0.4, 0), (0, 0.45), (0, -0.35), (0.45, 0.3)]
)
def test_ar_is_stationary_and_uses_true_time_axis(t, f):
    shape = (48, 64, 200)
    base = np.random.default_rng(42).standard_normal(shape, dtype=np.float32)
    saved = base.copy()
    y = correlated(base, t, f).reshape(shape[0], -1, 100)
    assert y.dtype == np.float32
    np.testing.assert_array_equal(base, saved)
    np.testing.assert_allclose(y[:, 0, 0], base[:, 0, 0], atol=1e-7)
    assert np.mean(y) == pytest.approx(0, abs=0.02)
    assert np.std(y) == pytest.approx(1, abs=0.02)
    assert np.mean(y[:, 1:] * y[:, :-1]) == pytest.approx(t, abs=0.015)
    # Correlation must cross the boundary between consecutive 200-bin rows.
    assert np.mean(y[:, 2::2] * y[:, 1:-1:2]) == pytest.approx(t, abs=0.015)
    assert np.mean(y[:, :, 1:] * y[:, :, :-1]) == pytest.approx(f, abs=0.015)
    assert np.mean(y[:, 1:, 1:] * y[:, :-1, :-1]) == pytest.approx(t * f, abs=0.015)
    # Frequency smoothing must not wrap the last bin to the next frame.
    assert abs(np.mean(y[:, 1:, 0] * y[:, :-1, -1])) < 0.07


def test_baseline_matches_rng_for_several_calls():
    rng = np.random.default_rng(781)
    trial = Noise(781, 0, 0)
    for size in [(1, 7, 200), (1, 150, 200), (1, 1, 200)]:
        np.testing.assert_array_equal(
            trial.standard_normal(size, np.float32),
            rng.standard_normal(size, dtype=np.float32),
        )


@pytest.mark.parametrize("value", [-2, -1, 1, 1.5, np.nan, np.inf])
def test_invalid_correlation_is_rejected(value):
    x = np.zeros((1, 1, 200), np.float32)
    with pytest.raises(ValueError):
        correlated(x, value, 0)
    with pytest.raises(ValueError):
        correlated(x, 0, value)


@pytest.mark.parametrize(
    "x",
    [
        np.empty((1, 0, 200), np.float32),
        np.zeros((1, 2, 199), np.float32),
        np.zeros((1, 3, 200)),
    ],
)
def test_not_a_pairwise_noise_array(x):
    with pytest.raises(ValueError):
        correlated(x)


@pytest.mark.parametrize("seconds", [0.5, 1.6, 2.5, 3.7, 5.2])
def test_two_embedding_statistics_match_full_benchmark_without_extra_inference(seconds):
    from bench.voice_continuity import Timbre, analyze, unit

    class Proxy(Timbre):
        def __init__(self):
            self.calls = 0

        def embed(self, features):
            self.calls += 1
            return unit(np.std(features, 0) + 1e-6)

    judge = Proxy()
    x = (
        np.random.default_rng(189).standard_normal(
            round(16000 * seconds), dtype=np.float32
        )
        * 0.15
    )
    centroid = np.stack([unit(np.ones(80, dtype=np.float32))] * 2)
    full = analyze(x, judge, centroid)["timbre"]
    judge.calls = 0
    a, b = timbre(x, judge, centroid)
    assert a == full["reference_cos"] and b == full["half_cos"]
    assert judge.calls <= 3


def test_error_ratio_is_corpus_weighted():
    from bench.voice_noise import FIELDS

    rows = [
        {
            **dict.fromkeys(FIELDS, 0),
            "timbre": 0.5,
            "within": None,
            "errors": 1,
            "words": 3,
        },
        {
            **dict.fromkeys(FIELDS, 0),
            "timbre": 0.8,
            "within": 0.4,
            "errors": 1,
            "words": 7,
        },
    ]
    result = aggregate(rows)
    assert result["wer"] == 0.2 and result["within"] == 0.4 and result["timbre"] == 0.65


def test_paired_comparison_and_report(tmp_path):
    import json

    from bench.voice_noise import FIELDS, compare_trials, moments, summarize

    def trial(variant, t):
        rows = [
            {
                **dict.fromkeys(FIELDS, 0),
                "index": 0,
                "words": 4,
                "errors": int(t > 0),
                "within": None,
                "timbre": 0.5,
            }
        ]
        return {
            "model": "h5",
            "dataset": "both",
            "variant": variant,
            "sha256": "a" * 64,
            "time": t,
            "frequency": 0.0,
            "temperature": 0.72,
            "steps": 3,
            "rows": rows,
            "summary": aggregate(rows),
        }

    a, b = trial("base", 0.0), trial("time60", 0.60)
    result = compare_trials(a, b)
    assert result["errors"] == [1, 1, 0, 1]
    assert result["within"] == [None, 0, 0, 0]
    for d in (a, b):
        path = tmp_path / f"h5-both-{d['variant']}.json"
        path.write_text(json.dumps(d))
    output = summarize(tmp_path)
    assert output["results"]["h5"]["both"]["time60"]["paired_delta"] == result
    assert moments(0.6, 0.4)["through_diagonal"] == pytest.approx(0.24, abs=0.01)
    b["rows"][0]["index"] = 8
    with pytest.raises(ValueError):
        compare_trials(a, b)
    b["sha256"] = "0" * 64
    with pytest.raises(ValueError):
        compare_trials(a, b)


def test_bounds_keep_the_denominator_and_measurements_paired():
    from bench.voice_noise import FIELDS, _paired_bounds

    original = [
        {**dict.fromkeys(FIELDS, 0), "words": n, "errors": n // 2, "timbre": None}
        for n in (10, 20, 30, 40)
    ]
    control = [
        {**r, "errors": r["errors"] - r["words"] // 10, "hnr_db": 1.25}
        for r in original
    ]
    out = _paired_bounds(original, control)
    assert out["wer_pp"] == [-10, -10]
    assert "timbre" not in out
    assert out["hnr_db"] == [1.25, 1.25]
    assert out["interharmonic_db"] == [0, 0]
    assert _paired_bounds(original, control) == out


def test_cli_can_select_a_single_checkpoint_without_a_new_alias(tmp_path, monkeypatch):
    import sys

    from bench import voice_noise

    candidate = tmp_path / "name.safetensors"
    candidate.touch()
    results = {}
    monkeypatch.setattr(voice_noise, "run", lambda **kwargs: results.update(kwargs))
    argv = [
        "voice_noise",
        "--checkpoint",
        str(candidate),
        "--report",
        str(tmp_path),
        "--variants",
        "base",
        "--datasets",
        "both",
    ]
    monkeypatch.setattr(sys, "argv", argv)
    voice_noise.main()
    assert results["models"] == ["candidate"]
    assert results["checkpoint"] == candidate
    assert results["datasets"] == ["both"]
    monkeypatch.setattr(sys, "argv", [*argv, "--models", "h5"])
    with pytest.raises(SystemExit):
        voice_noise.main()
    monkeypatch.setattr(sys, "argv", [*argv[:2], str(tmp_path / "other.pt"), *argv[3:]])
    with pytest.raises(SystemExit):
        voice_noise.main()


def test_vowel_statistics_do_not_treat_rejected_phrases_as_clean():
    from bench.voice_noise import _deltas, vowel_summary
    from bench.voice_quality import _vowels

    t = np.arange(256 * 120) / 24000
    x = np.asarray(0.1 * np.sin(2 * np.pi * 290 * t), dtype="f4")
    durations = np.array([40, 40, 40])
    a = _vowels(x, "аоу", durations, 0.89)
    b = _vowels(x, "аоу", durations, 0.36)
    assert a["accepted"] and not b["accepted"]
    both = vowel_summary([a, b])
    assert both["phrases"] == 2 and both["accepted"] == 1
    assert both["vowels"] == 3 and both["losses"] == 0
    for name in ("weak_pct", "hnr_db", "vowel_2_4k_db", "vowel_8_12k_db"):
        assert both[name] == a[name] and vowel_summary([b])[name] is None
        delta = _deltas([a, a, b], [a, b, a], [name])
        assert delta[name] == [0, 0, 0, 1]


def test_local_neutral_uses_six_prompt_pcm_and_one_deterministic_style_seed():
    from types import SimpleNamespace

    from bench.voice_noise import _render

    received = []

    def observe(s, style, rng, cancel):
        assert s == "оп+ыт." and not cancel()
        received.append((style, rng.standard_normal((1, 1, 200), np.float32)))
        return np.ones((1, 100), np.float32)

    net = SimpleNamespace(
        settings={},
        front=SimpleNamespace(stress=lambda _: "оп+ыт."),
        sentence=observe,
        voc=SimpleNamespace(render=lambda mel: np.array([-1.0, 0.18, 1.0], np.float32)),
    )
    out = _render(net, "x", 0, "base", neutral6=True)
    _render(net, "x", 1, "base", neutral6=True)
    _render(net, "x", 0, "base", playful=True)
    assert [p[0] for p in received] == ["neutral", "neutral", "playful"]
    np.testing.assert_array_equal(received[0][1], received[1][1])
    assert not np.array_equal(received[0][1], received[2][1])
    assert out.dtype == np.float32
    np.testing.assert_array_equal(
        out * 32768, [-32768, int(0.18 * 1.58 * 32768), 32767]
    )


def test_review_uses_only_numeric_signals_and_preserves_the_zero_based_index():
    from bench.voice_noise import review_points

    rows = [
        {"index": i, "sibilant_hf_p90_db": level, "text": "do not include"}
        for i, level in enumerate((-16, -9, -7.0, -11, None))
    ]
    ok = {
        "accepted": True,
        "fit": 0.9,
        "weak_pct": 1.0,
        "hnr_p10_db": 6.5,
        "internal_loss_ms": [],
    }
    vowels = [
        ok,
        dict(ok, internal_loss_ms=[780]),
        ok,
        dict(ok, weak_pct=10.0),
        {"accepted": False, "fit": 0.51},
    ]
    marks = review_points(rows, vowels)
    assert [m["index"] for m in marks] == [1, 2, 3, 4]
    assert marks[0]["internal_loss_ms"] == [780] and not marks[-1]["accepted"]
    assert all("text" not in m for m in marks)
