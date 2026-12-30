"""Validate the frozen spoken-text and scoring contracts."""

from bench import voice_endings as endings
from bench.voice_challenge import canonical


def test_frozen_endings_prompt_set():
    prompts = list(endings.examples())
    assert endings.signature(prompts) == endings.SIGNATURE
    assert [len(g) for g in endings.GROUPS] == [24] * 4
    assert len({canonical(t) for _, t, _ in prompts}) == 96
    assert all(
        ("\u0301" in text) == (i >= 88) for i, (_, text, _) in enumerate(prompts)
    )


def test_analysis_only_ignores_explicit_accent(monkeypatch):
    def fake(_judge, text, _pcm):
        assert text == "У дальней стены."
        return {"hyp": "у дальней стены", "hyp_220": "у дальней стены"}

    monkeypatch.setattr(endings, "assess", fake)
    assert endings.score(None, "У да́льней стены́.", None)["last"] == 0


def test_phase_comparison_keeps_all_views_of_one_sample_in_same_draw():
    import numpy as np

    from bench.voice_endings_offsets import VIEWS, summarize

    z = np.zeros((10, 3, len(VIEWS), 2), int)
    z[:, 1:, ::2, 0] = 1
    z[:, 1:, 1::2, 0] = 2
    z[:, 2, :, 1] = 1
    result = summarize(z)
    assert result["errors"]["by_view"]["ending"] == [10, 20] * 4
    diff = result["errors"]["paired_difference_mean_per_view"]
    assert diff["baseline_to_ending"] == [15.0] * 3
    assert diff["ending_to_both"] == [0.0] * 3
    assert (
        result["last_word_errors"]["paired_difference_mean_per_view"][
            "baseline_to_both"
        ]
        == [10.0] * 3
    )


def test_partial_timbre_report_discards_bootstrap_draws_without_long_pairs():
    import warnings

    def item(key, value):
        return {"words": 1, "cpu_first": 1, "hash": key, "last": 0, "within": value}

    records = {
        "a": [item("k1", None), item("k2", 0.5)],
        "b": [item("k3", 0.25), item("k4", 0.75)],
    }
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        row = endings.comparison_pair(records, "a", "b")["changed"]
    assert row["within_pairs"] == 1
    assert row["within"] == [0.5, 0.75, 0.25, 0.25, 0.25]
