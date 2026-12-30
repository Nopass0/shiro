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
