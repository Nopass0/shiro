"""The candidate is an offline experiment. Servicing must never rely on it."""

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from bench.voice_adapter import CASES, Adapt, delta
from shira import mel_stream
from shira.mel import letters
from shira.mel_emphasis import SOURCE


def test_numpy_adapter_reproduces_masked_torch_residual():
    torch = pytest.importorskip("torch")
    from bench.voice_adapter_fit import Articulate

    with torch.random.fork_rng():
        torch.manual_seed(404)
        model = Articulate(56).eval()
    weights = {k: t.detach().numpy() for k, t in model.named_parameters()}
    assert sum(t.size for t in weights.values()) == 53136
    t, h = letters("мы начнём, когд+а зах+очешь.")
    gen = np.random.default_rng(13065)
    x = gen.normal(0, 0.25, (1, len(t), 256)).astype("f")
    d = gen.integers(0, 18, len(t), dtype=np.int32)
    observed = delta(weights, t, h, x, d)
    expected = (
        model(
            torch.tensor(t[None]),
            torch.tensor(h[None]),
            torch.tensor(x),
            torch.tensor(d[None]),
            torch.ones((1, len(t), 1)),
        )
        .detach()
        .numpy()
    )
    np.testing.assert_allclose(observed, expected[0], atol=2e-6)
    assert not observed[h[:, 0] == 0].any()


def test_private_instrumentation_is_restored_even_on_error(tmp_path):
    saved = (mel_stream.letters, mel_stream.stretch)
    base = object()
    v = SimpleNamespace(synth=SimpleNamespace(prior=base))
    path = tmp_path / "test.npz"
    np.savez(path, x=np.zeros(3))
    with pytest.raises(RuntimeError, match="halt"), Adapt(v, path) as hook:
        assert v.synth.prior is hook
        assert mel_stream.letters is not saved[0]
        raise RuntimeError("halt")
    assert v.synth.prior is base
    assert (mel_stream.letters, mel_stream.stretch) == saved


def test_post_vocoder_report_does_not_confuse_reader_with_speech():
    report = json.loads(Path("reports/voice_adapter.json").read_text())
    assert report["source"] == SOURCE
    assert report["prompt_keys"] == [k for k, _, _ in CASES]
    assert len(set(report["prompt_keys"])) == 64
    for name in ("base", "ctc9-1960", "care-990"):
        assert report[name]["words"] == 364
        assert report[name]["clicks"] == 0
        if name != "base":
            lo, hi = report[name]["paired"]["wer_points"]["interval_95"]
            assert lo <= 0 <= hi
