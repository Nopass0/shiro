from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from shira.mel_pacing import frame_count, quiet_rows
from shira.mel_stream import StreamingSynth
from shira.vocos import HOP


def candidate(
    plain, position, *, quiet=14, width=16, level=-50.0, logit=-3.0, joins=False
):
    text = plain.replace("|", " ")
    lengths = np.full(len(text), 5, "i4")
    lengths[position] = width
    total = int(np.sum(lengths))
    start = int(np.sum(lengths[:position]))
    prior = np.zeros((1, (total + 1) // 2, 200), "f")
    # Model units are half log-amplitude. Make a calibrated gap in the prior.
    prior.reshape(-1, 100)[start + 1 : start + 1 + quiet] = level * np.log(10) / 40
    profile = SimpleNamespace(logit=lambda gap: logit)
    return quiet_rows(text, lengths, prior, 1.09, profile, joins=joins), total, start


def test_remap_keeps_letters_and_guard_rows():
    rows, n, start = candidate("отдать|у двери.", 6)
    np.testing.assert_array_equal(rows, np.r_[0 : start + 2, start + 14 : n])
    assert frame_count((n, None, None, None, None, rows)) == n - 12
    assert frame_count((n, None, None)) == n
    assert frame_count((n, None, None, None, SimpleNamespace(shift=8))) == n + 8


@pytest.mark.parametrize(
    "word, options",
    [
        ("отдать|и взять.", {}),
        ("отдать|если можно.", {}),
        ("отдать,|если можно.", {}),
        ("отдать|у двери.", {"logit": 1.2}),
        ("отдать|у двери.", {"level": -29}),
        ("отдать|у двери.", {"quiet": 4}),
        ("отдать|у двери.", {"width": 9, "quiet": 7}),
        ("он|у двери.", {}),
        ("он|у двери.", {"width": 60}),
    ],
)
def test_no_edit_of_conjunction_punctuation_short_and_voiced_gaps(word, options):
    assert candidate(word, word.index("|"), **options)[0] is None


def test_retain_a_brief_rest_during_narrow_prepositional_join():
    text = "выиграть|у соперника."
    rows, n, start = candidate(
        text, text.index("|"), joins=True, width=15, quiet=13, logit=-1.67
    )
    assert len(rows) == n - 10
    np.testing.assert_array_equal(rows, np.r_[0 : start + 2, start + 12 : n])


def test_deep_nonpreposition_pause_with_supported_left_context():
    t = "вижу|такое предложение."
    rows, n, start = candidate(t, 4, joins="phrase", width=12, quiet=10)
    assert len(rows) == n - 8
    np.testing.assert_array_equal(rows, np.r_[0 : start + 2, start + 10 : n])
    assert candidate(t, 4, joins=True, width=12, quiet=10)[0] is None


@pytest.mark.parametrize(
    "text,options",
    [
        ("вижу|интересное слово.", {}),
        ("вижу|если хочу.", {}),
        ("вижу,|такое бывает.", {}),
        ("вижу|новый ключ.", {"level": -39}),
        ("вижу|новый ключ.", {"logit": -0.5}),
        ("вижу|свою ладью.", {"quiet": 9}),
        ("короткий|промежуток.", {}),
    ],
)
def test_phrase_join_requires_a_deep_sustained_lull(text, options):
    assert candidate(text, text.index("|"), joins="phrase", **options)[0] is None


@pytest.mark.parametrize(
    "text, options",
    [
        ("темам|новые записи.", {}),
        ("идти в|правый зал.", {}),
        ("возле|у окна.", {"width": 13, "quiet": 11}),
        ("сразу|на экране.", {"width": 35}),
        ("отдать|у двери.", {"logit": -0.8}),
        ("отдать|у двери.", {"level": -35}),
        ("отдать|у двери.", {"quiet": 9}),
    ],
)
def test_narrow_joins_protect_ordinary_pauses(text, options):
    assert candidate(text, text.index("|"), **options)[0] is not None
    assert candidate(text, text.index("|"), joins=True, **options)[0] is None


class Flow:
    def run(self, outputs, inputs):
        value = inputs["state"]
        context = inputs["context"]
        y = np.pad(value, ((0, 0), (1, 1), (0, 0)))
        return [0.03 * (y[:, 2:] + y[:, :-2]) + 0.5 * context]


class Vocoder:
    def render(self, mel):
        # Depend on both frames and their ordering.
        return np.repeat(mel[:-1, 0] + mel[1:, 1] * 0.5, HOP)


def synth(first, batch, residual):
    return SimpleNamespace(
        settings={"steps": 3, "temperature": 0.75, "schedule": 0.84, "gain": 1.0},
        radius=1,
        lookahead=1,
        first=first,
        batch=batch,
        residual=residual,
        flow=Flow(),
        voc=Vocoder(),
    )


@pytest.mark.parametrize("n", [720, 723])
@pytest.mark.parametrize("first,batch", [(7, 24), (24, 64), (40, 56), (64, 96)])
@pytest.mark.parametrize("residual", [True, False])
def test_identical_noise_and_stream_across_odd_skip_at_block_boundary(
    n, first, batch, residual
):
    g = np.random.default_rng(53)
    z = g.standard_normal((1, (n + 1) // 2, 200), dtype="f")
    c = g.standard_normal(z.shape, dtype="f")
    rows = np.delete(
        np.arange(n), np.r_[14:23, 40:55, 79:86, 137:153, 374:405, 611:638]
    )

    def render(lead, block, stop):
        s = synth(lead, block, residual)
        rng = np.random.default_rng(91)
        pieces = list(StreamingSynth._emit(s, n, c, z, rng, stop, rows=rows))
        return pieces, rng.random()

    stopped, draw = render(first, batch, lambda: True)
    assert stopped == []
    full, other = render(900, 900, lambda: False)
    stream, final = render(first, batch, lambda: False)
    assert len(stream[0]) == first * HOP
    assert sum(map(len, stream)) == (len(rows) - 1) * HOP
    assert final == other == draw
    np.testing.assert_array_equal(np.concatenate(stream), np.concatenate(full))

    # Compare the mapped output to a complete solution without scheduling.
    original = np.random.default_rng(91).standard_normal(
        z.shape, dtype="f"
    ) * np.float32(0.75)
    timeline = np.linspace(0, 1, 4, dtype="f") ** np.float32(0.84)
    for step in np.diff(timeline):
        original += Flow().run(None, {"context": c, "state": original})[0] * step
    prediction = z + 0.5 * original if residual else original
    truth = Vocoder().render(
        np.clip(prediction.reshape(-1, 100)[rows] * 2 - 2, -11.625, 5.375)
    )
    np.testing.assert_array_equal(np.concatenate(stream), truth)


@pytest.mark.skipif(
    not Path("runs/mel90-base/mel/flow.onnx").is_file(),
    reason="optional local speech graphs",
)
@pytest.mark.parametrize("pacing", [True, "joins", "phrase"])
def test_client_never_keeps_timeline_after_cancellation(tmp_path, pacing):
    from shira.mel_sampler import DesktopVoice

    base = Path("runs/mel90-base")
    if not (base / "voice_boundaries.npz").is_file():
        try:
            for name in ("mel", "accent.bin"):
                (tmp_path / name).symlink_to(
                    (base / name).resolve(), target_is_directory=name == "mel"
                )
            for path in Path("models").glob("voice_*.npz"):
                (tmp_path / path.name).symlink_to(path.resolve())
        except OSError:
            pytest.skip("local graph link unavailable")
        base = tmp_path
    v = DesktopVoice(base, threads=1, pacing=pacing, final_clock=False)
    v.fast_cpu = False
    if not v.boundaries:
        pytest.skip("matching voice profiles not installed")
    phrase = "Впервые удалось выиграть у тебя ферзя!"
    reference = np.concatenate(list(v.stream(phrase, style="focused", rate=0.87)))
    running = True
    task = v.stream(phrase, style="focused", rate=0.87, cancel=lambda: not running)
    first = next(task)
    running = False
    assert not list(task)
    np.testing.assert_array_equal(first, reference[: len(first)])
    np.testing.assert_array_equal(
        reference, np.concatenate(list(v.stream(phrase, style="focused", rate=0.87)))
    )
    v.pacing = False
    baseline = np.concatenate(list(v.stream(phrase, style="focused", rate=0.87)))
    assert len(baseline) > len(reference)
    if pacing == "joins":
        assert len(baseline) - len(reference) == 10 * HOP
    # User annotations take priority.
    explicit = "Вперв+ые удал+ось в+ыиграть у теб+я ферз+я!"
    expected = np.concatenate(list(v.stream(explicit)))
    v.pacing = pacing
    np.testing.assert_array_equal(expected, np.concatenate(list(v.stream(explicit))))
