import json

import numpy as np
import pytest
import soundfile as sf

from bench.voice_same import excerpt, render


def test_source_excerpt_is_continuous_and_cannot_include_next_row(tmp_path):
    x = np.zeros((3 * 48000, 2), dtype="f")
    # Keep a signal between two utterances. A concatenating reader would lose it.
    x[47000:49000, 0] = 0.6
    sf.write(tmp_path / "pick04.wav", x, 48000, subtype="PCM_16")
    p = tmp_path / "pick04.json"
    p.write_text(
        json.dumps(
            [
                {"start": 0.4, "end": 0.8, "text": "Один."},
                {"start": 1.2, "end": 1.9, "text": "Два."},
                {"start": 2.1, "end": 2.7, "text": "Три."},
            ]
        ),
        encoding="utf8",
    )
    y, lines, interval = excerpt(tmp_path, 0, 2)
    assert lines == ["Один.", "Два.", "Три."]
    np.testing.assert_allclose(interval, (0.16, 2.92))
    assert len(y) == 66240
    assert abs(y[20160] - 0.3 * 32768) < 2
    with pytest.raises(ValueError, match="boundaries"):
        excerpt(tmp_path, 0, 1)
    with pytest.raises(ValueError, match="window"):
        excerpt(tmp_path, 0, 3)


def test_student_uses_one_call_and_all_chunks():
    class Voice:
        calls = 0

        def stream(self, text, style, rate):
            self.calls += 1
            assert style == "playful" and rate == 1 and text == "Первый. И второй?"
            for i in range(3):
                yield np.full(3, i, np.int16)

    v = Voice()
    y, n = render(v, "Первый. И второй?")
    assert n == 3 and v.calls == 1
    assert y.tolist() == [0] * 3 + [1] * 3 + [2] * 3
