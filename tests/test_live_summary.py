"""A user can interrupt while playback precedes the final text."""

import pytest

from bench.live_summary import assistant_turns


def trial(flags, count=1, case="interrupt"):
    return {
        "case": case,
        "lines": [{"user": role, "index": i} for i, role in enumerate(flags)],
        "answers": [{"index": j} for j in range(count)],
    }


def test_follows_first_audio_without_a_final_line():
    first, second = assistant_turns(trial([True, True, False]))
    assert first[0]["index"] == 0 and first[1:] == (None, None)
    assert second[0]["index"] == 1 and second[1]["index"] == 2
    assert second[2]["index"] == 0


def test_two_complete_and_one_normal():
    items = assistant_turns(trial([True, False, True, False], 2))
    assert [a[2]["index"] for a in items] == [0, 1]
    assert len(assistant_turns(trial([True, False], case="movehelp"))) == 1


@pytest.mark.parametrize(
    "payload",
    [
        trial([True, True, False], 2),
        trial([True, False, True], 1),
        trial([True, True, False], 1, "movehelp"),
        trial([True, True, False], 0),
        trial([True, False], 1),
    ],
)
def test_missing_final_reply_or_wrong_counts_rejected(payload):
    with pytest.raises(ValueError):
        assistant_turns(payload)
