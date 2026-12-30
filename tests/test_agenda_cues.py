"""The live speech worker may only suggest a closed set of file edits."""

import numpy as np
import pytest

from shira.agenda_speech import BANK, NAMES, evidence, suggest
from shira.duplex import Decoder
from shira.race_ear import ALPHABET, BLANK


def trace(s):
    n = (len(s) * 2 + 10) // 10
    p = np.full((n * 10, 35), -22.0, dtype="f")
    p[:, BLANK] = 0
    for j, ch in enumerate(s):
        p[2 * j + 1, BLANK] = -22
        p[2 * j + 1, ALPHABET.index(ch)] = 0
    return list(p.reshape(-1, 10, 35))


def test_unique_vocabulary():
    assert len(set(NAMES)) == len(NAMES)
    assert not set(BANK.values()) - {
        "read",
        "brief",
        "full",
        "hello",
        "plain",
        "thanks",
        "remove",
        "formal",
        "informal",
    }


@pytest.mark.parametrize("s", list(BANK))
def test_all_known_actions(s):
    p = trace(s)
    assert suggest(s, p) == BANK[s]


@pytest.mark.parametrize(
    "s",
    [
        "не читай черновик",
        "не прочитай черновик",
        "никогда не читай",
        "я прочитал черновик",
        "прочитай учебник",
        "просто черновик",
        "прочитай черновик потом",
        "прочитай чужой черновик",
        "отправь черновик",
        "когда прочитаешь черновик",
        "прочитал черновик",
        "прочитай ценник",
        "а ты",
        "не короче",
        "сделай громче",
        "не сокращай",
        "убери черновик",
        "не надо читать черновик",
        "добавь время",
        "спасибо",
        "уже прочитали",
        "покажи черновик",
        "прочитай новость",
        "не надо делать короче",
    ],
)
def test_reject_or_clarify(s):
    assert suggest(s, trace(s)) in (None, "repeat")


def test_fail_closed():
    s = "прочитай черновик"
    p = trace(s)
    assert suggest("перепиши на ты", p) is None
    assert suggest(s, p * 7) is None
    assert suggest(s, None) is None
    assert suggest(s, [np.zeros((11, 35))]) is None
    p[-1][:] = np.nan
    assert suggest(s, p) is None
    assert evidence(s, np.concatenate(p)) is None


def test_only_for_document_and_keeps_the_transcript():
    text = "прочитай черновик"

    class Net:
        def reset(self):
            self.buffer = text
            self.frames = 7
            self.quiet = 30
            self.turn_scores = None

        def recognize(self, x):
            if self.turn_scores is not None:
                self.turn_scores.extend(trace(text))

    hits = []
    d = Decoder(Net(), hits.append)
    for mode in [None, "document", None, "chat", "document", None]:
        d.consume(("start", 51, mode))
        d.consume(("finish", 51, (0, False)))
        row = hits[-1]
        assert row["text"] == text
        assert row.get("draft_cue") == ("read" if mode == "document" else None)
        assert not {"file_scores", "help_vote", "race_vote"} & row.keys()
        assert d.net.turn_scores is None
