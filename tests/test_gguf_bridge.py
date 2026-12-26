"""The foreign draft is advisory, and every accepted byte belongs to the verifier."""

from __future__ import annotations

import numpy as np
import pytest

from bench.gguf_bridge import Bridge, source_bytes, verified_block
from shira.draft_data import PAD, TOP


class Vocabulary:
    def __init__(self, pieces):
        self.pieces = pieces
        self.n = len(pieces)

    def boundary(self, i):
        return {0: "control", 1: "end"}.get(i)

    def piece(self, i):
        return self.pieces[i]


class Student:
    tokens = np.array([-1, -1, 1, 2, 3, 4, 5, 6, 7])

    def __init__(self):
        self.map = {PAD: 1}

    def predict(self, ids, logp, current, passes):
        assert current[0] == 3 and passes == 2
        assert len(logp) == TOP and max(logp) == 0
        assert 1 in ids
        return [3, 4, 5, 3], [0.95, 0.92, 0.99], []


def test_byte_equality_excludes_ambiguous_and_special_tokens():
    source = Vocabulary([b"", b"", b" one", b"z", b"y", b"r", b"r", b"<think>"])
    target = Vocabulary(
        [b"", b"", b"z", b"one", b" one", b"y", b"y", b"<think>"]
        + [bytes([a]) for a in range(48, 48 + TOP)]
    )
    student = Student()
    pieces = source_bytes(source, student)
    assert pieces == {b" one": 3, b"z": 4, b"y": 5}
    bridge = Bridge(target, student, pieces)
    assert bridge.encoder[:8].tolist() == [0, 2, 4, 0, 3, 0, 0, 0]
    assert bridge.summary["ambiguous"] == 1 and bridge.summary["exact"] == 2
    logits = np.linspace(0.0, 1.0, target.n)
    assert bridge.propose([0, 2], logits, 4) == [2]
    assert bridge.propose([], logits, 3) == []
    assert bridge.propose([], logits, 4, threshold=0.98) == []


class Verifier:
    def __init__(self, rollback):
        self.rollback = rollback
        self.history = [9]

    @property
    def length(self):
        return len(self.history)

    def reset(self, clear):
        assert clear
        self.history.clear()

    def boundary(self, t):
        return "end" if t == 0 else None

    def piece(self, t):
        return str(t).encode()

    def forward(self, block, all_outputs=False):
        self.history.extend(block)
        values = [np.eye(12)[t + 1] for t in block]
        return values if all_outputs else values[-1:]

    def retract(self, n):
        if self.rollback:
            del self.history[-n:]
        return self.rollback


@pytest.mark.parametrize("rollback", [True, False])
@pytest.mark.parametrize(
    "proposal,expected",
    [
        ([], [1]),
        ([2, 3, 4], [1, 2, 3, 4]),
        ([4, 3, 4], [1]),
        ([2, 6, 4], [1, 2]),
        ([2, 3, 8], [1, 2, 3]),
    ],
)
def test_wrong_suffix_never_survives_retraction_or_replay(rollback, proposal, expected):
    m = Verifier(rollback)
    accepted, next_scores, replay = verified_block(m, [9], 1, proposal)
    assert expected == accepted
    assert m.history == [9, *expected]
    assert int(next_scores.argmax()) == expected[-1] + 1
    assert replay == (not rollback and len(expected) < len(proposal) + 1)


def test_no_special_token_accepted():
    m = Verifier(True)
    with pytest.raises(ValueError):
        verified_block(m, [9], 1, [2, 0, 4])
    assert m.history == [9]
