"""Recheck a borderline imperative using a different phase of the same samples.

This function runs only on the ASR consumer. No recording leaves the worker.
One optional pass is bounded by the original utterance and never starts an
action by itself.
"""

from __future__ import annotations

from copy import copy

import numpy as np

from shira.draft_intent import SCOPE, clear_read, consensus, normalize, read_margin
from shira.slot_ear import lattice


def shifted(listener, pcm, shift=128):
    """Use a fresh state and shared read-only ASR weights, without a second session."""
    if (
        not isinstance(pcm, np.ndarray)
        or pcm.ndim != 2
        or pcm.shape[1] != 4800
        or pcm.dtype != np.dtype("<i2")
        or not 2 <= len(pcm) <= 12
        or not 1 <= shift <= 384
    ):
        return None
    from shira.hearing import Listener

    if type(listener) is not Listener:
        return None
    replay = copy(listener)
    # reset without consulting any test harness hook on the source stream
    Listener.reset(replay)
    replay.score_limit = 16
    replay.turn_scores = []
    data = np.pad(pcm.reshape(-1), (shift, 4800 - shift))
    for row in data.reshape(-1, 4800):
        replay.recognize(row)
    for _ in range(2):
        if replay.quiet >= 21 and replay.frames >= 5:
            break
        replay.recognize(np.zeros(4800, "<i2"))
    if not replay.turn_scores:
        return None
    return replay.buffer.strip(), np.concatenate(replay.turn_scores)


def second_look(net, raw, y, listener, pcm, *, shift=128):
    """A recheck can never alter the words or resolve a competing short command."""
    from shira.agenda_speech import NO, evidence

    if not isinstance(raw, str) or len(raw) > 64 or not 3 <= len(raw.split()) <= 8:
        return False
    s = normalize(raw)
    if not s or s != raw or SCOPE.search(s) or NO.search(s) or not clear_read(s):
        return False
    if lattice(s, y) is None:
        return False
    tag, score = net.score(s)
    if tag != "read" or score < 0.85:
        return False
    short = evidence(s, y)
    if short and short.distance <= 1:
        return False
    m = read_margin(s, y)
    if not 2.5 <= m < 4.5:
        return False
    tag, score = consensus(net, s, y)
    if tag != "read" or score < 0.80:
        return False
    if pcm is None or not 2 <= len(pcm) <= 12:
        return False
    check = shifted(listener, np.asarray(pcm), shift)
    if check is None:
        return False
    repeated, frames = check
    if repeated != raw or lattice(repeated, frames) is None:
        return False
    other = read_margin(repeated, frames)
    if not other >= 4.5 or 0.5 * (m + other) < 4.5:
        return False
    tag, score = consensus(net, s, frames)
    return tag == "read" and score >= 0.80
