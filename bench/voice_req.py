"""Instrument the cl15 request-pause limiter while varying its minimum hold."""

from contextlib import contextmanager
from unittest.mock import patch

from shira import mel_stream
from shira.mel_emphasis import SOURCE
from shira.mel_request import choose, first, output


@contextmanager
def scope(voice, hold, marks=None):
    old = voice.synth._condition
    ids = mel_stream.letters
    dur = mel_stream.stretch
    notes = {}

    def note(text, *args):
        notes["text"] = text
        return ids(text, *args)

    def span(d):
        notes["spans"] = d
        return dur(d)

    def trace(t, style, stop):
        reply = old(t, style, stop)
        cfg = voice.synth.settings
        if (
            reply is None
            or len(reply) != 3
            or stop()
            or any(
                cfg.get(k)
                for k in (
                    "explicit",
                    "marked",
                    "following",
                    "entering",
                    "cue",
                    "links",
                    "packet",
                    "pacing",
                    "final_clock",
                )
            )
        ):
            return reply
        text = notes["text"].replace("+", "")
        n, c, z = reply
        if (
            text != t.replace("+", "")
            or voice.identity != SOURCE
            or not cfg.get("tint")
            or not cfg.get("connected")
        ):
            return reply
        spans = notes["spans"]
        cuts = choose(text, spans, z, voice.boundaries, cfg["rate"], hold)
        if marks is not None and first(text):
            g = first(text)
            a = int(spans[: g.offset].sum())
            if spans[g.offset] > 0:
                marks.append((a, a + int(spans[g.offset]), cuts))
        rows = output(n, cuts)
        if rows is not None:
            return n, c, z, None, None, rows
        return reply

    with (
        patch.object(mel_stream, "letters", note),
        patch.object(mel_stream, "stretch", span),
        patch.object(voice.synth, "_condition", trace),
    ):
        yield
