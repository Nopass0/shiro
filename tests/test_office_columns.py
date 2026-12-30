"""Колонки по названию, отрицательная проверка и аудиоданные без метаданных."""

import io
import struct
import wave

import pytest

from bench.office_columns import SPEC, manifest
from bench.office_outbox import SPOKEN, column_data, generate, totals
from bench.office_outbox_check import numbers
from integrations.office.statement import reopen


@pytest.mark.parametrize("seed", [46544156, 753496558, 1337526, 5015968])
def test_unfamiliar_headers_disagree_with_previous_rank_request(seed):
    rows = column_data(seed)
    assert totals(rows)[0] != totals(rows, SPOKEN)[0]
    assert {r[0] for r in totals(rows, SPOKEN)[1]} == set(SPOKEN)
    assert "Фрахт, ₽" in {r[0] for r in totals(rows)[1]}
    assert {r[0] for r in numbers(rows, SPOKEN)[0]} == set(SPOKEN)
    book, doc = generate(rows, SPOKEN)
    data = reopen({"summary": book, "report": doc})
    assert {r[0] for r in data["rows"]} == set(SPOKEN)
    with pytest.raises(ValueError):
        reopen({"summary": book, "report": generate(column_data(seed, 1), SPOKEN)[1]})


def test_speech_metadata_excludes_non_pcm_recordings():
    body = io.BytesIO()
    with wave.open(body, "wb") as writer:
        writer.setparams((1, 2, 16000, 0, "NONE", "NONE"))
        writer.writeframes(b"\0" * 32000)
    clip = body.getvalue()
    assert manifest(SPEC[0], clip)["expected"] is None
    assert manifest(SPEC[2], clip)["expected"]["confirmed"] is False
    tail = struct.pack("<4sI4s", b"LIST", 4, b"INFO")
    for changed in [
        clip + tail,
        clip[:82],
        clip + b"\0",
        clip[:22] + b"\2" + clip[23:],
    ]:
        with pytest.raises(ValueError):
            manifest(SPEC[1], changed)
