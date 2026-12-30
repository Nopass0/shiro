"""Контроль записи, разных соседних столбцов и порядка ручных подтверждений."""

import io
import struct
import wave

import pytest

from bench.office_receipt.grid_prompt import card, evidence, manifest
from integrations.office.receipt import decode
from integrations.office.receipt_scan import Reader


def test_new_prompt_single_payload_only():
    audio = io.BytesIO()
    with wave.open(audio, "wb") as w:
        w.setparams((1, 2, 16000, 0, "NONE", "NONE"))
        w.writeframes(bytes(112000))
    raw = audio.getvalue()
    assert manifest(raw)["seconds"] == 3.5
    for broken in (
        raw + b"LISTMETA",
        raw[:-4],
        raw[:22] + b"\x02" + raw[23:],
        raw[:24] + struct.pack("<I", 24000) + raw[28:],
    ):
        with pytest.raises(ValueError):
            manifest(broken)


def test_same_value_respects_label_and_position():
    reader = Reader()
    image = decode(card("two", "Долг", code="003170"))
    a, _, left = reader.observation(image, "Долг", code="003170")
    b, _, right = reader.observation(image, "Доход", code="003170")
    assert a.amount == b.amount == 75050 and a.unit == b.unit == "₽"
    assert left[2] < right[0] and left[1] == pytest.approx(right[1], abs=2)
    assert a.key == b.key and a.label != b.label
    assert reader.observation(image, "Сумма", code="003170")[0].amount is None
    assert reader.observation(image, "Доход", code="003171")[0].amount is None


def test_frame_sequence_must_include_cancel_and_reopen(tmp_path):
    steps = [
        "book",
        "choice",
        "listed",
        "armed",
        "suggested",
        "cancelled",
        "listed",
        "armed",
        "repeated",
        "lookup",
        "difference",
        "unrelated",
        "withheld",
        "blocked",
        "again",
        "income",
        "matched",
    ]
    events = []
    route = {
        "width": 892,
        "height": 832,
        "events": events,
        "transport": "Win32",
        "print_window": 1,
        "wm_printclient": len(steps) - 1,
    }
    for index, stage in enumerate(steps):
        name = f"{index:02}-{stage}.png"
        (tmp_path / name).write_bytes(
            b"\x89PNG\r\n\x1a\n" + bytes(8) + struct.pack(">II", 892, 832)
        )
        events.append(
            {
                "ms": index * 100,
                "kind": "frame",
                "detail": {"file": name, "stage": stage},
            }
        )
    assert len(evidence(tmp_path, route)) == 64
    with pytest.raises(ValueError):
        evidence(tmp_path, {**route, "print_window": 0})
    events[5], events[6] = events[6], events[5]
    with pytest.raises(ValueError):
        evidence(tmp_path, route)
