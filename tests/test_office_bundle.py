"""Подмена входов и квитанций не должна давать положительный итог."""

import pytest

from bench.office_receipt import bundle as b


def test_preparation_is_local_exclusive_and_reproducible(tmp_path):
    first = tmp_path / "alpha"
    second = tmp_path / "beta"
    b.prepare(first, 10)
    b.prepare(second, 10)
    assert b.inputs() == {p.name: p.read_bytes() for p in (first / b.GROUP).iterdir()}
    assert (first / "inputs.json").read_bytes() == (second / "inputs.json").read_bytes()
    with pytest.raises(FileExistsError):
        b.prepare(first, 11)
    assert not (first / b.GROUP / b.RESULT).exists()


@pytest.mark.parametrize("wrong", [b.INBOX, "Восток.xlsx", "Восток новый.eml"])
def test_even_nonselected_inputs_remain_unchanged(tmp_path, wrong):
    folder = tmp_path / "test"
    b.prepare(folder, 10)
    location = folder / b.GROUP
    result = location / b.RESULT
    result.mkdir()
    for name in b.OUTPUT:
        (result / name).touch()
    data = (location / wrong).read_bytes()
    (location / wrong).write_bytes(data[:-1] + b"+")
    with pytest.raises(ValueError, match="Изменён один из исходников"):
        b.audit(folder)


def stream(tmp_path):
    folder = tmp_path / "voice"
    folder.mkdir()
    events = [
        {
            "kind": "voice",
            "detail": {"event": "speaker", "identity": "sample", "rate": 24000},
        }
    ]
    for i, (name, text) in enumerate(b.PHRASES.items()):
        data = b"\x00\x06" * 4800
        (folder / f"{name}.pcm").write_bytes(data)
        events.append(
            {
                "kind": "spoken",
                "ms": i * 1000 + 901,
                "detail": {
                    "stage": name,
                    "text": text,
                    "start_ms": i * 1000 + 1,
                    "sha256": b.digest(data),
                    "rendered": 4800,
                    "samples": 4800,
                    "frames": [[10.0, 4800, 0]],
                    "empty_callbacks": 0,
                    "late_us": 400,
                    "callback_ms": 14,
                },
            }
        )
    return {"events": events}


def test_recorded_announcement_must_match_the_fixture_version(tmp_path):
    route = stream(tmp_path)
    with pytest.raises(ValueError):
        b.speech(tmp_path, route, "sample", marker=b.PREVIOUS_MARK)
    route["events"][3]["detail"]["text"] = "Суммы в отчёте совпали."
    with pytest.raises(ValueError):
        b.speech(tmp_path, route, "sample")
    assert len(b.speech(tmp_path, route, "sample", marker=b.PREVIOUS_MARK)) == 6
    with pytest.raises(ValueError):
        b.speech(tmp_path, route, "sample", marker=b"other")


@pytest.mark.parametrize("bad", ["pcm", "order", "voice", "command", "length", "time"])
def test_speaker_validation_rejects_altered_outputs(tmp_path, bad):
    route = stream(tmp_path)
    assert len(b.speech(tmp_path, route, "sample")) == 6
    events = route["events"]
    if bad == "pcm":
        (tmp_path / "voice" / "saved.pcm").write_bytes(bytes(9600))
    elif bad == "order":
        events[-1], events[-2] = events[-2], events[-1]
    elif bad == "voice":
        events[0]["detail"]["identity"] = "vits"
    elif bad == "command":
        events[-1]["detail"]["text"] = "Не для публикации"
    elif bad == "length":
        events[-1]["detail"]["rendered"] = 3600
    elif bad == "time":
        events[-1]["detail"]["callback_ms"] = 2300
    with pytest.raises(ValueError):
        b.speech(tmp_path, route, "sample")
