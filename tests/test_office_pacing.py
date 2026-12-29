"""Проверка данных для честного парного сравнения темпа."""

import json
from pathlib import Path

import pytest

from bench import office_pacing


def trial(root: Path, monkeypatch, *, altered=False, short=False):
    completed = {
        "browser": {
            "system": "example",
            "browser": "browser",
            "seed": 0,
            "frames": 4,
            "actions": {"click": 3},
            "checks": 10,
            "corrected": 1,
            "frames_sha256": "record",
            "elapsed_ms": 2100,
            "handoff_ms": 2,
        },
        "client": {"frames_sha256": "extra", "elapsed_ms": 70, "guided": True},
        "source": {},
        "products": {},
        "elapsed_ms": 2172,
    }
    monkeypatch.setattr(office_pacing, "verify", lambda folder: completed)
    pair = (root / "one", root / "two")
    for n, folder in enumerate(pair):
        data = {
            "rapid": bool(n),
            "delay_ms": 50 if n else 320,
            "repeat_captures": n,
            "capture_ms": [330] * 4,
            "elapsed_ms": [50] * 4,
            "gate_ms": [50] * (2 if short else 3),
            "dispatch_ms": [15] * 3,
        }
        (folder / "Кадры").mkdir(parents=True)
        (folder / "Кадры" / "actions.jsonl").write_bytes(
            b"click" if not n or not altered else b"other"
        )
        (folder / "Проверка.json").write_text(json.dumps(data), encoding="utf-8")
    return pair


def test_equal_commands_and_balanced_measurements_required(tmp_path, monkeypatch):
    pair = trial(tmp_path, monkeypatch)
    report = office_pacing.compare(pair)
    assert report["runs"][1]["phases_ms"]["capture"] == 1320
    assert report["mean"]["rapid"]["client_ms"] == 70
    with pytest.raises(ValueError, match="равные серии"):
        office_pacing.compare([pair[0]])


@pytest.mark.parametrize("short", [False, True])
def test_refuses_changed_command_log_or_missing_echo(tmp_path, monkeypatch, short):
    pair = trial(tmp_path, monkeypatch, altered=not short, short=short)
    with pytest.raises(
        ValueError, match="Неполные" if short else "Различаются команды"
    ):
        office_pacing.compare(pair)
