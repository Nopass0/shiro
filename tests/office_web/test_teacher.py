"""Label-only API and unassisted raw controls, using no browser or imaging library."""

from __future__ import annotations

import json
import struct
import tempfile
import unittest
import zlib
from pathlib import Path

from bench.office_web import Teacher
from bench.office_web.loop import Trace, parse_action
from bench.office_web.teacher import FIELDS, PNG, Recorder


def fixture():
    """Generate a 5x4 RGB pixel array and a real, self-contained tiny PNG."""

    def chunk(name, data):
        return (
            struct.pack(">I", len(data))
            + name
            + data
            + struct.pack(">I", zlib.crc32(name + data))
        )

    return (
        PNG
        + chunk(b"IHDR", struct.pack(">IIBBBBB", 5, 4, 8, 2, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(bytes((1 + 5 * 3) * 4)))
        + chunk(b"IEND", b"")
    )


class Labels(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "trace"
        self.png = fixture()

    def test_plain_text_and_visible_point(self):
        observed = []
        recorder = Recorder(self.path, observed.append)
        recorder.emit(
            self.png, 5, 4, "Открой письмо.", "click", point=(3, 2), box=(1, 1, 4, 3)
        )
        recorder.emit(
            self.png,
            5,
            4,
            "Прокрути письма вниз.",
            "scroll",
            point=(1, 2),
            box=(0, 0, 5, 4),
            value=56,
        )
        recorder.emit(self.png, 5, 4, "Введи название.", "type", value="Ирис")
        recorder.emit(self.png, 5, 4, "Перейди к соседнему полю.", "key", value="Tab")
        data = Teacher(self.path)
        self.assertEqual(len(list(data.clicks())), 1)
        for a, b in zip(observed, data, strict=True):
            self.assertEqual(a.record(), b.record())
            self.assertEqual(a.png(), b.png())
            self.assertEqual(b.record().keys(), FIELDS)
        self.assertEqual(
            sum(p.stat().st_size for p in self.path.iterdir()), recorder.size
        )
        with self.assertRaises(FileExistsError):
            Recorder(self.path)

    def test_corrupt_or_extra_labels_are_refused(self):
        recorder = Recorder(self.path)
        with self.assertRaises(ValueError):
            recorder.emit(self.png, 4, 4, "Введи слово.", "type", value="Ирис")
        with self.assertRaises(ValueError):
            recorder.emit(
                self.png,
                5,
                4,
                "Открой письмо.",
                "click",
                point=(5, 2),
                box=(1, 1, 4, 3),
            )
        step = recorder.emit(self.png, 5, 4, "Введи слово.", "type", value="Ирис")
        content = step.record()
        path = self.path / "steps.jsonl"
        for extra in (
            {"selector": "input"},
            {"image": "../a.png"},
            {"point": [4, 4]},
            {"action": "unknown"},
        ):
            path.write_text(json.dumps(content | extra), encoding="utf-8")
            with self.assertRaises(ValueError):
                list(Teacher(self.path))

    def test_private_trace_has_no_reference_action(self):
        writer = Trace(self.path)
        data = {"action": "click", "x": 2, "y": 1}
        writer.add(self.png, data)
        line = json.loads((self.path / "actions.jsonl").read_text(encoding="utf-8"))
        self.assertEqual(line, {"image": "0001.png", **data})
        self.assertFalse((self.path / "steps.jsonl").exists())

    def test_raw_controls_need_no_screen(self):
        mouse = {"action": "mouse", "x": 0, "y": 0}
        self.assertEqual(
            parse_action(mouse, 100, 100), {"action": "click", "x": 0, "y": 0}
        )
        self.assertEqual(
            parse_action({"action": "keys", "key": "Shift+Tab"}, 100, 100)["key"],
            "Shift+Tab",
        )
        for data in (
            mouse | {"x": -1},
            mouse | {"x": True},
            mouse | {"x": 100},
            mouse | {"y": "1"},
            mouse | {"action": "scroll", "dy": 0},
            {"action": "type", "text": "x" * 301},
            {"action": "key", "key": "Control+l"},
            {"action": "goto", "url": "https://office.invalid"},
        ):
            with self.assertRaises((ValueError, TypeError)):
                parse_action(data, 100, 100)
