"""Opt in with OFFICE_WEB_BROWSER=1 with Playwright and local Chromium installed."""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path

from bench.office_web import Teacher
from bench.office_web.browser import run_session
from bench.office_web.loop import run_agent
from bench.office_web.teacher import PNG


def replay_step(step):
    entry = {"action": step.action}
    if step.point:
        entry["x"], entry["y"] = step.point
    if step.action == "scroll":
        entry["dy"] = step.value
    if step.action == "key":
        entry["key"] = step.value
    if step.action == "type":
        entry["text"] = step.value
    return entry


@unittest.skipUnless(os.getenv("OFFICE_WEB_BROWSER") == "1", "optional Chromium test")
class Chromium(unittest.TestCase):
    def test_teacher_and_raw_input(self):
        with tempfile.TemporaryDirectory() as parent:
            folder = Path(parent) / "demo"
            scene = {
                "seed": 173,
                "width": 960,
                "height": 700,
                "layout": "right",
                "theme": "indigo",
            }
            logged = []
            result = run_session(
                **scene, keyboard=True, record=folder, on_step=logged.append
            )
            self.assertTrue(result["ok"], result)
            self.assertTrue(result["download_verified"])
            self.assertTrue(all(result["checks"].values()))
            self.assertGreaterEqual(result["actions"]["scroll"], 2)
            self.assertGreaterEqual(result["actions"]["key"], 1)
            self.assertEqual(result["transitions"], 14)
            self.assertEqual(result["issues"], [])
            data = list(Teacher(folder))
            self.assertEqual([s.record() for s in data], [s.record() for s in logged])
            commands = [replay_step(s) for s in data]
            for omit in (False, True):
                with self.subTest(skip_download=omit):
                    controls = commands.copy()
                    if omit:
                        controls.pop(-2)
                    stream = iter(controls)
                    tasks = []

                    def recorded_inputs(png, task, *, tasks=tasks, stream=stream):
                        if not png.startswith(PNG):
                            raise ValueError("Invalid observation")
                        tasks.append(task)
                        return next(stream, {"action": "stop"})

                    trial = run_agent(recorded_inputs, **scene)
                    self.assertIn("Черновик.eml", tasks[0])
                    self.assertFalse(any(tasks[1:]))
                    self.assertEqual(trial["reason"], "stop", trial)
                    self.assertTrue(trial["reviewed"])
                    self.assertTrue(all(trial["checks"].values()))
                    self.assertEqual(trial["steps"], len(controls))
                    self.assertEqual(trial["steps"] + 1, trial["frames"])
                    self.assertEqual(trial["events"], result["events"])
                    self.assertEqual(trial["ok"], not omit)
                    self.assertEqual(trial["download_verified"], not omit)

    def test_miss_is_sent_only_in_unassisted_mode(self):
        oracle = run_session(policy=lambda _png, _cue: (0, 0))
        self.assertFalse(oracle["ok"])
        self.assertEqual(oracle["points"], 0)
        self.assertEqual(oracle["events"], [])
        actions = iter(
            [
                {"action": "click", "x": 0, "y": 0},
                {"action": "key", "key": "/"},
                {"action": "type", "text": "Нет такого проекта"},
            ]
        )
        with tempfile.TemporaryDirectory() as parent:
            trace = Path(parent) / "agent"
            result = run_agent(
                lambda *_: next(actions, {"action": "stop"}), record=trace
            )
            self.assertFalse(result["ok"])
            self.assertEqual(result["steps"], 3)
            self.assertEqual(result["reason"], "stop")
            self.assertEqual(result["events"], [])
            rows = (trace / "actions.jsonl").read_text(encoding="utf-8").splitlines()
            self.assertEqual(
                json.loads(rows[0]),
                {"image": "0001.png", "action": "click", "x": 0, "y": 0},
            )
            self.assertNotEqual(
                (trace / "0001.png").read_bytes(), (trace / "0004.png").read_bytes()
            )

    def test_limits(self):
        result = run_agent(lambda *_: {"action": "key", "key": "Tab"}, max_steps=2)
        self.assertEqual(result["reason"], "max_steps")
        self.assertFalse(result["ok"])
        self.assertEqual(result["steps"], 2)
        result = run_agent(lambda *_: {"action": "stop"}, max_seconds=0.001)
        self.assertEqual(result["reason"], "timeout")
        self.assertFalse(result["ok"])
        self.assertEqual(result["steps"], 0)
        result = run_agent(lambda *_: {"action": "click", "x": 5000, "y": 0})
        self.assertEqual(result["reason"], "invalid_action")
        self.assertFalse(result["ok"])
        self.assertEqual(result["steps"], 0)
