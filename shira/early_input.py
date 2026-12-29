"""One pending CPU prefill for the current microphone turn.

The planner is the only owner of llama.cpp. The I/O thread never calls it.
A regular request preempts prefill. No text, decisions or events may leave
this module. A final answer must traverse the standard router from scratch.
"""

from __future__ import annotations

import threading
import time

MAX_AGE = 3.5


def turn(value):
    return type(value) is int and 0 < value < 2**64


class Hearing:
    def __init__(self):
        self._lock = threading.Lock()
        self._revision = 0
        self._pending = None
        self._active = None

    def invalidate(self):
        with self._lock:
            self._revision += 1
            self._pending = None
            self._active = None

    def offer(self, generation, serial, text):
        if (
            not turn(generation)
            or not turn(serial)
            or not isinstance(text, str)
            or not 26 <= len(text) <= 160
            or len(text.split()) < 4
            or not text.replace(" ", "").isalpha()
        ):
            return False
        with self._lock:
            self._revision += 1
            self._active = None
            self._pending = (self._revision, generation, serial, time.monotonic(), text)
        return True

    def drop_old(self, model):
        with self._lock:
            if (
                self._active is not None
                and time.monotonic() - self._active[2] < MAX_AGE
            ):
                return
            self._active = None
        if model is not None:
            model.discard_heard()

    def run(self, model, cancel):
        with self._lock:
            job = self._pending
            self._pending = None
        if not job or not model:
            return
        revision, generation, serial, start, text = job

        def abort():
            return (
                self._revision != revision
                or cancel()
                or time.monotonic() - start > 1.25
            )

        if abort():
            return
        model.discard_heard()
        try:
            if not model.hear(text, abort):
                return
            with self._lock:
                if self._revision == revision and time.monotonic() - start < MAX_AGE:
                    self._active = (generation, serial, start)
                    return
        except (MemoryError, RuntimeError, ValueError, OSError):
            # Regular handling is independent of this optional optimization.
            pass
        model.discard_heard()

    def begin(self, model, request):
        # Even an exact token prefix may only be offered to the same turn.
        with self._lock:
            active = self._active
            self._active = None
        if not model:
            return
        if (
            active is not None
            and request.get("cmd") == "ask"
            and not request.get("demo")
            and "screen" not in request
            and turn(request.get("speech_generation"))
            and turn(request.get("speech_turn"))
            and active[:2] == (request["speech_generation"], request["speech_turn"])
            and time.monotonic() - active[2] < MAX_AGE
        ):
            return
        model.discard_heard()
