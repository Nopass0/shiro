"""Optional per-session sound examples. No disk storage, labels, transcript or actions."""

from __future__ import annotations

import queue
import threading

import numpy as np

from .known_sound import LEARN, PACKET, Head, Stream, enroll


class Memory:
    def __init__(self, path, emit):
        self.path, self.emit = path, emit
        self.model = None
        self.saved = [None] * 3
        self.guard = threading.Lock()
        self.allowed = None
        self.job = None
        self.learn = None
        self.monitor = None
        self.fill = 0

    def status(self, job, kind):
        gen, nonce, slot, src, _ = job
        out = {
            "event": "familiar",
            "generation": gen,
            "nonce": nonce,
            "slot": slot,
            "source": src,
            "kind": kind,
            "saved": [s is not None for s in self.saved],
        }
        if kind == "record":
            out["frames"] = self.fill
        self.emit(out)

    def release(self):
        if self.learn is not None:
            self.learn.fill(0)
        if self.monitor is not None:
            self.monitor.buffer.fill(0)
            self.monitor.history.fill(0)
        self.job = self.monitor = self.learn = None
        self.fill = 0

    def start(self, job):
        self.release()
        if job is None:
            return
        _, _, slot, _, op = job
        if op in ("forget", "stop"):
            self.status(job, "idle")
            return
        if op == "record" and self.saved[slot] is not None:
            self.status(job, "occupied")
            return
        if not self.model:
            self.model = Head(self.path)
        if op == "record":
            self.learn = np.zeros(LEARN * PACKET, "<i2")
        elif op == "listen" and (ref := self.saved[slot]) is not None:
            self.monitor = Stream(ref, self.model)
        else:
            self.status(job, "empty")
            return
        self.job = job
        self.status(job, op)

    def step(self, job, frame, muted):
        if self.job != job:
            return
        if self.learn is not None:
            # Never enroll the assistant's own playback.
            if muted:
                self.release()
                self.status(job, "playback")
                return
            self.learn[self.fill * PACKET : (self.fill + 1) * PACKET] = frame
            self.fill += 1
            if self.fill == LEARN:
                sig = enroll(self.learn)
                self.release()
                with self.guard:
                    if self.allowed != job:
                        return
                    if self.saved[job[2]] is not None:
                        result = "occupied"
                    elif sig is not None:
                        self.saved[job[2]] = sig
                        result = "stored"
                    else:
                        result = "quiet"
                self.status(job, result)
            elif self.fill % 8 == 0:
                self.status(job, "record")
        elif self.monitor is not None:
            if muted:
                if self.monitor.elapsed:
                    self.monitor = Stream(self.monitor.ref, self.model)
                return
            score = self.monitor.step(frame)
            if score is not None and score >= self.model.cut:
                self.release()
                self.status(job, "match")

    def close(self):
        self.release()
        self.saved = [None] * 3


class Lane:
    """Only the NDJSON input thread enqueues audio and controls. One consumer."""

    def __init__(self, path, emit):
        self.emit = emit
        self.memory = Memory(path, self._report)
        self.jobs = queue.Queue(14)
        self.thread = None
        self.current = None
        self.feeding = False
        self.last = 0

    def _report(self, item):
        with self.memory.guard:
            job = self.current
            if not job or job[:2] != (item["generation"], item["nonce"]):
                return
            if item["kind"] not in ("record", "listen"):
                self.feeding = False
        self.emit(item)

    def _discard(self):
        while True:
            try:
                self.jobs.get_nowait()
            except queue.Empty:
                break

    def reset(self, generation=None, nonce=None):
        # Linearize the new stream with the final enrollment commit. A late
        # stored/idle can be dropped safely because this snapshot supersedes it.
        self.feeding = False
        with self.memory.guard:
            self.current = self.memory.allowed = None
            saved = [s is not None for s in self.memory.saved]
        self._discard()
        if self.thread:
            self.jobs.put_nowait(("start", None, None, False))
        if (
            type(generation) is int
            and 0 <= generation < 2**64
            and type(nonce) is int
            and self.last < nonce < 2**63
        ):
            self.last = nonce
            self.emit(
                {
                    "event": "familiar",
                    "kind": "snapshot",
                    "generation": generation,
                    "nonce": nonce,
                    "saved": saved,
                }
            )

    def control(self, obj, active):
        n, slot, source, action = (
            obj.get(k) for k in ("nonce", "slot", "source", "action")
        )
        if (
            (not active and action not in ("stop", "forget"))
            or type(obj.get("generation")) is not int
            or active != obj.get("generation")
            or type(n) is not int
            or not self.last < n < 2**63
            or type(slot) is not int
            or not 0 <= slot < 3
            or source not in ("mic", "desktop")
            or action not in ("record", "listen", "forget", "stop")
        ):
            return
        self.last = n
        self.feeding = False
        with self.memory.guard:
            self.current = self.memory.allowed = (active, n, slot, source, action)
            if action == "forget":
                self.memory.saved[slot] = None
        self._discard()
        if self.thread is None:
            self.thread = threading.Thread(target=self._run, daemon=True, name="signal")
            self.thread.start()
        self.feeding = action in ("record", "listen")
        self.jobs.put_nowait(("start", self.current, None, False))

    def packet(self, source, pcm, muted):
        job = self.current
        if not self.feeding or not job or job[3] != source:
            return
        try:
            self.jobs.put_nowait(("audio", job, pcm, muted))
        except queue.Full:
            self.interrupt()

    def interrupt(self):
        # Never join two disconnected parts of a signal or block ASR.
        if self.current and self.feeding:
            self.feeding = False
            with self.memory.guard:
                self.memory.allowed = None
            self._discard()
            self.jobs.put_nowait(("gap", self.current, None, False))

    def _run(self):
        try:
            while True:
                op, job, frame, muted = self.jobs.get()
                if op == "close":
                    break
                try:
                    if op == "start":
                        self.memory.start(job)
                    elif op == "gap":
                        self.memory.release()
                        self.memory.status(job, "gap")
                    else:
                        self.memory.step(job, frame, muted)
                except (
                    ValueError,
                    OSError,
                    TypeError,
                    KeyError,
                    IndexError,
                    ArithmeticError,
                ):
                    self.memory.release()
                    if job:
                        self.memory.status(job, "failed")
                finally:
                    frame = None
        finally:
            self.memory.close()

    def close(self):
        self.reset()
        if self.thread:
            self.jobs.put_nowait(("close", None, None, False))
            self.thread.join(2)
