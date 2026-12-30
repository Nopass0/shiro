"""Private local audio bridge. Binary PCM in bounded, UTF-8 NDJSON envelopes."""

from __future__ import annotations

import argparse
import base64
import json
import os
import queue
import sys
import threading
import time
from pathlib import Path

import numpy as np

from .continuation import ChatPause
from .duplex import BLOCK, Decoder, Front
from .events import SoundScene
from .hearing import Listener
from .playout import Lead, cpu_budget, voice_pools
from .speech import Voice
from .turn_end import BEACONS, Endpoint, quick_stop

LAB_PLAYBACK = os.environ.get("SHIRO_LAB_PLAYBACK") == "1"


def decode(encoded):
    if not isinstance(encoded, str) or len(encoded) > 1500:
        raise ValueError("bad packet")
    x = np.frombuffer(base64.b64decode(encoded, validate=True), "<i2")
    if len(x) != BLOCK:
        raise ValueError("unexpected frame length")
    return x


class Audio:
    def __init__(self, base, models, emit):
        self.emit = emit
        self.base = base
        self.models = models
        self.syn = queue.Queue(6)
        self.asr = queue.Queue(18)
        self.scene = queue.Queue(6)
        self.familiar = None
        self.closed = False
        self.current = 0
        self.generation = 0
        self.speech_sequence = 0
        self.listen_id = 0
        self.race = 0
        self.endpoint = Endpoint()
        self.early_stop = False
        self.support = False
        self.document = False
        self.row = False
        self.form = None
        self.pointer = 0
        self.pause = ChatPause()
        self.pause_lock = threading.RLock()
        self.front = None
        self.min_id = 0
        self.last_code = {}
        self.threads = []
        for name, handler in [
            ("speech", self.produce),
            ("listening", self.transcribe),
            ("scene", self.classify),
        ]:
            t = threading.Thread(target=self.task, args=(name, handler), daemon=True)
            t.start()
            self.threads.append(t)

    def task(self, name, handler):
        try:
            handler()
        except Exception as error:  # noqa: BLE001 - isolate device workers
            self.emit({"event": "error", "part": name, "reason": type(error).__name__})

    def report(self, item):
        with self.pause_lock:
            if item.get("id", self.min_id) < self.min_id or not self.listen_id:
                return
            events = (item,)
            if (item.get("event") not in ("dictated", "pointed") and self.front is not None and self.support
                    and not self.race and not getattr(self, "document", False)):
                events = self.pause.route(item, self.front.frames["mic"])
            for event in events:
                self.emit(dict(**event, generation=self.listen_id))

    def advance_pause(self, *, flush=False):
        if self.pause.pending is not None:
            with self.pause_lock:
                if (
                    self.front is not None
                    and self.listen_id
                    and self.support
                    and not self.race
                ):
                    for event in self.pause.tick(self.front.frames["mic"], flush=flush):
                        self.emit(dict(**event, generation=self.listen_id))
                else:
                    self.pause.clear()

    def request(self, obj):
        op = obj["cmd"]
        if op == "warm":
            if (self.base / "mel").is_dir() and not self.current:
                self.syn.put_nowait(
                    (
                        0,
                        self.generation,
                        None,
                        "neutral",
                        1.0,
                        True,
                        0.0,
                        None,
                        "auto",
                        None,
                        None,
                    )
                )
        elif op == "familiar":
            if getattr(self, "familiar", None) is None:
                from .familiar import Lane
                self.familiar = Lane(self.models / "known_audio.npz", self.emit)
            self.familiar.control(obj, self.listen_id)
        elif op == "race":
            serial = obj.get("serial")
            if (
                self.listen_id
                and self.listen_id == obj.get("generation")
                and type(serial) is int
                and 0 <= serial < 2**63
            ):
                with self.pause_lock:
                    if serial != self.race:
                        self.pause.clear()
                        if getattr(self, "endpoint", None):
                            self.endpoint.clear()
                    self.race = serial
                    self.early_stop = bool(serial & BEACONS) and obj.get("early_stop") is True
                    self.pointer = 0
                    self.form = None
                    self.row = False
        elif op == "form":
            if self.listen_id and obj.get("generation") == self.listen_id:
                from .slot_ear import fields

                with self.pause_lock:
                    self.form = None
                    nonce = obj.get("nonce")
                    labels = fields(obj.get("fields"))
                    if (
                        type(nonce) is int and 0 < nonce < 2**63 and labels
                        and not self.race and not self.support and not self.row and not getattr(self, "pointer", 0)
                        and self.front is not None and not self.front.active
                    ):
                        single = obj.get("single", False)
                        if single is False:
                            self.form = ("form", nonce, labels)
                        elif single is True and len(labels)==1 and labels[0] in ("имя","город"):
                            self.form = ("single", nonce, labels)
        elif op == "support":
            if self.listen_id and obj.get("generation") == self.listen_id:
                with self.pause_lock:
                    doc = obj.get("chat") is True and obj.get("document") is True
                    if self.support != (obj.get("chat") is True) or doc != getattr(self, "document", False):
                        self.pause.clear()
                    self.support = obj.get("chat") is True
                    self.document = doc
                    self.form = None
                    self.row = obj.get("row") is True and not (self.support or self.race)
                    nonce = obj.get("pointer")
                    self.pointer = (
                        nonce if type(nonce) is int and 0 < nonce < 2**64
                        and not (self.support or self.race or self.row) else 0
                    )
        elif op == "setup":
            with self.pause_lock:
                self.pause.clear()
                self.support = obj.get("chat") is True
                self.document = False
                self.row = False
                self.race = 0
                self.listen_id = int(obj.get("generation", 0))
                if self.front is not None:
                    self.min_id = self.front.serial + 1
            if self.listen_id and self.front is None:
                self.front = Front(
                    self.base,
                    self.models,
                    self.report,
                    self.queue_asr,
                    self.queue_event,
                )
            self.cancel_input(obj.get("signal_nonce"))
            if self.listen_id:
                # Do not open a device before the recognizer can consume its first
                # frames. Loading the graph can outlast a complete short question.
                self.queue_asr(("prime", self.front.serial, self.listen_id))
            else:
                self.emit({"event": "ready", "generation": 0})
        elif op == "frame":
            if not self.listen_id or self.listen_id != int(obj.get("generation", 0)):
                return
            x = decode(obj.get("pcm"))
            ref = decode(obj["ref"]) if "ref" in obj else None
            self.front.packet(
                x, ref, obj.get("source", "mic"), bool(obj.get("playing"))
            )
            lane = getattr(self, "familiar", None)
            if lane and lane.feeding:
                source = obj.get("source", "mic")
                window = self.front.ring[source]
                if window:
                    muted = bool(obj.get("playing")) or (
                        source == "mic" and (self.front.play_ttl or self.front.echo_ttl)
                    )
                    lane.packet(source, window[-1], bool(muted))
                else:
                    lane.interrupt()
            if obj.get("source", "mic") == "mic":
                if getattr(self, "early_stop", False) and self.race & BEACONS:
                    self.try_endpoint()
                self.advance_pause()
                # Audio thread progress only. The main window never sees
                # these packets and receives neither PCM nor user text.
                seq = obj.get("sequence")
                if type(seq) is int and 0 < seq < 2**63 and (
                    obj.get("playing") is True or seq % 2 == 0
                ):
                    self.emit({"event": "mic_progress", "generation": self.listen_id, "id": seq})
        elif op == "flush":
            if self.front:
                self.front.end()
                if self.listen_id:
                    self.queue_asr(("seal", self.front.serial, self.listen_id))
        elif op == "input_reset":
            self.cancel_input(obj.get("signal_nonce"))
        elif op in ("speak", "cancel"):
            token = int(obj["token"])
            if op == "cancel" or self.current != token:
                self.generation += 1
                self.current = token
                self.drain(self.syn)
            if op == "speak":
                # Count requests before validation/enqueue. A dropped or
                # malformed fragment must not connect its two neighbours.
                self.speech_sequence += 1
                txt = str(obj.get("text", ""))[:1500]
                if not txt:
                    raise ValueError("empty request")
                self.syn.put_nowait(
                    (
                        token,
                        self.generation,
                        txt,
                        str(obj.get("style", "neutral")),
                        float(obj.get("rate", 1)),
                        bool(obj.get("last", True)),
                        obj.get("tone", 0.0),
                        obj.get("expression"),
                        str(obj.get("mode", "auto")),
                        obj.get("gesture"),
                        self.speech_sequence,
                    )
                )
        else:
            raise ValueError("unexpected command")

    @staticmethod
    def drain(q):
        while True:
            try:
                q.get_nowait()
            except queue.Empty:
                break

    def cancel_input(self, signal_nonce=None):
        if getattr(self, "familiar", None):
            self.familiar.reset(self.listen_id, signal_nonce)
        self.drain(self.asr)
        self.drain(self.scene)
        with self.pause_lock:
            self.pause.clear()
            self.row = False
            self.form = None
            self.pointer = 0
            if self.front:
                self.front.cancel()
                self.min_id = self.front.serial
        self.queue_event("reset", None)

    def queue_asr(self, item):
        if item[0] == "start":
            if self.race:
                item = (item[0], item[1], self.race)
            elif self.support:
                item = (item[0], item[1], "document" if getattr(self,"document", False) else "chat")
            elif getattr(self, "row", False):
                item = (item[0], item[1], "row")
            elif getattr(self, "pointer", 0):
                item = (item[0], item[1], ("point", self.pointer, ()))
            elif getattr(self, "form", None) is not None:
                item = (item[0], item[1], self.form)
            self.form = None
            self.row = False
        try:
            self.asr.put_nowait(item)
        except queue.Full:
            self.drain(self.asr)
            with self.pause_lock:
                # reset() advances serial. The event belongs to the interrupted
                # turn, even if setup or a new utterance reaches Rust first.
                generation, turn = self.listen_id, self.front.serial
                self.pause.clear()
                self.row = False
                self.pointer = 0
                self.form = None
                self.front.reset()
                self.min_id = self.front.serial
                self.asr.put_nowait(("reset", self.min_id, None))
            self.emit({"event": "overrun", "part": "listening", "generation": generation, "id": turn})

    def try_endpoint(self):
        job = self.endpoint.capture(self.front, self.race, self.listen_id)
        if LAB_PLAYBACK and self.front.active and 6 <= self.front.duration <= 10:
            print(
                "stop-lab", "packet", self.front.serial, self.front.duration,
                len(self.front.wave), self.front.echo_ttl, round(self.front.last_prob, 2),
                self.endpoint.hints.weak, self.endpoint.candidate, bool(job), self.asr.qsize(),
                file=sys.stderr, flush=True,
            )
        if job is not None and self.asr.qsize() <= 1:
            # Never evict real speech or block the capture thread.
            try:
                self.asr.put_nowait(job)
            except queue.Full:
                pass

    def speculative_stop(self, dec, job):
        _, serial, (race, generation, blocks, tail) = job

        def current():
            return (
                generation != 0 and self.listen_id == generation
                and self.early_stop and race & BEACONS and self.race == race == dec.race
                and serial >= self.min_id and serial == dec.serial
                and self.front is not None and self.front.serial == serial
                and self.front.active and not self.front.trigger
                and dec.net.frames == blocks and blocks in (2, 3)
            )

        with self.pause_lock:
            if LAB_PLAYBACK:
                print("stop-lab", "valid", serial, blocks, dec.net.frames, current(),
                      file=sys.stderr, flush=True)
            if not current():
                return
        try:
            stop = quick_stop(dec.net, tail)
            if LAB_PLAYBACK:
                print("stop-lab", "decision", serial, len(tail), stop, current(),
                      file=sys.stderr, flush=True)
        except Exception:  # noqa: BLE001 - a failed optional probe must not kill the decoder
            return
        if stop:
            with self.pause_lock:
                if current():
                    self.report({"event": "race_brake", "id": serial, "race": race})

    def queue_event(self, source, clip):
        if self.scene.full():
            try:
                self.scene.get_nowait()
            except queue.Empty:
                pass
        ordinal = self.front.frames[source] if source != "reset" and self.front else 0
        serial = self.front.scene_epoch if self.front else 0
        self.scene.put_nowait((self.listen_id, serial, source, ordinal, clip))

    def transcribe(self):
        dec = None
        while not self.closed:
            job = self.asr.get()
            if job is None:
                break
            if dec is None:
                if job[0] == "reset" and not self.listen_id:
                    continue
                ear = None
                path = self.models / "race_ear.npz"
                if path.is_file():
                    from .race_ear import RaceEar

                    try:
                        ear = RaceEar(path)
                        queries = path.with_name("race_query.npz")
                        if queries.is_file():
                            from .race_query import QueryHead

                            ear.queries = QueryHead(queries)
                    except (ValueError, KeyError, OSError):
                        pass
                support = None
                path = self.models / "help_acoustic.npz"
                if path.is_file():
                    from .help_acoustic import Acoustic

                    try:
                        support = Acoustic(path)
                    except (ValueError, KeyError, OSError, EOFError):
                        pass
                readback = None
                path = self.models / "slot_ear.npz"
                if path.is_file():
                    from .slot_ear import Readback

                    try:
                        readback = Readback(path)
                    except (ValueError, KeyError, OSError, EOFError):
                        pass
                one_value = None
                path = self.models / "one_value.npz"
                if path.is_file():
                    from .one_value import OneValue

                    try:
                        one_value = OneValue(path, self.models / "slot_words.tsv")
                    except (ValueError, KeyError, OSError, EOFError):
                        pass
                from .draft_intent import FILENAME, Intent

                draft_intent = None
                path = self.models / FILENAME
                if path.is_file():
                    try:
                        draft_intent = Intent(path)
                    except (ValueError, KeyError, OSError, EOFError):
                        pass
                dec = Decoder(
                    Listener(
                        self.base,
                        threads=voice_pools(cpu_budget())[0],
                        with_events=False,
                    ),
                    self.report,
                    ear,
                    support,
                    readback,
                    one_value,
                    draft_intent,
                )
            if job[0] == "seal":
                if job[2] == self.listen_id and job[1] >= self.min_id:
                    self.advance_pause(flush=True)
                continue
            if job[0] == "prime":
                if job[2] == self.listen_id and job[1] >= self.min_id:
                    self.emit({"event": "ready", "generation": job[2]})
                continue
            if job[0] == "peek":
                self.speculative_stop(dec, job)
                continue
            dec.consume(job)

    def classify(self):
        scene = None
        last = {}
        while not self.closed:
            job = self.scene.get()
            if job is None:
                break
            generation, serial, source, ordinal, x = job
            if generation != self.listen_id or (
                self.front and serial != self.front.scene_epoch
            ):
                continue
            if source == "reset":
                last.clear()
                if scene:
                    scene.reset()
                continue
            if scene is None:
                scene = SoundScene(self.base, self.models)
            # Queue overflow, a long silence or a restart break the causal
            # history for this one input, even if a reset job was evicted.
            if last.get(source) != (generation, serial, ordinal - 10):
                scene.history[source].clear()
            last[source] = generation, serial, ordinal
            event = scene.analyze(x, source)
            if generation == self.listen_id and (
                not self.front or serial == self.front.scene_epoch
            ):
                self.emit(dict(event="sound", generation=generation, **event))

    def produce(self):
        voice = None
        budget = cpu_budget()
        asr_threads, threads = voice_pools(budget)
        lead = Lead()
        gesture_lead = Lead()
        # Punctuation and two prosody values survive a successful partial request.
        # A generation change invalidates this even on reuse of the same token.
        carry = None
        while not self.closed:
            job = self.syn.get()
            if job is None:
                break
            (
                token,
                generation,
                text,
                style,
                rate,
                last,
                tone,
                expression,
                mode,
                gesture,
                sequence,
            ) = job
            incoming, carry = carry, None

            def cancelled(generation=generation):
                return self.closed or self.generation != generation

            if cancelled():
                continue
            try:
                if voice is None:
                    if (self.base / "mel").is_dir():
                        from .mel_sampler import DesktopVoice

                        voice = DesktopVoice(self.base, threads=threads)
                        voice.turn_pauses = True
                        self.emit(
                            {
                                "event": "speaker",
                                "identity": voice.identity,
                                "rate": voice.sample_rate,
                                "processor_limit": budget,
                                "voice_threads": threads,
                                "asr_threads": asr_threads,
                            }
                        )
                    else:
                        voice = Voice(self.base, threads=threads)
                        self.emit(
                            {"event": "speaker", "identity": "vits", "rate": 16000}
                        )
                if text is None:
                    continue
                opts = (
                    {}
                    if isinstance(voice, Voice)
                    else {"tone": tone, "expression": expression, "mode": mode}
                )
                started = time.perf_counter()
                previous = None
                longest = 0.0
                hz = getattr(voice, "sample_rate", 16000)
                reserve = gesture_lead if gesture is not None else lead
                ending = marker = None
                if gesture is not None:
                    if not isinstance(gesture, str) or not getattr(
                        voice, "gestures", None
                    ):
                        raise ValueError("unavailable gesture")
                    stream = voice.gesture(
                        gesture,
                        style=style,
                        rate=rate,
                        cancel=cancelled,
                        variant=token % (1 << 64),
                        **opts,
                    )
                else:
                    if opts:
                        if incoming and incoming[:3] == (generation, token, sequence):
                            opts["prior_mark"] = incoming[3]
                            opts["previous"] = incoming[4]
                        if not last:
                            opts["continues"] = True
                            if hz == 24000:
                                from .mel_packet import Ending, terminal

                                marker = terminal(text, mode, expression)
                                if marker is not None:
                                    ending = Ending()
                    stream = voice.stream(
                        text, style=style, rate=rate, cancel=cancelled, **opts
                    )
                for pcm in stream:
                    if cancelled():
                        break
                    now = time.perf_counter()
                    wait = 0
                    if previous is None:
                        if hz == 24000:
                            wait = reserve.suggest(
                                (now - started) * 1000, len(pcm) * 1000 / hz
                            )
                    else:
                        longest = max(longest, (now - previous) * 1000)
                    previous = now
                    self.emit(
                        {
                            "event": "pcm",
                            "token": token,
                            "rate": hz,
                            "reserve_ms": wait,
                            "pcm": base64.b64encode(pcm).decode("ascii"),
                        }
                    )
                    if ending is not None:
                        ending.add(pcm)
                if not cancelled():
                    if hz == 24000:
                        reserve.finish(longest)
                    if last:
                        self.emit({"event": "finished", "token": token})
                    elif previous is not None and ending is not None:
                        carry = (
                            generation,
                            token,
                            sequence + 1,
                            marker,
                            ending.finish(),
                        )
            except Exception as e:  # noqa: BLE001 - allow a fresh request
                self.emit(
                    {
                        "event": "error",
                        "part": "speech",
                        "token": token,
                        "reason": type(e).__name__,
                    }
                )
            finally:
                # In particular, release a cancelled or failed partial before
                # blocking on the next request.
                ending = incoming = None

    def close(self):
        self.closed = True
        if getattr(self, "familiar", None):
            self.familiar.close()
        self.generation += 1
        for q in [self.asr, self.syn, self.scene]:
            self.drain(q)
            q.put_nowait(None)
        for t in self.threads:
            t.join(3)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base", type=Path, default=Path(".local/models"))
    p.add_argument("--models", type=Path, default=Path("models"))
    a = p.parse_args()
    lock = threading.Lock()

    def send(data):
        b = (
            json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
            + "\n"
        ).encode("utf8")
        with lock:
            sys.stdout.buffer.write(b)
            sys.stdout.buffer.flush()

    engine = Audio(a.base, a.models, send)
    try:
        for line in sys.stdin.buffer:
            try:
                if len(line) > 32000:
                    raise ValueError("oversize")
                obj = json.loads(line)
                if obj.get("cmd") == "quit":
                    break
                engine.request(obj)
            except (
                ValueError,
                TypeError,
                KeyError,
                AttributeError,
                queue.Full,
                RuntimeError,
            ) as e:
                send({"event": "error", "part": "control", "reason": type(e).__name__})
    finally:
        engine.close()


if __name__ == "__main__":
    main()
