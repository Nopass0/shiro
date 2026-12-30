"""Live input logic independent of the UI and the main language worker.

One 32 ms packet per call. The main loop MUST NOT wait for ASR, TTS, screen
capture, embeddings or an entire utterance. Queue ownership stays with the
caller for deterministic replay tests.
"""

from __future__ import annotations

from collections import deque

import numpy as np

from .acoustic import WORDS, Activity, Spotter
from .anticipate import GainHint
from .language import clean
from .prefix import Preview
from .room import Paths

BLOCK = 512
RATE = 16000
SILENCE = np.zeros(BLOCK, "<i2")
STOP = {
    "стой",
    "стоп",
    "хватит",
    "остановись",
    "замолчи",
    "прекрати",
    "пауза",
    "отмени",
    "не надо",
    "не делай этого",
    "прервись",
    "все стоп",
    "широ стоп",
    "широ стой",
}


class Front:
    """Maintain pre-roll, segment hands-free speech and route acoustic signals."""

    def __init__(self, base, models, notify, submit, ambient):
        self.vad = Activity(base / "vad.onnx")
        self.spot = Spotter(models / "commands.onnx")
        self.echo = Paths()
        path = models / "preview.npz"
        self.preview = Preview(path) if path.is_file() else None
        hint = models / "anticipate.npz"
        self.gain = GainHint(hint) if hint.is_file() else None
        self.notify = notify
        self.submit = submit
        self.ambient = ambient
        self.serial = 0
        self.scene_epoch = 0
        self.reset()

    def reset(self):
        self.scene_epoch += 1
        self.serial += 1
        self.vad.reset()
        self.spot.reset()
        if self.preview is not None:
            self.preview.reset()
        self.echo.reset()
        if self.gain is not None:
            self.gain.reset()
        self.ring = {source: deque(maxlen=31) for source in ("mic", "desktop")}
        self.frames = {"mic": 0, "desktop": 0}
        self.active = False
        self.positive = 0
        self.quiet = 0
        self.duration = 0
        self.wave = np.empty(0, dtype="<i2")
        self.fast = np.empty(0, dtype="<i2")
        self.last_word = 0
        self.trigger = 0
        self.play_ttl = 0
        self.echo_ttl = 0
        self.last_prob = 0.0

    def cancel(self):
        self.reset()
        self.submit(("reset", self.serial, None))

    def packet(self, pcm, ref=None, source="mic", playing=False):
        if len(pcm) != BLOCK or source not in self.ring:
            raise ValueError("expected a 32 ms frame")
        self.frames[source] += 1
        ref = SILENCE if ref is None else ref
        if len(ref) != BLOCK:
            raise ValueError("reference length")
        if source == "mic":
            x, echo, _score = self.echo.filter(pcm, ref)
            self.play_ttl = 14 if playing else max(0, self.play_ttl - 1)
            self.echo_ttl = 4 if echo else max(0, self.echo_ttl - 1)
        else:
            x, echo = pcm, False
        samples = self.ring[source]
        # Mask the rendered desktop speech in the ring as well as at the
        # inference hop. A future window otherwise still contains our voice.
        samples.append(SILENCE if source == "desktop" and playing else x)
        if (
            len(samples) == 31
            and self.frames[source] % 10 == 1
            and not (source == "desktop" and playing)
        ):
            clip = np.concatenate(samples)[-15600:]
            if np.max(np.abs(clip.astype(np.int32))) > 210:
                self.ambient(source, clip)
        if source == "desktop":
            return
        p = self.vad.probability(SILENCE if echo else x)
        self.last_prob = p
        if echo:
            p = 0.0
        # This branch is a reversible subtitle. It never assigns trigger or
        # enters the stop/decoder path. The last silence packet is excluded.
        if self.preview is not None and not self.trigger and self.duration < 32:
            ending = p < 0.34 and self.quiet >= 10
            proposal = self.preview.push(x, self.active and not ending)
            if proposal:
                word_id, probability = proposal
                self.notify(
                    {
                        "event": "keyword",
                        "id": self.serial,
                        "word": WORDS[word_id],
                        "code": word_id,
                        "confidence": round(probability, 5),
                        "provisional": True,
                    }
                )
        self.fast = np.concatenate([self.fast, x])
        if len(self.fast) >= 1600:
            k, conf = self.spot.push(self.fast[:1600])
            self.fast = self.fast[1600:]
            if conf < 0.92:
                k = 0
            if k == self.last_word and k and self.active and self.trigger == 0:
                self.trigger = k
                self.notify(
                    {
                        "event": "stop" if k == 1 else "keyword",
                        "id": self.serial,
                        "word": WORDS[k],
                        "code": k,
                        "confidence": round(conf, 4),
                    }
                )
            self.last_word = k
        if not self.active:
            self.positive = self.positive + 1 if p > 0.58 else 0
            need = 4 if self.echo_ttl else 3
            if self.positive < need:
                if self.gain is not None and self.gain.push(
                    x, p, echo, self.echo_ttl, _score, ref, playing
                ):
                    self.notify(
                        {
                            "event": "prevoice",
                            "id": self.serial + 1,
                            "frame": self.frames["mic"],
                        }
                    )
                return
            self.serial += 1
            self.active = True
            self.duration = 0
            self.quiet = 0
            self.trigger = 0
            self.notify(
                {
                    "event": "voicing",
                    "id": self.serial,
                    "frame": self.frames["mic"],
                    "overlap": bool(self.play_ttl),
                }
            )
            self.wave = np.concatenate(list(samples)[-14:])
            self.submit(("start", self.serial, None))
        else:
            self.wave = np.concatenate([self.wave, x])
        self.duration += 1
        self.quiet = self.quiet + 1 if p < 0.34 else 0
        while len(self.wave) >= 4800:
            self.submit(("part", self.serial, self.wave[:4800]))
            self.wave = self.wave[4800:]
        if self.quiet >= 11 or self.duration >= 625:
            self.end()

    def end(self):
        if not self.active:
            return
        if len(self.wave):
            self.submit(
                ("part", self.serial, np.pad(self.wave, (0, 4800 - len(self.wave))))
            )
        self.submit(("finish", self.serial, (self.trigger, self.duration >= 625)))
        self.active = False
        self.positive = self.quiet = self.duration = self.trigger = self.last_word = 0
        self.vad.reset()
        self.spot.reset()
        if self.preview is not None:
            self.preview.reset()
        self.wave = np.empty(0, "<i2")
        self.fast = np.empty(0, "<i2")
        self.ring["mic"].clear()
        if self.gain is not None:
            self.gain.reset()


class Decoder:
    def __init__(self, listener, notify, ear=None, support=None, readback=None, one_value=None, draft_intent=None):
        self.net = listener
        self.race = 0
        self.ear = ear
        self.support = support
        self.readback = readback
        self.one_value = one_value
        self.draft_intent = draft_intent
        self.form = None
        self.in_chat = False
        self.in_file = False
        self.in_row = False
        self.notify = notify
        self.serial = None
        self.prev = ""

    def consume(self, job):
        mode, serial, x = job
        if mode in ("start", "reset"):
            self.serial = serial
            self.prev = ""
            self.net.reset()
            self.race = x if mode == "start" and type(x) is int and x > 0 else 0
            self.in_chat = mode == "start" and x == "chat" and self.support is not None
            self.in_file = mode == "start" and x == "document"
            self.in_row = mode == "start" and x == "row"
            self.form = x if mode == "start" and isinstance(x, tuple) and len(x)==3 and x[0] in ("form","single","point") else None
            if self.race and (self.ear is not None or self.race & (1 << 52)):
                self.net.turn_scores = []
            elif self.in_row or self.form:
                # Не более 27 х 10 х 35 float32 для одной приватной диктовки.
                self.net.score_limit = 18 if self.form and self.form[0] == "point" else 27
                self.net.turn_scores = []
            elif self.in_chat or self.in_file:
                self.net.score_limit = 18
                self.net.turn_scores = []
            return
        if serial != self.serial:
            return
        if mode == "part":
            text = self.net.recognize(x)
            if text and text != self.prev:
                if self.form is None:
                    self.notify({"event": "partial", "id": serial, "text": text[:512]})
                if clean(text) in STOP:
                    self.notify(
                        {"event": "stop", "id": serial, "word": text, "code": 1}
                    )
                self.prev = text
            return
        if mode != "finish":
            raise ValueError("unknown stream event")
        key, overlong = x
        # Flush only the remaining receptive field. Virtual tail adds no wall-time silence.
        for _ in range(3):
            self.net.recognize(np.zeros(4800, "<i2"))
            if self.net.quiet >= 21 and self.net.frames >= 5:
                break
        text = self.net.buffer.strip()
        if (
            key in (4, 5, 6, 7, 8, 9)
            and not overlong
            and self.net.frames <= 9
            and len(text.split()) <= 2
            and (
                not text
                or clean(text).replace(" ", "")
                in {
                    "вниз",
                    "вверх",
                    "вперед",
                    "назад",
                    "ввер",
                    "бниз",
                    "внизь",
                    "низ",
                    "вер",
                    "верх",
                    "направо",
                    "налево",
                    "вперет",
                    "азад",
                    "наза",
                    "нис",
                }
            )
        ):
            # No affirmative or state-changing command is promoted here.
            text = WORDS[key]
        if key == 1 or clean(text) in STOP:
            self.notify(
                {"event": "stop", "id": serial, "word": text or "стой", "code": 1}
            )
            self.notify({"event": "ended", "id": serial})
        elif self.form is not None and self.form[0] == "point":
            from .point_speech import reply

            self.notify(reply(serial, self.form[1], text, self.net.turn_scores, overlong))
        elif self.form is not None:
            # Form turns have their own event type. They can never reach the
            # question or action router, including on rejection or a late result.
            mode,nonce,labels=self.form
            head=self.one_value if mode=="single" else self.readback
            reply={"event":"dictated","id":serial,"nonce":nonce}
            if not overlong and head is not None and text:
                try:
                    suggestion=head.suggest(text,labels,self.net.turn_scores)
                    if suggestion is not None:
                        reply.update(suggestion)
                except (ValueError,ArithmeticError,TypeError,IndexError):
                    pass
            self.notify(reply)
        elif overlong:
            self.notify({"event": "incomplete", "id": serial, "text": text[:512]})
        elif text and len(text) > 1 and any(len(w) >= 2 for w in text.split()):
            result = {
                "event": "heard",
                "id": serial,
                "text": text[:1300],
                "code": key if key and clean(text) == WORDS[key] else 0,
            }
            if self.race:
                result["race"] = self.race
                if self.race & (1 << 52):
                    from .beacons_ear import vote as beacon_vote

                    suggestion = None if key else beacon_vote(clean(text), self.net.turn_scores)
                    if suggestion is not None:
                        result["race_vote"] = suggestion
                elif self.ear is not None:
                    from .race_ear import intent
                    from .race_gate import verify

                    vote = verify(
                        self.ear,
                        clean(text),
                        np.concatenate(self.net.turn_scores)
                        if self.net.turn_scores and not key
                        else None,
                    )
                    # After a successful check, pass the class even when the
                    # literal transcript required no acoustic repair. Absence
                    # of a vote must never authorize a target change.
                    if vote is None and intent(clean(text)) >= 4:
                        vote = intent(clean(text))
                    if vote is not None:
                        result["race_vote"] = vote
            elif self.in_row:
                # Расшифровка неизменна. Подсказка существует только в
                # результате этого хода. Клиент отдельно сверяет номер.
                result["row_vote"] = False
                if not key:
                    try:
                        from .row_speech import private_vote

                        vote = private_vote(
                            text,
                            np.concatenate(self.net.turn_scores)
                            if self.net.turn_scores else None,
                        )
                        result["row_vote"] = True if vote is None else vote
                    except (ValueError, KeyError, FloatingPointError, ImportError):
                        pass
            elif self.in_file and not key and self.net.turn_scores:
                from .named_speech import encode

                audio_hint = encode(text, self.net.turn_scores)
                if audio_hint:
                    result["file_scores"] = audio_hint
                else:
                    from .agenda_speech import suggest
                    try:
                        cue = suggest(text, self.net.turn_scores, self.draft_intent)
                    except (ValueError, ArithmeticError, TypeError, IndexError):
                        cue = None
                    if cue:
                        result["draft_cue"] = cue
            elif self.in_chat and not key and self.net.turn_scores:
                # A hint can only select read-only help. Keep the plain
                # transcript even if the optional support model fails.
                try:
                    clue = self.support.choose(
                        text, np.concatenate(self.net.turn_scores)
                    )
                except (ValueError, KeyError, FloatingPointError):
                    clue = None
                if clue:
                    result["help_vote"] = clue
            self.notify(result)
        else:
            self.notify({"event": "ended", "id": serial})
        self.serial = None
        self.form = None
        self.in_file = False
        self.in_row = False
        self.net.reset()
