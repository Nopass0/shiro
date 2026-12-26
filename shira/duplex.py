"""Live input logic independent of the UI and the main language worker.

One 32 ms packet per call. The main loop MUST NOT wait for ASR, TTS, screen
capture, embeddings or an entire utterance. Queue ownership stays with the
caller for deterministic replay tests.
"""

from __future__ import annotations

from collections import deque

import numpy as np

from .acoustic import WORDS, Activity, Spotter
from .language import clean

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


class Echo:
    """Estimate playback delay and one reflected copy. No microphone history on disk.

    An arbitrary room impulse response needs a full acoustic echo canceller.
    Input and reference are packets timestamped on the same 16 kHz clock.
    """

    def __init__(self):
        self.reset()

    def reset(self):
        self.history = np.zeros(8192, np.float32)
        self.evidence = 0
        self.last_delay = None
        self.gain = 0.0
        self.age = 1000

    def filter(self, mic, ref):
        x = np.asarray(mic, dtype=np.float32)
        n = len(x)
        self.history[:-n] = self.history[n:]
        self.history[-n:] = ref
        energy = float(x @ x)
        self.age += 1
        if self.history.max() < 100 and self.history.min() > -100:
            self.evidence = 0
            return np.asarray(mic, "<i2"), False, 0.0
        if energy < n * 75**2:
            return SILENCE, False, 0.0
        buf = self.history
        a = np.correlate(buf, x, mode="valid")
        squares = np.empty(len(buf) + 1, dtype=np.float64)
        squares[0] = 0
        np.cumsum(buf**2, dtype=np.float64, out=squares[1:])
        den = squares[n:] - squares[:-n]
        corr = a / np.sqrt(energy * np.maximum(den, n * 48**2))
        pos = int(np.argmax(np.abs(corr)))
        score = abs(float(corr[pos]))
        gain = float(a[pos] / max(1.0, den[pos]))
        delay = len(buf) - pos - n
        known = self.age < 28 and self.last_delay is not None and self.evidence >= 2
        if score > 0.9 and den[pos] > n * 75**2 and abs(gain) < 3.5:
            same = self.last_delay is not None and abs(self.last_delay - delay) <= 3
            if same:
                self.evidence = min(12, self.evidence + 1)
                self.gain = 0.77 * self.gain + 0.23 * gain
            elif not known or score > 0.98:
                self.gain = gain
                self.evidence = 1
            if same or self.evidence == 1:
                self.last_delay = delay
                self.age = 0
        if known:
            center = len(buf) - n - self.last_delay
            # Use the previously identified acoustic path when two voices mix.
            # Fitting the gain on the mixture would suppress the near-end voice.
            p = center
            if abs(pos - center) <= 5 and score > 0.67:
                p = pos
            g = self.gain
            if score > 0.90 and abs(pos - center) < 4:
                g = gain
            residual = x - g * buf[p : p + n]
            diff = float(residual @ residual)
            if diff > 1.35 * energy:
                residual = x
            elif diff < max(n * 92**2, energy * 0.006):
                return SILENCE, True, score
        elif score > 0.52 and den[pos] > n * 60**2:
            residual = x - gain * buf[pos : pos + n]
            if residual @ residual < max(n * 94**2, energy * 0.012):
                return SILENCE, True, score
        else:
            return np.asarray(mic, "<i2"), False, score
        return np.clip(residual, -32768, 32767).astype("<i2"), False, score


class Front:
    """Maintain pre-roll, segment hands-free speech and route acoustic signals."""

    def __init__(self, base, models, notify, submit, ambient):
        self.vad = Activity(base / "vad.onnx")
        self.spot = Spotter(models / "commands.onnx")
        self.echo = Echo()
        self.notify = notify
        self.submit = submit
        self.ambient = ambient
        self.serial = 0
        self.reset()

    def reset(self):
        self.serial += 1
        self.vad.reset()
        self.spot.reset()
        self.echo.reset()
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
            x, echo, score = self.echo.filter(pcm, ref)
            self.play_ttl = 14 if playing else max(0, self.play_ttl - 1)
            self.echo_ttl = 4 if echo else max(0, self.echo_ttl - 1)
        else:
            x, echo = pcm, False
        samples = self.ring[source]
        samples.append(x)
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
        p = self.vad.probability(x)
        self.last_prob = p
        if echo:
            p = 0.0
        self.fast = np.concatenate([self.fast, x])
        if len(self.fast) >= 1600:
            k, conf = self.spot.push(self.fast[:1600])
            self.fast = self.fast[1600:]
            if conf < 0.92:
                k = 0
            if k == self.last_word and k and self.active:
                if self.trigger == 0:
                    self.trigger = k
                    if k == 1:
                        self.notify(
                            dict(
                                event="stop",
                                id=self.serial,
                                word=WORDS[k],
                                code=k,
                                confidence=round(conf, 4),
                            )
                        )
                    else:
                        self.notify(
                            dict(
                                event="keyword",
                                id=self.serial,
                                word=WORDS[k],
                                code=k,
                                confidence=round(conf, 4),
                            )
                        )
            self.last_word = k
        if not self.active:
            self.positive = self.positive + 1 if p > 0.58 else 0
            need = 4 if self.echo_ttl else 3
            if self.positive < need:
                return
            self.serial += 1
            self.active = True
            self.duration = 0
            self.quiet = 0
            self.trigger = 0
            self.notify(
                dict(
                    event="voicing",
                    id=self.serial,
                    frame=self.frames["mic"],
                    overlap=bool(self.play_ttl),
                )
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
        self.wave = np.empty(0, "<i2")
        self.fast = np.empty(0, "<i2")
        self.ring["mic"].clear()


class Decoder:
    def __init__(self, listener, notify):
        self.net = listener
        self.notify = notify
        self.serial = None
        self.prev = ""

    def consume(self, job):
        mode, serial, x = job
        if mode in ("start", "reset"):
            self.serial = serial
            self.prev = ""
            self.net.reset()
            return
        if serial != self.serial:
            return
        if mode == "part":
            text = self.net.recognize(x)
            if text and text != self.prev:
                self.notify(dict(event="partial", id=serial, text=text[:512]))
                if clean(text) in STOP:
                    self.notify(dict(event="stop", id=serial, word=text, code=1))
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
        ):
            # Short directional phrases can be rescued by the acoustic classifier.
            # No affirmative or state-changing command is promoted here.
            if not text or clean(text).replace(" ", "") in {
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
            }:
                text = WORDS[key]
        if key == 1 or clean(text) in STOP:
            self.notify(dict(event="stop", id=serial, word=text or "стой", code=1))
            self.notify(dict(event="ended", id=serial))
        elif overlong:
            self.notify(dict(event="incomplete", id=serial, text=text[:512]))
        elif text and len(text) > 1 and any(len(w) >= 2 for w in text.split()):
            self.notify(
                dict(
                    event="heard",
                    id=serial,
                    text=text[:1300],
                    code=key if key and clean(text) == WORDS[key] else 0,
                )
            )
        else:
            self.notify(dict(event="ended", id=serial))
        self.serial = None
        self.net.reset()
