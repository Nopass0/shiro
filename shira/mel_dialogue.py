"""Small optional neural contour adapter for the cl15 desktop voice.

All adjustments precede the vocoder. Nothing here splits or concatenates PCM.
The companion trainer is bench.voice_dialogue. No graphs are edited on disk.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .mel import letters
from .mel_rhythm import balance

VERSION = "shiro-dialogue-1"
WEIGHTS = {
    "readout": (257, 4),
    "response": (36, 456),
    "colour": (5, 100),
    "breath": (24, 100),
    "basis": (8, 100),
    "rho": (8,),
    "noise": (100,),
}
HEAD = re.compile(r"(ур\+а|ог\+о)[,!?] ")
BOUNDARY = re.compile(r"[.!](?= )")
CENTRES = 700 * np.expm1(np.arange(1, 101) * np.log1p(12000 / 700) / 101)
ROLL = np.interp(
    CENTRES,
    [100, 230, 380, 620, 1150, 1700, 2400, 3500, 6000, 10000],
    [-0.5, -0.5, 1.0, 1.0, 0.4, -0.4, -1.0, -0.7, -0.9, -1.0],
).astype("f")
SIZE = np.log(10) / 20


def harmonics(q):
    """36 local terms, including interactions of register and voicing."""
    u = q[:, :1]
    v = np.concatenate([np.ones_like(u), q[:, 1:]], axis=1)
    phases = u * np.asarray([1, 2, 4, 8], dtype="f")
    waves = np.concatenate([u, np.sin(phases), np.cos(phases)], axis=1)
    return (v[:, None] * waves[:, :, None]).reshape(len(q), 36)


def envelope(q):
    p, _, e, k = q.T
    return np.stack(
        (
            np.ones_like(p),
            np.clip(p, -1.3, 1.3),
            np.maximum(p - 0.3, 0),
            np.clip(e - 0.6, -1, 1),
            np.clip(k - 0.4, -1, 1),
        ),
        axis=1,
    )


def glide(q):
    """Voicing-normalised pitch inertia on the already available prior.

    The pitch proxy is 4 log(F0/245) at 21.33 ms per pair. A convex
    neighbourhood plus a hard movement bound preserves sustained notes
    and leaves unvoiced regions alone, even at the true sentence edges.
    """
    confidence = np.clip((q[:, 1] + 0.1) / 0.85, 0, 1)
    filt = np.array([1, 2, 3, 4, 3, 2, 1], dtype="f")
    weight = np.convolve(np.pad(confidence, 3, mode="edge"), filt, "valid")
    value = np.convolve(np.pad(q[:, 0] * confidence, 3, mode="edge"), filt, "valid")
    delta = value / np.maximum(0.0001, weight) - q[:, 0]
    target = q.copy()
    target[:, 0] += 0.70 * np.clip(delta, -0.25, 0.25) * confidence
    return target


def contour_gate(plain, spans, n, *, following=False, entering=False):
    """Feather the influence across the nearest voiced syllables, in frames."""
    centres = np.arange(n) * 2 + 1
    end = np.cumsum(spans)
    gate = np.zeros(n, np.float32)
    for m in BOUNDARY.finditer(plain):
        i = m.start()
        # A free-standing one-word exclamation can legitimately end high.
        if i < 6:
            continue
        start = end[i] - spans[i]
        gap = end[i + 1]
        taper = np.maximum(
            np.clip((start - centres - 12) / 29, 0, 1),
            np.clip((centres - gap - 8) / 17, 0, 1),
        )
        gate = np.maximum(gate, np.float32(0.46) * (1 - taper).astype("f"))
    if following and plain[-1] in ".!,":
        gate = np.maximum(
            gate, 0.38 * np.clip(1 - (end[-1] - spans[-1] - centres - 12) / 29, 0, 1)
        )
    if entering:
        gate = np.maximum(gate, 0.38 * np.clip(1 - (centres - 8) / 17, 0, 1))
    if plain.startswith("ура,"):
        gate = np.maximum(gate, 0.16 * np.clip((end[2] + 4 - centres) / 8, 0, 1))
    return gate.astype("f")


def release(plain, spans, rate, *, following=False):
    """Protect short final vowels and regularise the longest internal gaps."""
    modified = spans.copy()
    for m in BOUNDARY.finditer(plain):
        i = m.start()
        a, b = spans[i : i + 2]
        if i < 6:
            continue
        if plain[i - 1] in "аяеёиыоуюэ" and spans[i - 1] < 5:
            modified[i - 1] = 5
        if a + b:
            # Avoid allocating the same pause in every sentence.
            target = round(21 * rate / 1.09)
            length = round(
                np.clip(
                    target + 0.35 * (a + b - target),
                    min(13, a + b),
                    max(13, round(29 * rate / 1.09)),
                )
            )
            left = round(a * length / (a + b))
            modified[i : i + 2] = left, length - left
    if following and plain[-1] in ".,?!:":
        # The last token normally has little or no duration. It is internal
        # when the length limit forces a new decoding window.
        n = 15 if plain[-1] in ".?!" else 8
        modified[-1] = max(modified[-1], round(n * rate / 1.09))
    return modified


def pickup(q, spans):
    """Base the inflection of «ой» on the next six voiced pairs.

    Pitch stays in the readout's 4 log(F0/245) coordinates. The early
    rise is allowed to relax over 150 ms. Keep the rest of the sentence
    unaltered and limit the residual energy correction to the opening.
    """
    centres = 2 * np.arange(len(q)) + 1
    head = int(spans[:2].sum())
    body = head + int(spans[2:4].sum())
    voiced = (q[:, 1] > 0.45) & (q[:, 2] > 0.16)
    start = np.flatnonzero(voiced & (centres >= 4) & (centres < head - 1))
    following = np.flatnonzero(voiced & (centres >= body))[:6]
    if not len(start) or not len(following):
        return None
    anchor = np.clip(np.median(q[following, 0]), -0.60, 0.75)
    taper = np.clip((head - centres + 2) / 5, 0, 1).astype("f")
    fall = np.clip((centres - 5) / max(1, head - 10), 0, 1)
    guide = 0.84 * anchor + 0.60 - 0.62 * fall
    target = q.copy()
    target[:, 0] += 0.54 * taper * np.clip(guide - q[:, 0], -1.35, 1.30)
    return target, taper * np.clip((q[:, 1] - 0.2) * 1.5, 0, 1), start, following


@dataclass(frozen=True)
class Dialogue:
    source: str
    readout: np.ndarray
    response: np.ndarray
    colour: np.ndarray
    breath: np.ndarray
    basis: np.ndarray
    rho: np.ndarray
    noise: np.ndarray

    def __post_init__(self):
        if len(self.source) != 64 or any(
            c not in "0123456789abcdef" for c in self.source
        ):
            raise ValueError("invalid dialogue graph identity")
        for name, shape in WEIGHTS.items():
            a = getattr(self, name)
            if a.shape != shape or a.dtype != np.float32 or not np.all(np.abs(a) <= 64):
                raise ValueError(f"invalid dialogue weights {name}")
        if (self.rho < 0).any() or (self.rho > 1).any() or (self.noise < 0).any():
            raise ValueError("invalid dialogue dispersion")

    @classmethod
    def load(cls, path: Path, source: str):
        if not path.is_file():
            return None
        with np.load(path, allow_pickle=False) as p:
            if p["version"].item() != VERSION or p["source"].item() != source:
                return None
            return cls(source, **{k: p[k].astype("f") for k in WEIGHTS})

    @staticmethod
    def encode(text, style, enc, x, d, *, explicit=False):
        """Mix boundary cues in the encoder while retaining the original ids."""

        def variant(s):
            ids, hints = letters(s)
            return enc.run(
                None, {"ids": ids[None], "hints": hints[None], "style": style}
            )

        alternate = BOUNDARY.sub(
            lambda m: ":" if len(text[: m.start()].replace("+", "")) >= 6 else m[0],
            text,
        )
        if alternate != text:
            y, t = variant(alternate)
            x = x + 0.30 * (y - x)
            d = d + 0.50 * (t - d)
        head = HEAD.match(text)
        if head and not explicit:
            # Secondary prominence in a short interjection. Both encodings
            # contain exactly the original sequence of letters. No change to
            # the supplied accent, dictionary, text or deterministic seed.
            part = slice(None, 3)
            if head[1] != "ог+о":
                first = text.index("+")
                y1, t1 = variant("+" + text[:first] + text[first + 1 :])
                w = np.array([1.0, 1.0, 0.6], "f")
                x[:, part] += (y1[:, part] - x[:, part]) * w[None, :, None]
                d[:, part] += (t1[:, part] - d[:, part]) * w[None]
            else:
                y, t = variant("+" + text)
                x[:, part] = y[:, part]
                d[:, part] = t[:, part]
        return x, d

    def estimate(self, cond):
        q = cond[0] @ self.readout[:-1] + self.readout[-1]
        return np.clip(q, -2.8, 2.8)

    def adjust(
        self,
        plain,
        spans,
        cond,
        prior,
        *,
        following=False,
        entering=False,
        connected=False,
        spoken_cue=False,
        edge_strength=1.0,
    ):
        q = self.estimate(cond)
        lift = pickup(q, spans) if spoken_cue else None
        if lift is not None:
            delta = (harmonics(lift[0]) - harmonics(q)) @ self.response
            cond = cond + delta[None, :, :256]
            prior = prior + delta[None, :, 256:]
            q = self.estimate(cond)
        gate = contour_gate(
            plain, spans, len(q), following=following, entering=entering
        )
        if edge_strength != 1.0:
            gate *= np.float32(edge_strength)
        if connected:
            gate *= np.float32(0.64 / 0.46)
        if np.any(gate):
            target = q.copy()
            target[:, 0] *= 1 - gate
            change = (harmonics(target) - harmonics(q)) @ self.response
            change = np.clip(change, -1.25, 1.25)
            cond = cond + change[None, :, :256]
            prior = prior + change[None, :, 256:]
            q = self.estimate(cond)
        pitch, voiced, energy, _ = q.T
        weight = np.clip((voiced + 0.35) / 0.95, 0, 1) * np.clip(
            (energy + 0.5) / 0.7, 0, 1
        )
        tone = 0.50 * (envelope(q) @ self.colour)
        tone += 1.1 * ROLL * np.clip((pitch + 0.25), 0.15, 1.0)[:, None]
        gain = np.clip(tone, -2.7, 3.35) * np.float32(SIZE) * weight[:, None]
        prior = prior + (0.5 * np.repeat(gain, 2, axis=0)).reshape(prior.shape)
        delta = (harmonics(glide(q)) - harmonics(q)) @ self.response
        cond = cond + delta[None, :, :256]
        prior = prior + delta[None, :, 256:]
        if connected and BOUNDARY.search(plain):
            gain = balance(plain, spans, self.estimate(cond))
            level = np.float32(SIZE / 2) * gain.reshape(1, -1, 2, 1)
            prior = (prior.reshape(1, -1, 2, 100) + level).reshape(prior.shape)
        if lift is not None:
            _, taper, before, after = lift
            power = self.estimate(cond)[:, 2]
            jump = np.quantile(power[after], 0.7) - np.quantile(power[before], 0.7)
            db = np.clip(-1.2 + 0.75 * 13.57 * jump, -4.8, 2.7)
            level = taper[None, :, None, None] * np.float32(db * SIZE / 2)
            prior = (prior.reshape(1, -1, 2, 100) + level).reshape(prior.shape)
        return cond, prior

    def air(self, n, rng):
        """Sample a low-rank, first-order process in log mel space."""
        time = np.linspace(0, len(self.breath) - 1, n)
        i = np.minimum(np.floor(time).astype(int), len(self.breath) - 2)
        f = (time - i).astype("f")[:, None]
        base = self.breath[i] * (1 - f) + self.breath[i + 1] * f
        z = rng.standard_normal((n, 8), dtype="f")
        beta = np.sqrt(1 - self.rho**2)
        for i in range(1, n):
            z[i] = self.rho * z[i - 1] + beta * z[i]
        fine = rng.standard_normal(base.shape, dtype="f")
        # The ordinary generator still controls the voice, volume and pace.
        # These deliberately weak residuals are entirely inside a silent gap.
        logmag = (
            base + 0.36 * np.clip(z @ self.basis, -1.6, 1.6) + 0.52 * self.noise * fine
        )
        window = np.sin(np.linspace(0, np.pi, n)).astype("f") ** 0.9
        mag = np.exp(np.clip(logmag, -11.625, 1.0))
        energy = 10 * np.log10(np.maximum(1e-12, np.sum(mag**2, axis=1)))
        # Absolute cap keeps the most active random draw quiet.
        level = -3.8 - rng.random() * 3.5
        mag *= np.exp(np.float32(SIZE) * (level - np.percentile(energy, 95)))
        return (mag * window[:, None]) ** 2

    def pause(self, plain, spans, style):
        """Opt-in. At most one quiet breath, no speech-duration change."""
        if style not in ("joy", "playful", "calm", "annoyed", "surprised", "sad"):
            return None
        key = hashlib.blake2b((style + "/" + plain).encode(), digest_size=8)
        rng = np.random.default_rng(int.from_bytes(key.digest(), "big"))
        if rng.random() > 0.36:
            return None
        end = np.cumsum(spans)
        for m in BOUNDARY.finditer(plain):
            i = m.start()
            if i < 10 or len(plain) - i < 13:
                continue
            length = spans[i] + spans[i + 1]
            if length < 24:
                continue
            n = min(int(length) - 6, int(rng.integers(19, 28)))
            offset = end[i] - spans[i] + rng.integers(3, length - n - 2)
            return int(offset), self.air(n, rng)
        return None


def mix_pause(mel, start, pause):
    """Combine just-generated frames once before any overlapping Vocos calls."""
    offset, air = pause
    i = max(start, offset)
    j = min(start + len(mel), offset + len(air))
    if j <= i:
        return
    y = mel[i - start : j - start]
    y[:] = 0.5 * np.log(np.exp(2 * y) + air[i - offset : j - offset])
