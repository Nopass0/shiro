"""Generate three independent, nonmusical impact events for a socket-to-UI test."""

from __future__ import annotations

import argparse
import json
import wave
from pathlib import Path

import numpy as np

from shira.known_sound import LEARN, PACKET, RATE


def knocks(seed):
    # Same material, a different set of impulses, positions and decay.
    rng = np.random.default_rng(seed)
    x = np.zeros(LEARN * PACKET)
    for start in (0.56, 0.71, 1.04, 1.49):
        i = round(RATE * (start + rng.normal(0, 0.03)))
        t = np.arange(3900) / RATE
        a = rng.normal(size=len(t))
        h = 0.006 * a
        for freq in (198, 570, 837, 1686, 3080):
            k = rng.uniform(0.86, 1.14)
            h += (
                np.sin(2 * np.pi * freq * k * t)
                * np.exp(-t / rng.uniform(0.005, 0.05))
                / freq
                * 50
            )
        # Damped response to a short noisy contact, never a tonal sequence.
        strike = rng.normal(size=120) * np.exp(-np.arange(120) / 12)
        pulse = np.convolve(strike, h)[: len(t)]
        pulse += rng.uniform(0.15, 0.4) * a * np.exp(-t / 0.013)
        x[i : i + len(pulse)] += pulse * rng.uniform(0.45, 0.96)
    return x / np.abs(x).max()


def recordings():
    rng = np.random.default_rng(20770)

    def mix(x, scale, level):
        out = x * scale + rng.normal(size=len(x)) * level
        return np.rint(np.clip(out, -1, 1) * 32767).astype("<i2")

    x = knocks(271)
    first = mix(x, 0.84, 0.0005)
    other = mix(knocks(270), 0.61, 0.002)
    y = np.interp(np.arange(0, len(x), 1.011), np.arange(len(x)), x)
    y = np.pad(y, (2511, 88 * 512 - len(y) - 2511))
    y[184:] += 0.23 * y[:-184]
    y[746:] -= 0.09 * y[:-746]
    replay = mix(y, 0.48, 0.003)
    return [first, other, replay]


def main(dest):
    dest.mkdir(parents=True, exist_ok=True)
    sizes = []
    for name, wav in zip(("signal", "other", "replay"), recordings(), strict=True):
        (dest / (name + ".pcm")).write_bytes(wav.tobytes())
        with wave.open(str(dest / (name + ".wav")), "wb") as out:
            out.setnchannels(1)
            out.setsampwidth(2)
            out.setframerate(RATE)
            out.writeframes(wav.tobytes())
        sizes.append(len(wav))
    (dest / "clips.json").write_text(
        json.dumps({"samples": sizes, "rate": RATE}) + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("dest", type=Path)
    main(p.parse_args().dest)
