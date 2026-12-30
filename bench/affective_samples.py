"""Compare two synthesis front ends using the same voice and real affect outputs.

Fixed Russian replies isolate pronunciation. The timeline inputs are fixtures.
No mailbox, calendar, desktop, microphone or other user data is accessed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import time
import wave
from pathlib import Path

import numpy as np

from shira.affect import Affect
from shira.mel_sampler import DesktopVoice

SCRIPT = (
    (
        "time",
        1,
        {"text": "Нет, в восемь.", "interrupted": True},
        "Исправила. В восемь.",
    ),
    (
        "email",
        15,
        {"text": "Давай аккуратно разберёмся с письмами.", "activity": "task"},
        "Сейчас перешлю новое письмо.",
    ),
    (
        "test",
        36,
        {"text": "Ура, получилось! Спасибо!", "outcome": True, "activity": "game"},
        "Это настоящее испытание.",
    ),
    (
        "recover",
        42,
        {
            "text": "Да что такое, опять всё сломалось!",
            "outcome": False,
            "activity": "task",
        },
        "Вот досада. Я попробую ещё раз.",
    ),
    (
        "comfort",
        56,
        {"text": "У меня сегодня тяжёлый день, я устал.", "activity": "chat"},
        "Я здесь. Давай немного передохнём.",
    ),
    (
        "finish",
        101,
        {"text": "Всё заработало! Ты молодец!", "outcome": True, "activity": "game"},
        "Получилось! Вот теперь можно выдохнуть.",
    ),
)


def speak(voice, text, state, seed):
    times = []
    samples = []
    start = time.perf_counter_ns()
    for block in voice.stream(
        text,
        style=state["style"],
        rate=state["rate"],
        expression=state["expression"],
        seed=seed,
    ):
        times.append((time.perf_counter_ns() - start) / 1e6)
        samples.append(block)
    if not samples or any(b.dtype != np.int16 or b.ndim != 1 for b in samples):
        raise ValueError("missing PCM")
    delay = np.array(times) - np.r_[0, np.cumsum([len(v) for v in samples])[:-1]] / 24
    audio = np.concatenate(samples)
    if len(audio) < 8000 or not np.any(audio):
        raise ValueError("empty voice")
    return audio, {
        "first_ms": round(times[0], 2),
        "synthesis_ms": round(times[-1], 2),
        "packets": len(samples),
        "duration_ms": round(len(audio) / 24, 2),
        "safe_buffer_ms": round(float(np.max(delay)), 2),
        "sha256": hashlib.sha256(audio.tobytes()).hexdigest(),
    }


def run(a):
    a.out.mkdir(parents=True, exist_ok=True)
    clock = Affect(a.models, clock=lambda: 0.0)
    out = {
        "platform": platform.platform(),
        "threads": 1,
        "artificial_prompts": True,
        "turns": [],
    }
    voices = {
        "a": DesktopVoice(a.base, threads=1, groups=False, entry=False),
        "b": DesktopVoice(a.base, threads=1),
    }
    for voice in voices.values():
        if "identity" in out:
            assert out["identity"] == voice.identity
        out["identity"] = voice.identity
        speak(voice, "Готова.", clock.tick(now=0.0), 1704)
    for j, (name, t, evidence, reply) in enumerate(SCRIPT):
        state = clock.ingest(now=t, **evidence)
        case = {"key": name, "event": evidence, "reply": reply, "state": state}
        out["turns"].append(case)
        for variant in "ab" if j % 2 == 0 else "ba":
            pcm, info = speak(voices[variant], reply, state, 10541 + j)
            case[variant] = info
            with wave.open(str(a.out / (name + "-" + variant + ".wav")), "wb") as f:
                f.setparams((1, 2, 24000, 0, "NONE", "not compressed"))
                f.writeframes(pcm.astype("<i2").tobytes())
        print(
            name,
            state["mood"],
            state["expression"]["intent"],
            case["b"]["first_ms"],
            case["b"]["duration_ms"],
            case["a"]["sha256"] == case["b"]["sha256"],
            flush=True,
        )
    (a.out / "metrics.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--models", type=Path, default=Path("models"))
    p.add_argument("--base", type=Path, default=Path(".local/models"))
    run(p.parse_args())
