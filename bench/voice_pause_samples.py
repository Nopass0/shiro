"""Record and verify cl15 turn pauses on one Windows inference thread.

Use the real adaptive packet path. Each pair starts at the same scheduler
state, shares all network weights and gets the same ordinary text-derived seed.
"""

from __future__ import annotations

import argparse
import json
import wave
from pathlib import Path
from threading import Event
from unittest.mock import patch

import numpy as np

from bench.affective_samples import speak
from shira import mel_turn
from shira.mel_sampler import DesktopVoice
from shira.vocos import HOP

CASES = (
    ("pie", "joy", "Получилось! Пирог сразу вышел из формы."),
    ("ice", "playful", "Все спят. У меня есть план. Пойдём тихонько за мороженым?"),
    ("soft", "calm", "Мне тоже немного грустно. Если хочешь, я побуду рядом."),
    ("birds", "surprised", "Слышишь? Похоже, скворцы уже вернулись!"),
    ("paper", "focused", "Я собрала листы. Давай ещё раз сверим номера страниц."),
    ("coach", "playful", "Неплохо! Ещё один поворот, и ты у цели."),
    ("manual", "calm", "Всё хор+ошо. Давай посидим ещё немного."),
    ("single", "neutral", "Пора полить мяту на кухне."),
)


def verify(a, b, observed):
    """Undo only the measured silent edits and prove exact PCM elsewhere."""
    shift = offset = 0
    frames = []
    for previous, first, rests, count in observed:
        total = 0
        for rest in rests:
            at = rest.frame * HOP - first
            if not 0 <= at <= len(previous) - HOP:
                continue
            frame = previous[at : at + HOP]
            edited = mel_turn.extend(frame, rest.frame * HOP, (rest,))
            if edited is frame:
                continue
            extra = len(edited) - HOP
            if not 3 * HOP <= extra <= 18 * HOP:
                raise ValueError("invalid duration")
            pos = offset + at
            if pos < 0 or np.max(np.abs(frame.astype(np.int32))) > 320:
                raise ValueError("unexpected edit")
            frames.append((pos, extra))
            total += extra
        if total != count:
            raise ValueError("unmeasured samples")
        offset += len(previous)
    cursor = 0
    for pos, extra in frames:
        np.testing.assert_array_equal(a[cursor:pos], b[cursor + shift : pos + shift])
        shift += extra
        cursor = pos + HOP
    np.testing.assert_array_equal(a[cursor:], b[cursor + shift :])
    return [
        {"at_ms": round(pos / 24, 2), "added_ms": round(extra / 24, 2)}
        for pos, extra in frames
    ]


def collect(folder, base):
    folder.mkdir(parents=True, exist_ok=True)
    voice = DesktopVoice(base, threads=1, turn_pauses=True)
    if not voice.clusters or not voice.boundaries or not voice.tint:
        raise ValueError("missing calibrated cl15")
    list(voice.stream("Я на месте. Уже можно начинать."))
    report = {}
    active = 0
    original = mel_turn.extend
    for i, (key, style, text) in enumerate(CASES):
        state = {"style": style, "rate": 1.0, "expression": {}}
        protected = key in ("manual", "single")
        audio, trials = {}, {}
        observed = []

        def observe(pcm, start, rests, *, log=observed):
            result = original(pcm, start, rests)
            log.append((pcm, start, rests, len(result) - len(pcm)))
            return result

        for name in ("b", "a") if i % 2 else ("a", "b"):
            voice.turn_pauses = name == "b"
            voice.startup = 0.0
            with patch.object(mel_turn, "extend", observe):
                x, metric = speak(voice, text, state, None)
            trials[name] = metric
            audio[name] = x
            if not protected:
                with wave.open(str(folder / f"{key}-{name}.wav"), "wb") as f:
                    f.setparams((1, 2, 24000, 0, "NONE", ""))
                    f.writeframes(x.astype("<i2", copy=False).tobytes())
        edits = verify(audio["a"], audio["b"], observed)
        if protected and edits:
            raise AssertionError("changed a protected phrase")
        active += bool(edits)
        stop = Event()
        voice.turn_pauses = True
        voice.startup = 0.0
        stream = voice.stream(text, cancel=stop.is_set, **state)
        first = next(stream)
        np.testing.assert_array_equal(first, audio["b"][: len(first)])
        stop.set()
        if list(stream):
            raise AssertionError("PCM after cancellation")
        report[key] = {
            "text": text,
            "style": style,
            "cancelled_after_one": True,
            "unchanged_outside_quiet_frames": True,
            "edits": edits,
            **trials,
        }
        print(key, edits, trials["b"]["first_ms"], flush=True)
    if not active:
        raise AssertionError("no pause activated")
    (folder / "pauses.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--base", type=Path, default=Path(".local/models"))
    args = p.parse_args()
    collect(args.folder, args.base)
