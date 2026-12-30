"""Windows exercise of live contours, interleaved with aborted speech."""

import argparse
import json
import wave
from pathlib import Path
from threading import Event

import numpy as np

from bench.affective_samples import speak
from shira.mel_sampler import DesktopVoice


def collect(folder, base):
    folder.mkdir(parents=True, exist_ok=True)
    v = DesktopVoice(base, threads=1)
    if not v.lift or not v.tint:
        raise RuntimeError("missing trained intonation profiles")
    tests = (
        ("picture", "Можешь посмотреть на этот рисунок?", True),
        ("result", "Хочешь, в пятницу проверим результат?", True),
        ("fact", "Здесь будет новый поворот.", False),
        ("manual", "Хочешь повтори́ть вопрос?", False),
    )
    report = {}
    changed = 0
    state = {"style": "playful", "rate": 1.0, "expression": {}}
    for i, (key, line, question) in enumerate(tests):
        shots = {}
        recordings = {}
        for flag in (True, False) if i % 2 else (False, True):
            v.lift = flag
            name = "b" if flag else "a"
            audio, metric = speak(v, line, state, 402)
            shots[name] = metric
            recordings[name] = audio
            if question:
                with wave.open(str(folder / f"{key}-{name}.wav"), "wb") as target:
                    target.setparams((1, 2, 24000, 0, "NONE", ""))
                    target.writeframes(audio.astype("<i2", copy=False).tobytes())
        delta = not np.array_equal(recordings["a"], recordings["b"])
        if not question:
            assert not delta, "changed a protected phrase"
        elif delta:
            changed += 1
        v.lift = True
        abort = Event()
        stream = v.stream(
            line,
            style="playful",
            rate=1.0,
            expression={},
            seed=402,
            cancel=abort.is_set,
        )
        first = next(stream)
        np.testing.assert_array_equal(first, recordings["b"][: len(first)])
        abort.set()
        assert list(stream) == []
        report[key] = {
            "text": line,
            "changed": delta,
            "cancelled_after_one": True,
            **shots,
        }
        print(key, delta, shots["b"]["first_ms"], flush=True)
    if not changed:
        raise ValueError("live question contour never activated")
    (folder / "questions.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--base", type=Path, default=Path(".local/models"))
    args = parser.parse_args()
    collect(args.folder, args.base)
