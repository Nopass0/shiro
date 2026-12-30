"""Create a repeatable voice input to an empty, isolated practice profile."""

from __future__ import annotations

import argparse
import json
import tempfile
import wave
from pathlib import Path

import numpy as np

from bench.lesson_probe import ROOT, example
from bench.race_speech import speaker, synth
from bench.slot_examples import rows
from bench.slot_one import items
from shira.actions import Actions
from shira.memory import Memory

# Development rows selected to illustrate a rejection and a correct preview.
CASES = (0, 207)


def prepare(out, voices, online):
    out.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory() as d:
        mem = Memory(Path(d))
        h = Actions(ROOT / "models", Path(d), mem)
        spec = h.suggest_lesson(example("Лада", "Казань"), example("Артём", "Псков"))
        assert h.teach("Карточка участника", spec["lesson_template"])["skill"]
        meta = mem.skills()
        assert len(meta) == 1 and meta[0]["fields"] == ["имя", "город"]
        mem.close()
    (out / "editor.json").write_text(
        json.dumps({"stats": {"skills": 1}, "skills": meta}, indent=2) + "\n",
        encoding="utf8",
    )
    net = speaker(voices, "denis", online)
    lines = []
    # Same target, heard once as a pair, then one field at a time.
    for n, idx in enumerate((*CASES, 57, 187)):
        if n < 2:
            line = rows("dev")[idx]
        else:
            voice, mode, key, text, word, rate = items("dev")[idx]
            assert mode == "prefix"
            line = {
                "voice": voice,
                "rate": rate,
                "text": text,
                "keys": [key],
                "values": [word.capitalize()],
                "type": "single",
            }
        assert line["voice"] == "denis"
        pcm = synth(net, line["text"], line["rate"])
        # Feed complete 32 ms packets with a silence tail. Keep the input for playback.
        samples = np.pad(pcm, (8192, 16384))
        pcm_bytes = samples[: len(samples) // 512 * 512].astype("<i2").tobytes()
        (out / f"input-{n}.pcm").write_bytes(pcm_bytes)
        with wave.open(str(out / f"input-{n}.wav"), "wb") as f:
            f.setparams((1, 2, 16000, 0, "NONE", ""))
            f.writeframes(pcm_bytes)
        lines.append(
            {**line, "id": idx, "samples": len(pcm), "total": len(pcm_bytes) // 2}
        )
    (out / "inputs.json").write_text(
        json.dumps(lines, indent=2) + "\n", encoding="utf8"
    )
    print("made four public practice inputs", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=Path("staging/lessons"))
    p.add_argument("--voices", type=Path, default=Path("data/raw/piper"))
    p.add_argument("--online", action="store_true")
    a = p.parse_args()
    prepare(a.out, a.voices, a.online)
