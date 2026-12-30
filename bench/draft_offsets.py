"""Reproduce a command at four starts inside the same 32 ms audio packet."""

from __future__ import annotations

import argparse
import json
from hashlib import sha256
from pathlib import Path

import numpy as np

from bench.agenda_cues import Capture
from bench.phrase_assets import fingerprint
from bench.race_speech import SPEAKERS, speaker, synth

POS = (
    "Озвучь этот черновик",
    "Прочитай мне этот черновик",
    "Озвучь пожалуйста готовый черновик",
    "Прочитайте мой черновик",
    "Прочти этот черновик",
    "Прочитай черновик",
    "Озвучьте текст черновика",
    "Прочитай весь черновик вслух",
    "Читай этот черновик",
    "Прочтите мне черновик",
)
NEG = (
    "Озвучу этот черновик",
    "Не озвучь этот черновик",
    "Озвучил этот черновик",
    "Озвучить этот черновик",
    "Прочитаю черновик",
    "Прочитаю этот черновик",
    "Не прочитай черновик",
    "Не читай этот черновик",
    "Прочитал черновик",
    "Прочитала черновик",
    "Озвучили текст черновика",
    "Я прочту черновик",
    "Почти черновик",
    "Озвучь этот учебник",
    "Озвучь этот дневник",
    "Озвучь эти черновики",
    "Озвучь чужой черновик",
    "Не читайте черновик",
    "Читаю этот черновик",
    "Озвучь этот черновик завтра",
    "Озвучь этот черновик потом",
    "Зачитаю тебе черновик",
    "Теперь не надо читать черновик",
    "Прочитайте мой дневник",
    "Передай этот черновик",
)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--speaker", choices=SPEAKERS, required=True)
    p.add_argument("--base", type=Path, required=True)
    p.add_argument("--piper", type=Path, required=True)
    p.add_argument("--rate", type=float, default=1.0)
    a = p.parse_args()
    a.out.mkdir(exist_ok=True, parents=True)
    voice = speaker(a.piper, a.speaker, False)
    front = Capture(a.base)
    info = {
        "assets": fingerprint(a.base),
        "speaker": a.speaker,
        "rate": a.rate,
        "rows": [],
    }
    for n, phrase in enumerate(POS + NEG):
        x = synth(voice, phrase + ".", a.rate)
        for t in [0, 8, 16, 24]:
            i = len(info["rows"])
            path = a.out / f"{i}.npz"
            if path.exists():
                with np.load(path, allow_pickle=False) as st:
                    assert st["sha"].item() == sha256(x.tobytes()).hexdigest()
                    s = st["raw"].item()
            else:
                s, y = front.probe(np.pad(x, (t * 16, 0)), 30)
                pcm = (
                    np.stack([q for mode, _, q in front.queue if mode == "part"])
                    if len(y)
                    else np.zeros((0, 4800), "<i2")
                )
                with path.with_suffix(".tmp").open("wb") as f:
                    np.savez_compressed(
                        f, sha=sha256(x.tobytes()).hexdigest(), raw=s, y=y, pcm=pcm
                    )
                path.with_suffix(".tmp").replace(path)
            info["rows"].append(
                {
                    "label": "read" if n < len(POS) else "reject",
                    "phrase": phrase,
                    "ms": t,
                    "raw": s,
                }
            )
        if n % 5 == 0:
            print(a.speaker, n, len(info["rows"]), flush=True)
    (a.out / "index.json").write_text(
        json.dumps(info, ensure_ascii=False, indent=2) + "\n", encoding="utf8"
    )


if __name__ == "__main__":
    main()
