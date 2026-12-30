"""Independent authors, fixed before the intention model. No data to the client."""

from __future__ import annotations

import argparse
import json
from hashlib import sha256
from pathlib import Path

import numpy as np

from bench.agenda_cues import Capture
from bench.phrase_assets import fingerprint
from bench.race_speech import SPEAKERS, speaker, synth
from shira.draft_intent import ACTIONS

SOURCES = {
    "office": "7e3938f679ca6d609826aa52203a8367b91520666314378fae9bd3546c7f8c96",
    "voice": "1e9826fa573e4103283ea8f7001ccec82517ad884b1cbde07a9ac09d99f2d046",
}


def load(name, folder):
    source = (folder / f"cue-{name}.tsv").read_bytes().replace(b"\r\n", b"\n")
    if sha256(source).hexdigest() != SOURCES[name]:
        raise ValueError("different blind input")
    lines = [
        (k, q)
        for k, q in (line.split("\t") for line in source.decode().splitlines() if line)
    ]
    assert len(lines) == 24 and all(
        k in ACTIONS and 2 <= len(q.strip()) <= 120 for k, q in lines
    )
    return lines


def main():
    p = argparse.ArgumentParser()
    p.add_argument("dest", type=Path)
    p.add_argument("--directory", type=Path, default=Path("data/agenda"))
    p.add_argument("--speaker", required=True, choices=SPEAKERS)
    p.add_argument("--piper", type=Path, required=True)
    p.add_argument("--base", type=Path, required=True)
    p.add_argument("--rate", type=float, default=1.0)
    a = p.parse_args()
    examples = [(n, k, q) for n in SOURCES for k, q in load(n, a.directory)]
    a.dest.mkdir(parents=True)
    device = speaker(a.piper, a.speaker, False)
    mic = Capture(a.base)
    info = {
        "speaker": a.speaker,
        "mode": "new",
        "inputs": SOURCES,
        "rate": a.rate,
        "assets": fingerprint(a.base),
        "rows": [],
    }
    for i, (author, tag, q) in enumerate(examples):
        wav = synth(device, q.strip().rstrip(".!?") + ".", a.rate)
        raw, x = mic.probe(wav, 30)
        info["rows"].append(
            {"author": author, "label": tag, "phrase": q, "raw": raw, "frames": len(x)}
        )
        np.save(a.dest / f"{i}.npy", x, allow_pickle=False)
        if i % 12 == 0:
            print("prepared", i, flush=True)
    (a.dest / "index.json").write_text(
        json.dumps(info, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
