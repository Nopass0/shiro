"""Prepare short pinned, non-redistributed examples for the Rust audio loop."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import wave
from pathlib import Path

import numpy as np

from bench.room import onset
from scripts import get_audio
from scripts.get_data import RAW, fetch
from scripts.get_vision import download
from scripts.sound_data import URL
from shira.acoustic import COMMANDS, WORDS
from shira.events import GROUPS

COMMAND_REPO = "artur-muratov/multilingual-speech-commands-3lang-raw"
COMMAND_REVISION = "0a1e90d8c6783dc5376ecc9089d32dd75f44ed99"
SCENES = (
    "dog",
    "rain",
    "crying_baby",
    "clock_tick",
    "rooster",
    "sneezing",
    "chainsaw",
    "helicopter",
    "crackling_fire",
    "sea_waves",
)


def resolve(row, online=False):
    name, category, pin = row["filename"], row["category"], row["sha256"]
    if not re.fullmatch("[0-9a-f]{64}", pin):
        raise ValueError("invalid SHA-256")
    if row["kind"] == "voice":
        if (
            category not in COMMANDS[1:]
            or WORDS[COMMANDS.index(category)] != row["expected"]
            or not re.fullmatch(r"2023-06-(23|26)-\d\d-\d\d-\d\d\.wav", name)
        ):
            raise ValueError("unexpected voice label")
        key = f"ru/{category}/{name}"
        path = RAW / "speech" / key
        if online:
            fetch((COMMAND_REPO, COMMAND_REVISION, key, "speech/" + key, pin))
    elif (
        row["kind"] == "scene"
        and category in SCENES
        and re.fullmatch(r"5-[A-Za-z0-9-]+\.wav", name)
    ):
        path = RAW / "esc10" / name
        if online:
            download(URL + "audio/" + name, path, pin)
    else:
        raise ValueError("unexpected category")
    if path.is_symlink() or hashlib.sha256(path.read_bytes()).hexdigest() != pin:
        raise ValueError("recording digest mismatch")
    return path


def prepare(base, dest, online):
    if online:
        get_audio.acquire(base)
    rows = json.loads(Path("data/audio_lab.json").read_text(encoding="utf8"))
    dest.mkdir(exist_ok=True, parents=True)
    cases = []
    for i, row in enumerate(rows):
        src = resolve(row, online)
        voice = row["kind"] == "voice"
        rate = 16000 if voice else 44100
        with wave.open(str(src), "rb") as fp:
            if (
                fp.getframerate() != rate
                or fp.getnchannels() != 1
                or fp.getsampwidth() != 2
                or fp.getnframes() != rate * (1 if voice else 5)
            ):
                raise ValueError("unexpected audio format")
            x = np.frombuffer(fp.readframes(fp.getnframes()), "<i2")
        key = f"{i:02d}"
        # The Rust recorder, including its real rational resampler, receives
        # the original sample rate. No source samples go to Actions artifacts.
        (dest / (key + ".pcm")).write_bytes(x.tobytes())
        cases.append(
            {
                "id": key,
                "rate": rate,
                "kind": row["kind"],
                "name": row["category"],
                "onset_ms": onset(x) / 16 if voice else None,
                "word": row.get("expected", ""),
                "codes": [] if voice else GROUPS[SCENES.index(row["category"])],
            }
        )
    (dest / "cases.json").write_text(
        json.dumps(cases, ensure_ascii=False, indent=2) + "\n", encoding="utf8"
    )
    print(len(cases), "prepared clips for the local replay")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", type=Path, default=Path(".local/models"))
    p.add_argument("--dest", type=Path, default=Path("runs/listening"))
    p.add_argument("--online", action="store_true")
    prepare(**vars(p.parse_args()))
