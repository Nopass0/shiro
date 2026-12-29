"""Build the same pinned acoustic graphs as the portable Windows player.

The temporary base is intentionally limited to synthesis. The lab does not
open a microphone, require a sound card, or ship training audio.
"""

import argparse
import shutil
from pathlib import Path

from scripts import mel_export, stress, vocos_export
from scripts import package_windows as pkg
from scripts.get_vision import download
from scripts.get_voice import ACCENTS

MEL_SOURCE = "44069a7bec1383d13f0e3549b41d104f5b9a0f48f3d1a4f0a5e70b922e5196a5"
DICTIONARY = "aa460ebba90de00fbbf3d41d121961f605b98667e45efb7920f127473b15515e"
LAYERS = {
    "voice_boundaries.npz": pkg.VOICE_BOUNDARIES,
    "voice_gestures.npz": pkg.VOICE_GESTURES,
    "voice_profile.npz": pkg.VOICE_PROFILE,
    "voice_dialogue.npz": pkg.VOICE_DIALOGUE,
    "voice_release.npz": pkg.VOICE_RELEASE,
    "voice_clusters.npz": pkg.VOICE_CLUSTERS,
    "voice_diction.npz": pkg.VOICE_DICTION,
    "voice_stress.bin": pkg.VOICE_STRESS,
    "voice_reactions.npz": pkg.VOICE_REACTIONS,
    "voice_expression.npz": pkg.VOICE_EXPRESSION,
}


def validate(path, expected):
    if path.is_symlink() or not path.is_file() or pkg.digest(path) != expected:
        raise ValueError(f"wrong speech asset {path}")


def setup(base):
    base.mkdir(parents=True, exist_ok=False)
    raw = Path("data/raw/tts")
    download(ACCENTS + "accents.json.gz", raw / "accents.json.gz", DICTIONARY)
    validate(raw / "accents.json.gz", DICTIONARY)
    stress.pack(raw, base)
    validate(base / "accent.bin", pkg.BASE["accent.bin"])
    for name, pin in LAYERS.items():
        src = Path("models", name)
        validate(src, pin)
        shutil.copyfile(src, base / name)
        validate(base / name, pin)
    mel = base / "mel"
    mel_export.export(Path("models/shiro-cl15.safetensors"), mel, sha256=MEL_SOURCE)
    vocos_export.export(download=True, output=mel / "vocos.onnx")
    for name, pin in pkg.MEL.items():
        validate(mel / name, pin)
    print("Verified accent table, acoustic model, vocoder and profiles.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    setup(parser.parse_args().base)
