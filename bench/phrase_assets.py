"""Verify the actual portable speech inputs before rendering a test or demo."""

import hashlib
from pathlib import Path
import json
from scripts import package_windows as layout


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def fingerprint(base, with_asr=True):
    checks = {"mel/" + key: v for key, v in layout.MEL.items()}
    checks["accent.bin"] = layout.BASE["accent.bin"]
    if with_asr:
        checks.update({"tone.onnx": layout.COMPACT_ASR})
        for name in ("asr_vocab.json", "vad.onnx"):
            checks[name] = layout.BASE[name]
    for k, v in vars(layout).items():
        if k.startswith("VOICE_") and isinstance(v, str) and len(v) == 64:
            name = k.lower() + (".bin" if k == "VOICE_STRESS" else ".npz")
            checks[name] = v
    for name, v in checks.items():
        if digest(Path(base) / name) != v:
            raise ValueError(
                f"wrong version of {name}. Supply --base pointing at the portable application's base directory."
            )
    return checks


def verify(base, folder, *, create=False, with_asr=True):
    manifest = Path(folder) / "acoustic-inputs.json"
    info = fingerprint(base, with_asr)
    if create:
        if manifest.exists():
            raise FileExistsError(
                "Choose a fresh output folder so inputs cannot be mixed"
            )
        manifest.write_text(
            json.dumps(info, indent=2, sort_keys=True) + "\n", encoding="utf8"
        )
    elif info != json.loads(manifest.read_text(encoding="utf8")):
        raise ValueError("speech inputs differ from the audio cache")
    return info
