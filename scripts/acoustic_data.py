"""Prepare private 2 kbit/s training sequences from approved Shiro studio takes."""

import argparse
import json
import zipfile
from pathlib import Path

import numpy as np
import sentencepiece as sp
import soundfile as sf

from shira.moss import encode, session


def load_audio(folder, name):
    if name.startswith("studio-"):
        stem, seq = name.rsplit("-", 1)
        segment = json.loads((folder / (stem + ".json")).read_text(encoding="utf8"))[
            int(seq)
        ]
        a, b = (
            round((segment["start"] - 0.08) * 48000),
            round((segment["end"] + 0.105) * 48000),
        )
        x, sr = sf.read(
            folder / (stem + ".wav"),
            start=max(0, a),
            stop=b,
            dtype="float32",
            always_2d=True,
        )
    else:
        x, sr = sf.read(
            Path("assets/voice") / (name + ".wav"), always_2d=True, dtype="float32"
        )
    if sr != 48000:
        from scipy.signal import resample_poly

        x = resample_poly(x, 48000, sr, axis=0)
    if x.shape[1] == 1:
        x = x.repeat(2, axis=1)
    return x


def pack(folder, manifest, models, dest, threads):
    with zipfile.ZipFile(manifest) as fp:
        rows = json.loads(fp.read("manifest.json"))
    # The old voice archive has three recordings using the retired name.
    rows = [r for r in rows if "шира" not in r["text"].lower()]
    existing = {r["id"] for r in rows}
    extras = json.loads(Path("assets/voice/lines.json").read_text("utf8"))
    for key in (
        "hello",
        "name",
        "link",
        "start",
        "greeting",
        "meet",
        "present",
        "stress",
        "warm",
        "invite",
        "see",
        "aha_full",
        "show",
        "guess",
        "steady",
        "ready",
        "wonder",
        "right",
        "idea",
        "break",
        "think",
        "continue",
        "win",
        "welcome",
    ):
        if key not in existing:
            style = (
                1
                if key in ("greeting", "welcome", "guess", "idea", "win", "present")
                else (
                    2 if key in ("steady", "warm", "break", "think", "continue") else 0
                )
            )
            split = "valid" if key in ("link", "idea", "continue") else "train"
            rows.append(
                {"id": key, "style": style, "split": split, "text": extras[key]}
            )
    spm = sp.SentencePieceProcessor(model_file=str(models / "tokenizer.model"))
    encoder = session(models / "moss_audio_tokenizer_encode.onnx", threads)
    templates = json.loads((models / "browser_poc_manifest.json").read_text("utf8"))[
        "prompt_templates"
    ]
    meta = {
        k: templates[n + "_token_ids"]
        for k, n in zip(
            ("prefix", "after", "suffix"),
            (
                "user_prompt_prefix",
                "user_prompt_after_reference",
                "assistant_prompt_prefix",
            ),
        )
    }
    data = {}
    tags = []
    frames = 0
    for i, r in enumerate(rows):
        x = load_audio(folder, r["id"])
        codes = encode(encoder, x)
        if len(codes) < 3 or len(codes) > 200 or codes.max() >= 1024 or codes.min() < 0:
            raise ValueError("invalid audio")
        data["a" + str(i)] = codes.astype("<i2")
        tags.append([r["id"], int(r["style"]), r["split"], spm.encode(r["text"])])
        frames += len(codes)
        if i % 10 == 0:
            print("encoded", i, frames, flush=True)
    meta.update(examples=tags)
    data["manifest"] = np.frombuffer(
        json.dumps(meta, separators=(",", ":")).encode(), dtype="u1"
    )
    dest.parent.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(dest, **data)
    print("done", len(rows), frames, frames * 0.08, dest.stat().st_size)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("--manifest", type=Path, default=Path("data/raw/voice2/voice.zip"))
    p.add_argument("--models", type=Path, default=Path("data/raw/moss"))
    p.add_argument("--dest", type=Path, default=Path("data/raw/voice2/tokens.npz"))
    p.add_argument("--threads", type=int, default=1)
    pack(**vars(p.parse_args()))
