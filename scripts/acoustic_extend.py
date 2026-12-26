"""Assemble reviewed synthetic utterances without publishing audio or voice IDs.

For a new dataset provide an explicit list of approved rows, not the take names
below. This selection is tied to the studio review of 2026-12-26.
"""

from __future__ import annotations

import argparse
import json
import re
import unicodedata
from collections import Counter
from pathlib import Path

import numpy as np
import sentencepiece as sp
import soundfile as sf

from shira.moss import encode, session

# In an audio take, row numbers are zero-based. Discard rows with
# pronunciation errors, voice drift or unintentional stage directions.
REVIEW = {
    "pick01": (18, [], [6, 7, 9, 14, 16], [2, 10, 17], [8, 12]),
    "pick02": (10, [1, 7], [3], [4, 8], [6]),
    "rus01": (24, [10], [1, 4, 5, 15, 20, 22], [0, 8, 11, 13, 23], [7, 19]),
    "pick04": (
        26,
        [11, 14, 21, 22],
        [6, 7, 13, 16, 24],
        [3, 5, 12, 18, 23, 25],
        [9, 15],
    ),
    "flow01": (10, [0, 1, 2, 3, 7, 9], [5], [8], [4]),
    "flow02": (18, [1, 3, 5, 7, 10], [6, 8, 9, 14, 16], [4, 11, 12, 15, 17], [2]),
}


def reviewed():
    for name, (count, discard, calm, bright, valid) in REVIEW.items():
        for i in range(count):
            if i not in discard:
                style = (
                    2
                    if i in calm
                    else 1
                    if i in bright
                    else 3
                    if name.startswith("pick")
                    else 0
                )
                yield {
                    "source": name,
                    "row": i,
                    "style": style,
                    "split": "validation2" if i in valid else "train",
                }


def normalize(t):
    t = re.sub(r"\[[^]]*\]", " ", t)
    t = unicodedata.normalize("NFC", t).replace("\u0301", "")
    for a, b in (
        ("ШИро", "Широ"),
        ("Широу", "Широ"),
        ("Приве-ет", "Привет"),
        ("подожди-и", "подожди"),
        ("ла-адно", "ладно"),
        ("красиииво", "красиво"),
        ("пожа-алуйста", "пожалуйста"),
        ("Во-от", "Вот"),
    ):
        t = t.replace(a, b)
    s = " ".join(t.split())
    if (
        not 1 <= len(s) <= 360
        or not re.search("[а-яёА-ЯЁ]", s)
        or any(c in s for c in "[]")
    ):
        raise ValueError("invalid transcription")
    return s


def clip(root, source, i):
    if not re.fullmatch("[a-zA-Z0-9_-]+", source) or type(i) is not int or i < 0:
        raise ValueError("invalid source")
    rows = json.loads((root / f"{source}.json").read_text(encoding="utf-8"))
    r = rows[i]
    left, right = r["start"], r["end"]
    margin1 = 0.24 if not i else min(0.24, (left - rows[i - 1]["end"]) * 0.5)
    margin2 = (
        0.22 if i + 1 == len(rows) else min(0.22, (rows[i + 1]["start"] - right) * 0.5)
    )
    if not 0 <= left < right <= left + 15.0 or min(margin1, margin2) < 0:
        raise ValueError("invalid studio alignment")
    x, rate = sf.read(
        root / f"{source}.wav",
        dtype="float32",
        always_2d=True,
        start=max(0, round((left - margin1) * 48000)),
        stop=round((right + margin2) * 48000),
    )
    if rate != 48000 or x.shape[1] != 2 or not np.isfinite(x).all():
        raise ValueError("need stereo 48 kHz")
    blocks = len(x) // 480
    a = x[: blocks * 480].mean(axis=1).reshape(blocks, 480)
    level = np.sqrt(np.mean(a * a, axis=1))
    active = np.flatnonzero(level > max(0.0019, float(level.max()) * 0.017))
    if len(active) < 30:
        raise ValueError("insufficient active speech")
    # Retain natural breaks inside a line. Keep quiet context for the tokenizer.
    x = x[max(0, active[0] - 9) * 480 : (active[-1] + 16) * 480].copy()
    x[:240] *= np.linspace(0, 1, 240, dtype=np.float32)[:, None]
    x[-240:] *= np.linspace(1, 0, 240, dtype=np.float32)[:, None]
    return x, normalize(r["text"])


def run(args):
    with np.load(args.initial, allow_pickle=False) as f:
        meta = json.loads(f["manifest"].tobytes())
        values = {k: f[k] for k in f.files if k != "manifest"}
    spm = sp.SentencePieceProcessor(model_file=str(args.models / "tokenizer.model"))
    encoder = session(args.models / "moss_audio_tokenizer_encode.onnx", args.threads)
    used = {t[0] for t in meta["examples"]}
    phrases = {tuple(t[3]) for t in meta["examples"]}
    initial = len(used)
    selection = (
        json.loads(args.list.read_text("utf8")) if args.list else list(reviewed())
    )
    for entry in selection:
        name, i = entry["source"], entry["row"]
        key = f"{name}-{i:02}"
        if key in used:
            raise ValueError(f"duplicate {key}")
        speech, text = clip(args.folder, name, i)
        ids = spm.encode(text)
        if tuple(ids) in phrases:
            print("already present", key, flush=True)
            continue
        if spm.unk_id() in ids:
            print("unknown token", key, flush=True)
            continue
        speech_codes = encode(encoder, speech)
        if (
            not 3 <= len(speech_codes) <= 200
            or speech_codes.shape[1:] != (16,)
            or speech_codes.max() >= 1024
            or speech_codes.min() < 0
        ):
            raise ValueError("invalid codes")
        index = len(meta["examples"])
        used.add(key)
        phrases.add(tuple(ids))
        values[f"a{index}"] = speech_codes.astype("<i2")
        row = [key, entry["style"], entry["split"], ids]
        if row[1] not in range(4) or row[2] not in {"train", "validation2"}:
            raise ValueError("invalid split")
        meta["examples"].append(row)
        if (index - initial + 1) % 10 == 0:
            print("encoded", index - initial + 1, flush=True)
    frame_count = sum(len(x) for x in values.values())
    counts = dict(Counter(r[2] for r in meta["examples"]))
    values["manifest"] = np.frombuffer(
        json.dumps(meta, separators=(",", ":")).encode(), dtype="u1"
    )
    args.out.parent.mkdir(exist_ok=True, parents=True)
    with args.out.with_suffix(".tmp").open("wb") as f:
        np.savez_compressed(f, **values)
    args.out.with_suffix(".tmp").replace(args.out)
    print(counts, frame_count, frame_count * 0.08, args.out.stat().st_size)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("--initial", type=Path, default=Path("data/raw/voice2/shiro.npz"))
    p.add_argument("--models", type=Path, default=Path("data/raw/moss"))
    p.add_argument("--list", type=Path)
    p.add_argument("--out", type=Path, default=Path("data/raw/voice2/connected.npz"))
    p.add_argument("--threads", type=int, default=1)
    run(p.parse_args())
