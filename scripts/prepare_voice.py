"""Filter aligned Sound utterances locally and write a private training archive."""

import argparse
import io
import json
import zipfile
from pathlib import Path

import numpy as np
import soundfile as sf

from bench.hearing import edit, read
from shira.hearing import Listener
from shira.language import clean

OMIT = {
    "studio-0-00",
    "studio-3-00",
    "studio-0-01",
    "studio-0-03",
    "studio-0-04",
    "studio-0-07",
    "studio-0-08",
    "studio-0-09",
    "studio-0-11",
    "studio-0-14",
    "studio-0-17",
    "studio-0-22",
    "studio-1-09",
    "studio-1-19",
    "studio-2-00",
    "studio-2-04",
    "studio-2-14",
    "studio-2-19",
    "studio-2-21",
    "studio-2-23",
    "studio-2-24",
    "studio-2-26",
    "studio-3-09",
    "studio-3-12",
    "studio-3-14",
    "studio-3-16",
    "studio-3-21",
    "studio-4-05",
    "studio-4-12",
    "studio-4-14",
    "studio-4-16",
    "studio-4-23",
    "studio-4-25",
    "studio-5-01",
    "studio-5-02",
    "studio-5-07",
    "studio-5-08",
    "studio-5-11",
    "studio-5-13",
    "studio-5-14",
    "studio-5-15",
}


def clip(wav, a, b):
    # Leave a short natural margin, remove long tails.
    x = wav[max(0, round((a - 0.19) * 16000)) : round((b + 0.2) * 16000)]
    levels = np.max(np.abs(x[: len(x) // 160 * 160].astype(float).reshape(-1, 160)), 1)
    idx = np.nonzero(levels > max(66, levels.max() * 0.012))[0]
    if not len(idx):
        return np.zeros(0, np.int16)
    start = max(0, (idx[0] - 6) * 160)
    end = min(len(x), (idx[-1] + 10) * 160)
    pcm = x[start:end].astype(np.float32)
    amp = min(5, 29800 / max(1, np.max(np.abs(pcm))))
    edge = np.linspace(0.0, 1.0, 120)
    pcm[:120] *= edge
    pcm[-120:] *= edge[::-1]
    return (pcm * amp).astype(np.int16)


def source(directory):
    for file in sorted(directory.glob("studio-*.json")):
        y = read(file.with_suffix(".wav"))
        for i, item in enumerate(json.loads(file.read_text(encoding="utf8"))):
            yield (
                f"{file.stem}-{i:02}",
                item["text"],
                clip(y, item["start"], item["end"]),
            )
    root = Path("assets/voice")
    for name, txt in json.loads(
        (root / "lines.json").read_text(encoding="utf8")
    ).items():
        y = read(root / (name + ".wav"))
        yield name, txt, clip(y, 0, len(y) / 16000)


def prepare(directory, out, skip):
    net = Listener(Path(".local/models"))
    out.mkdir(parents=True, exist_ok=True)
    checks = []
    manifest = []
    extra_index = 0
    with zipfile.ZipFile(out / "voice.zip", "w") as archive:
        for id, text, pcm in source(directory):
            heard = net.transcribe(pcm)
            a, b = clean(text), clean(heard)
            d = edit(a, b)
            usable = bool(
                len(pcm) > 6400
                and d <= max(0, len(a) // 22)
                and id not in skip
                and id not in OMIT
            )
            item = dict(
                id=id,
                text=text,
                asr=heard,
                edits=d,
                eligible=usable,
                seconds=len(pcm) / 16000,
            )
            print(
                id, "keep" if usable else "omit", d, a, "/", b if d else "", flush=True
            )
            checks.append(item)
            if not usable:
                continue
            buf = io.BytesIO()
            sf.write(buf, pcm, 16000, format="FLAC", subtype="PCM_16")
            audio = buf.getvalue()
            archive.writestr(id + ".flac", audio)
            extra = id.startswith(("studio-3-", "studio-4-", "studio-5-"))
            pos = extra_index if extra else len(manifest) - extra_index
            if extra:
                extra_index += 1
            manifest.append(
                dict(
                    id=id,
                    text=text,
                    seconds=item["seconds"],
                    split="valid" if pos % 10 == 4 else "train",
                    style=1
                    if id.startswith("studio-4-")
                    else 2
                    if id.startswith("studio-5-")
                    else 0,
                )
            )
        archive.writestr("manifest.json", json.dumps(manifest, ensure_ascii=False))
    (out / "checks.json").write_text(
        json.dumps(checks, indent=2, ensure_ascii=False) + "\n", encoding="utf8"
    )
    print(len(checks), len(manifest), sum(m["seconds"] for m in manifest), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("directory", type=Path)
    p.add_argument("--out", type=Path, default=Path("data/raw/voice"))
    p.add_argument("--skip", nargs="*", default=[])
    a = p.parse_args()
    prepare(a.directory, a.out, a.skip)
