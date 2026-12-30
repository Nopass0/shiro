"""Prepare public, nonmusical CC0 environmental sound effects for the listening test.

Eduardo Fonseca, Xavier Favory, Jordi Pons, Frederic Font, Xavier Serra.
FSD50K: an Open Dataset of Human-Labeled Sound Events. IEEE/ACM TASLP.
Only use metadata for clip selection, never for matching. Attribution, hashes
and the list of labels are preserved, but no audio goes into source control.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import csv
import hashlib
import io
import json
import math
import re
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

REV = "ccf1acaff12f3f4a4c10052dddafbb6d22152c9b"
URL = "https://huggingface.co/datasets/Fhrozen/FSD50k/resolve/" + REV + "/"
META = {
    "labels/dev.csv": "ce4ab5f01baa5a52b0ec892edaf137a7560743fce3a70155f8bf975c197ded1b",
    "labels/eval.csv": "ef861a4619691783bfceb7f43e1a395dcf969150ba4ad34dcb36b93abd26b3d6",
    "metadata/dev_clips_info_FSD50K.json": "b31a2eb130aea6d545d4b48511b24dfd0120420567a8d1066c52d54968bb3735",
    "metadata/eval_clips_info_FSD50K.json": "ced921d00c4f7ace86b92c259689a1a40a8452808e93235021165ad2d8b77e6c",
}
HOME = Path("runs/listening")
HOLD = ("Doorbell", "Bicycle_bell", "Keys_jangling", "Meow")
TYPES = (
    "Knock",
    "Clock",
    "Computer_keyboard",
    "Clapping",
    "Hammer",
    "Cutlery_and_silverware",
    "Finger_snapping",
    "Water_tap_and_faucet",
    "Slam",
    "Engine_starting",
    "Chink_and_clink",
    "Mechanical_fan",
    *HOLD,
)
EXCLUDE = {
    "Speech",
    "Human_voice",
    "Ringtone",
    "Music",
    "Singing",
    "Musical_instrument",
    "Speech_synthesizer",
    "Whispering",
    "Cheering",
}
SKIP = re.compile(
    r"music|tune|speech|ringtone|lyrics|song|singing|melody|radio|anthem|jingle|movie|"
    r"guitar|audio.game|piano|drums?|cartoon|copyright|instrumental|midi|television|"
    r"loop|sample.pack|track|synth|remix|melodi|soundtrack|studio.album|door.chime.tune",
    re.IGNORECASE,
)


def hash_of(b):
    return hashlib.sha256(b).hexdigest()


def fetch(path, limit):
    import requests

    for retry in range(3):
        try:
            with requests.get(URL + path, stream=True, timeout=(10, 40)) as response:
                response.raise_for_status()
                out = io.BytesIO()
                for block in response.iter_content(2**16):
                    if out.tell() + len(block) > limit:
                        raise ValueError("unexpected size")
                    out.write(block)
                return out.getvalue()
        except requests.RequestException:
            if retry == 2:
                raise
            time.sleep(1.5 + retry)


def metadata(folder, path):
    dest = folder / Path(path).name
    data = dest.read_bytes() if dest.is_file() else fetch(path, 30_000_000)
    if hash_of(data) != META[path]:
        raise ValueError("unrecognized manifest")
    if not dest.is_file():
        dest.write_bytes(data)
    return data


def selection(folder):
    by_type = defaultdict(list)
    for part in ("dev", "eval"):
        info = json.loads(metadata(folder, f"metadata/{part}_clips_info_FSD50K.json"))
        for row in csv.DictReader(
            io.StringIO(metadata(folder, f"labels/{part}.csv").decode())
        ):
            source = "test" if part == "eval" else row["split"]
            clip = row["fname"]
            meta = info[clip]
            if meta["license"] != "http://creativecommons.org/publicdomain/zero/1.0/":
                continue
            tags = set(row["labels"].split(","))
            classes = tags.intersection(TYPES)
            if len(classes) != 1 or tags & EXCLUDE or SKIP.search(str(meta)):
                continue
            label = classes.pop()
            if label in HOLD and part == "dev":
                continue
            assert clip.isdigit()
            by_type[source, label].append((clip, meta["uploader"]))
    rows = []
    # Disjoint uploader identities, one record per person per sound.
    prior = set()
    for source, quota in (("test", 13), ("val", 10), ("train", 21)):
        taken = set()
        for c, label in enumerate(TYPES):
            data = by_type[source, label]
            data.sort(key=lambda z: hash_of(("shiro-0|" + z[0]).encode()))
            people = set()
            for clip, author in data:
                if author in prior or author in people:
                    continue
                people.add(author)
                taken.add(author)
                rows.append((source, c, int(clip)))
                if len(people) >= quota:
                    break
        prior.update(taken)
    return sorted(rows)


def lookup(folder, row, download):
    import soundfile as sf
    from scipy.signal import resample_poly

    part, c, num = row
    path = folder / "pcm" / f"{num}.npz"
    if path.is_file():
        with np.load(path, allow_pickle=False) as z:
            assert z["id"] == num and z["code"] == c
            return str(z["sha"]), int(z["samples"]), str(z["pcm_sha"])
    if not download:
        return None
    subset = "eval" if part == "test" else "dev"
    raw = fetch(f"clips/{subset}/{num}.wav", 2**24)
    with sf.SoundFile(io.BytesIO(raw)) as sound:
        if not (
            sound.format in {"WAV", "WAVEX"}
            and sound.channels <= 2
            and 8000 <= sound.samplerate <= 96000
            and 0 < sound.frames <= 180 * sound.samplerate
        ):
            raise ValueError("unrecognized recording")
        x = sound.read(dtype="float32", always_2d=True).mean(1)
        sr = int(sound.samplerate)
    if not np.isfinite(x).all():
        raise ValueError("signal")
    div = math.gcd(sr, 16000)
    y = resample_poly(x, 16000 // div, sr // div)
    y = np.rint(np.clip(y * 32768, -32768, 32767)).astype("<i2")
    result = (hash_of(raw), len(y), hash_of(y.tobytes()))
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as f:
        np.savez(
            f, id=num, code=c, data=y, samples=len(y), sha=result[0], pcm_sha=result[2]
        )
    tmp.replace(path)
    return result


def build(folder, online, manifest, workers=4):
    (folder / "pcm").mkdir(exist_ok=True, parents=True)
    rows = selection(folder)
    print("split", Counter(x[0] for x in rows), flush=True)
    print(
        "classes",
        [
            (p, [sum(1 for r in rows if r[:2] == (p, c)) for c in range(len(TYPES))])
            for p in ("train", "val", "test")
        ],
        flush=True,
    )
    if not online:
        return
    dest = []
    with concurrent.futures.ThreadPoolExecutor(workers) as ex:
        for row, info in zip(
            rows, ex.map(lambda r: lookup(folder, r, online), rows), strict=True
        ):
            dest.append((*row, *info))
            if len(dest) % 50 == 0:
                print(len(dest), len(rows), flush=True)
    counts = Counter(r[-1] for r in dest)
    rows = [row for row in dest if counts[row[-1]] == 1]
    assert len({r[-1] for r in rows}) == len(rows)
    content = {
        "rev": REV,
        "excluded_duplicates": len(dest) - len(rows),
        "types": TYPES,
        "held_categories": HOLD,
        "clips": rows,
    }
    text = json.dumps(content, indent=2) + "\n"
    if manifest.exists():
        if manifest.read_text() != text:
            raise ValueError("recordings changed")
    else:
        manifest.write_text(text)
    print(len(rows), "verified", hash_of(text.encode()), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--home", type=Path, default=HOME)
    p.add_argument("--online", action="store_true")
    p.add_argument("--workers", type=int, default=4, choices=range(1, 7))
    p.add_argument(
        "--manifest", type=Path, default=Path("data/manifests/known_audio.json")
    )
    a = p.parse_args()
    build(a.home, a.online, a.manifest, a.workers)
