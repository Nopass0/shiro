"""Make a local training bank of Russian and Latin word crops using pinned terms.

User files and screen recordings never enter this corpus. Keep the Noto family
and the test controls out of the rendered bank.
"""

from __future__ import annotations

import argparse
import collections
import functools
import io
import json
import re
import string
import time
import zipfile
from itertools import islice
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from shira.printnet import ALPHABET, label

from .russian_panels import TRAIN, sets


def pack(source, output):
    counts = collections.Counter()
    with Path("data/raw/qa.jsonl").open(encoding="utf8") as qa:
        for line in islice(qa, 15000):
            counts.update(
                w.lower()
                for w in re.findall("[а-яА-ЯёЁ]{3,20}", json.loads(line)["question"])
            )
    ru = [w for w, n in counts.most_common(10000) if n >= 3]
    en = set()
    for name, items in json.loads((source / "labels.json").read_text("utf8")).items():
        if name.startswith(("20240821", "20240827")):
            continue
        for item in items:
            en.update(
                m.lower() for m in re.findall("[a-zA-Z]{3,20}", item["instruction"])
            )
    with zipfile.ZipFile(output, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr(
            "terms.json", json.dumps({"ru": ru, "en": sorted(en)}, ensure_ascii=False)
        )


def render(fonts, terms, n, seed, out):
    start = time.monotonic()
    rng = np.random.default_rng(seed)
    cv2.setNumThreads(1)
    with zipfile.ZipFile(fonts) as z:
        families = {
            k: z.read(k)
            for k in sorted(z.namelist())
            if k.endswith(".ttf") and not k.startswith("Noto")
        }
    pool = list(families.keys())
    with zipfile.ZipFile(terms) as z:
        table = json.loads(z.read("terms.json"))
    words = [s for s in table["ru"] + table["en"] if len(s) <= 16]
    phrases = [s for row in sets(TRAIN) for s in row if len(label(s)) <= 18]
    latin = string.ascii_lowercase
    cyrillic = ALPHABET[26:58]
    digits = string.digits

    @functools.lru_cache(maxsize=128)
    def get(name, size):
        return ImageFont.truetype(io.BytesIO(families[name]), size)

    x = np.zeros((n, 32, 192), np.uint8)
    t = np.zeros((n, 20), np.uint8)
    lengths = np.zeros(n, np.uint8)
    widths = np.zeros(n, np.uint8)

    def pick(items):
        return items[int(rng.integers(len(items)))]

    canvas = Image.new("L", (640, 64))
    draw = ImageDraw.Draw(canvas)
    for i in range(n):
        frac = rng.random()
        if frac < 0.43:
            word = words[i % len(words)] if i < 2 * len(words) else pick(words)
        elif frac < 0.56:
            word = pick(phrases)
        elif frac < 0.7:
            word = pick(words)[:9] + " " + pick(words)[:8]
        elif frac < 0.78:
            word = pick(words)[:10] + " " + str(int(rng.integers(1500)))
        else:
            charset = pick((cyrillic, latin, digits, latin + digits, cyrillic + digits))
            word = "".join(pick(charset) for _ in range(int(rng.integers(1, 13))))
        case = rng.random()
        word = (
            word.upper() if case < 0.13 else word.capitalize() if case < 0.63 else word
        )
        target = label(word)
        if not 1 <= len(target) <= 20:
            raise ValueError(word)
        name = pick(pool)
        font = get(name, int(rng.integers(18, 37)))
        canvas.paste(0, (0, 0, 640, 64))
        draw.text((6, 44), word, fill=255, font=font, anchor="ls")
        l, u, r, b = canvas.getbbox()
        h = b - u
        w = r - l
        ratio = min(24 / h, 184 / w)
        height = max(3, round(h * ratio))
        width = max(2, round(w * ratio))
        y = (32 - height) // 2
        crop = np.asarray(canvas.crop((l, u, r, b)))
        x[i, y : y + height, :width] = cv2.resize(
            crop, (width, height), interpolation=cv2.INTER_AREA
        )
        widths[i] = width
        lengths[i] = len(target)
        t[i, : len(target)] = target
        if i % 20000 == 0:
            print(i, round(time.monotonic() - start, 2), flush=True)
    out.parent.mkdir(exist_ok=True, parents=True)
    np.savez(out, x=x, t=t, lengths=lengths, widths=widths)
    print(
        "finished",
        n,
        out.stat().st_size,
        round(time.monotonic() - start, 2),
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--fonts", type=Path, default=Path("data/raw/voice/fontru.npz"))
    p.add_argument("--terms", type=Path, default=Path("data/raw/voice/terms.npz"))
    p.add_argument("--out", type=Path, default=Path("runs/atlas/glyphs.npz"))
    p.add_argument("--count", type=int, default=144000)
    p.add_argument("--seed", type=int, default=3755)
    p.add_argument("--pack", type=Path)
    a = p.parse_args()
    if a.pack:
        pack(a.pack, a.terms)
    render(a.fonts, a.terms, a.count, a.seed, a.out)
