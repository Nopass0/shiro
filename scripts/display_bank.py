"""Collect distinct printed words from a screen teacher and low-DPI text.

Pseudo-labels are frozen separately. The 21 and 27 August OS-Atlas captures
and Noto fonts never enter the training sampler. No personal recordings.
"""

from __future__ import annotations

import argparse
import collections
import gzip
import io
import json
import time
import zipfile
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from scripts.russian_panels import TRAIN, sets
from shira.printnet import crop, label


def font_pack(dest, root):
    names = [
        name + ".ttf"
        for prefix, variants in (
            ("DejaVuSans", ("", "-Bold", "Condensed", "Condensed-Bold")),
            ("LiberationSans", ("-Regular", "-Bold", "-Italic", "-BoldItalic")),
            ("NotoSans", ("-Regular", "-Bold")),
        )
        for name in (prefix + suffix for suffix in variants)
    ]
    dest.parent.mkdir(exist_ok=True, parents=True)
    with zipfile.ZipFile(dest, "w", zipfile.ZIP_DEFLATED) as z:
        for name in names:
            if name.startswith("Noto"):
                source = Path("assets/fonts") / name
            else:
                source = next(root.rglob(name))
            z.write(source, name)


def real(root, allow_partial):
    counts = collections.Counter()
    files = set()
    with gzip.open(root / "clear.npz", "rt", encoding="utf8") as f:
        while True:
            try:
                line = f.readline()
            except EOFError:
                if allow_partial:
                    break
                raise
            if not line:
                break
            name, w, h, rows = json.loads(line)
            if name.startswith(("20240821", "20240827")):
                continue
            if name in files:
                raise ValueError("duplicate screen")
            files.add(name)
            img = cv2.imread(str(root / (name[:-4] + ".jpg")), 0)
            assert img.shape == (h, w)
            for x, y, r, b, word, confidence in rows:
                if not (confidence >= 0.969 and 2 <= len(word) <= 18):
                    continue
                word = word.lower().replace("ё", "е")
                target = label(word)
                if (
                    len(target) != len(word)
                    or counts[word] >= 12
                    or b - y < 8
                    or r - x < 7
                ):
                    continue
                if any(c.isalpha() and not c.isascii() for c in word):
                    continue
                pic = crop(img, (x, y, r, b), 23)
                if pic.max() < 128:
                    continue
                counts[word] += 1
                yield word, pic
    print("screen train", len(files), len(counts), sum(counts.values()), flush=True)


def small(archive, terms, n, seed):
    import functools

    rng = np.random.default_rng(seed)
    with zipfile.ZipFile(archive) as z:
        bank = {
            k: z.read(k)
            for k in sorted(z.namelist())
            if k.endswith(".ttf") and not k.startswith("Noto")
        }
    with zipfile.ZipFile(terms) as z:
        words = json.loads(z.read("terms.json"))

    @functools.lru_cache(maxsize=160)
    def font(name, size):
        return ImageFont.truetype(io.BytesIO(bank[name]), size)

    def pick(seq):
        return seq[int(rng.integers(len(seq)))]

    files = list(bank)
    terms = [s for row in sets(TRAIN) for s in row]
    canvas = Image.new("L", (660, 54))
    g = ImageDraw.Draw(canvas)
    for _ in range(n):
        lang = pick(["ru", "ru", "en"])
        token = pick(words[lang])
        mode = rng.random()
        if mode < 0.12:
            token = pick(terms)
        elif mode < 0.34:
            token = token[:9] + " " + pick(words[lang])[:8]
        elif mode < 0.53:
            token = token[:10] + " " + str(int(rng.integers(0, 50000)))
        elif mode < 0.60:
            token = str(int(rng.integers(1, 10000000)))
        token = token[:18].strip()
        if len(label(token)) != len(token) or not token:
            continue
        token = (
            token.upper()
            if rng.random() < 0.14
            else token.capitalize()
            if rng.random() < 0.63
            else token
        )
        size = int(rng.integers(10, 23))
        face = font(pick(files), size)
        canvas.paste(0, (0, 0, 660, 54))
        g.text((9, 33), token, font=face, fill=255, anchor="ls")
        l, u, r, b = canvas.getbbox()
        img = np.asarray(canvas.crop((l - 3, u - 3, r + 3, b + 3)))
        if rng.random() < 0.37:
            img = cv2.GaussianBlur(img, (3, 3), float(rng.uniform(0.24, 0.61)))
        yield token, crop(img, (0, 0, img.shape[1], img.shape[0]), 23)


def bank(a):
    start = time.monotonic()
    cv2.setNumThreads(1)
    dest = a.root / "display.npz"
    data = []
    for word, img in real(a.root, a.allow_partial):
        data.append((word, img))
    count = len(data)
    print("real", count, time.monotonic() - start)
    for word, img in small(a.fonts, a.terms, a.low, a.seed):
        data.append((word, img))
    np.random.default_rng(a.seed).shuffle(data)
    n = len(data)
    t = np.zeros((n, 20), np.uint8)
    lengths = np.zeros(n, np.uint8)
    widths = np.zeros(n, np.uint8)
    x = np.zeros((n, 32, 192), np.uint8)
    for i, (word, img) in enumerate(data):
        ids = label(word)
        t[i, : len(ids)] = ids
        lengths[i] = len(ids)
        x[i, :, :-5] = img[:, 5:]
        widths[i] = max(1, cv2.boundingRect(x[i])[2])
    np.savez(dest, x=x, t=t, widths=widths, lengths=lengths, real=count)
    print("bank", n, "real", count, "s", time.monotonic() - start)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path("runs/atlas"))
    p.add_argument("--fonts", type=Path, default=Path("data/raw/voice/fontru.npz"))
    p.add_argument("--terms", type=Path, default=Path("data/raw/voice/terms.npz"))
    p.add_argument("--pack", type=Path)
    p.add_argument("--low", type=int, default=55000)
    p.add_argument("--seed", type=int, default=7863)
    p.add_argument("--allow-partial", action="store_true")
    args = p.parse_args()
    if args.pack:
        font_pack(args.fonts, args.pack)
    else:
        bank(args)
