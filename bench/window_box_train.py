"""Teach state recognition on native controls and procedurally drawn symbols."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import tarfile
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn

from bench.train_glyphs import FLUENT_SHA
from bench.window_select_train import SOURCES, read_export
from shira.optim import optimizer
from shira.window_box import (
    CLASSES,
    FORMAT,
    HIDDEN,
    WIDTH,
    BoxReader,
    candidates,
    patches,
)

FONTS = (
    "noto/NotoSans-Regular.ttf",
    "noto/NotoSans-Bold.ttf",
    "dejavu/DejaVuSans.ttf",
    "dejavu/DejaVuSerif.ttf",
)
FONT_DIR = Path("/usr/share/fonts/truetype")
ICON_FILE = Path("data/raw/fluent.tgz")


def backgrounds(rng):
    """Non-targets like a menu icon, number, currency glyph or isolated О."""
    import cairosvg
    from PIL import Image, ImageDraw, ImageFont

    letters = np.array(
        list("АБВГДЕЁЖЗИЙКЛМНОПРСТУФХЦЧШЩЪЫЬЭЮЯABCDEFHIJKLMOPQRSTUVXYZ0123456789₽€$%")
    )
    for i in range(36):
        font = ImageFont.truetype(
            str(FONT_DIR / FONTS[i % len(FONTS)]), int(rng.integers(13, 25))
        )
        tile = Image.new("L", (620, 512), 0)
        draw = ImageDraw.Draw(tile)
        for j in range(14):
            for k in range(5):
                value = "".join(rng.choice(letters, int(rng.integers(1, 8))))
                if rng.random() < 0.5:
                    value = value.title()
                draw.text(
                    (5 + 124 * k, 36 * j),
                    value,
                    font=font,
                    fill=int(rng.integers(91, 256)),
                )
        yield np.asarray(tile)

    if hashlib.sha256(ICON_FILE.read_bytes()).hexdigest() != FLUENT_SHA:
        raise ValueError("Unexpected Fluent archive")
    icons = []
    with tarfile.open(ICON_FILE, "r:gz") as archive:
        for entry in archive:
            name = re.fullmatch(
                r"package/icons/(\w+)_20_(regular|filled)\.svg", entry.name
            )
            if not name or re.search(
                "checkbox|checkmark|radio|square|circle|dot|presence|record|box",
                name[1],
            ):
                continue
            icons.append(archive.extractfile(entry).read())
    for batch in np.array_split(rng.choice(len(icons), 768, replace=False), 8):
        cells = []
        for n in batch:
            png = cairosvg.svg2png(
                bytestring=icons[n], output_width=40, output_height=40
            )
            im = cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_UNCHANGED)
            if im.ndim != 3 or im.shape[2] != 4:
                raise ValueError("Expected icon alpha plane")
            side = int(rng.integers(12, 36))
            cell = np.zeros((40, 40), np.uint8)
            cell[2 : side + 2, 2 : side + 2] = cv2.resize(
                im[..., 3], (side, side), interpolation=cv2.INTER_AREA
            )
            cells.append(cell)
        yield np.vstack(
            [np.hstack(cells[i : i + 12]) for i in range(0, len(cells), 12)]
        )


def negatives(rng):
    for g in backgrounds(rng):
        for inverse in (0, 1):
            gray = g if not inverse else 255 - g
            gray = cv2.GaussianBlur(gray, (3, 3), rng.uniform(0.2, 0.71))
            boxes, _ = candidates(gray)
            if len(boxes) > 152:
                boxes = boxes[rng.choice(len(boxes), 152, replace=False)]
            if len(boxes):
                yield patches(gray, boxes), np.zeros(len(boxes), np.int64)


def native(split, rng):
    for path in SOURCES.values():
        for im, tasks in read_export(path, split):
            g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
            targets = []
            for row in tasks:
                if row.kind not in ("check", "radio"):
                    continue
                left, top, _, bottom = row.box
                # Native Win32 control bodies are larger than the 13px glyph.
                # The constructor's marked row is independent of its label.
                radio = row.kind == "radio"
                column = int(radio) ^ (row.page % 2)
                index = (row.index - 4) % 3
                checked = (row.page + column) % 3 == index
                targets.append(
                    (left + 6.5, (top + bottom) / 2, 1 + 2 * radio + checked)
                )
            for scale, inverse in (
                (1, False),
                (1.34, False),
                (1.1, True),
                (0.94, True),
            ):
                gray = cv2.resize(g, None, fx=scale, fy=scale)
                if inverse:
                    gray = 255 - gray
                if scale != 1:
                    gain = rng.uniform(0.6, 1.0)
                    gray = cv2.convertScaleAbs(gray, alpha=gain, beta=18)
                    gray = cv2.GaussianBlur(gray, (3, 3), rng.uniform(0.30, 0.72))
                yield (
                    gray,
                    [
                        (x * scale, y * scale, label, 13 * scale)
                        for x, y, label in targets
                    ],
                )


def glyph(rng, n, variant):
    # High-resolution drawing allows smooth fractional-width anti-aliasing.
    side = 62
    shape = np.zeros((side, side), np.uint8)
    value = (
        int(rng.integers(16, 106))
        if rng.random() < 0.55
        else int(rng.integers(161, 256))
    )
    shape.fill(value)
    sign = 1 if value < 128 else -1
    strength = int(rng.integers(12, min(170, abs(255 - value) if sign == 1 else value)))
    border = value + sign * strength
    fg = int(np.clip(value + sign * rng.integers(65, 227), 0, 255))
    ink = int(np.clip(value + sign * rng.uniform(-0.06, 0.58) * strength, 0, 255))
    checked = n in (2, 4)
    width = int(rng.integers(2, 6))
    radius = int(rng.integers(2, 12))
    if n < 3:

        def box(pad, shade):
            offset = 11 + pad
            edge = side - offset - 1
            r = max(0, radius - pad)
            cv2.rectangle(shape, (offset + r, offset), (edge - r, edge), shade, -1)
            cv2.rectangle(shape, (offset, offset + r), (edge, edge - r), shade, -1)
            for u in (offset + r, edge - r):
                for v in (offset + r, edge - r):
                    cv2.circle(shape, (u, v), r, shade, -1)

        if checked and rng.random() < 0.32:
            ink = border = int(np.clip(value + sign * rng.integers(60, 195), 0, 255))
            fg = value
        box(0, border)
        box(width, ink)
        if checked:
            points = np.array([[17, 31], [27, 41], [45, 19]], np.int32)
            points += rng.integers(-3, 4, (3, 2), dtype=np.int32)
            cv2.polylines(shape, [points], False, fg, int(rng.integers(2, 7)))
    else:
        cv2.circle(shape, (30, 30), 20, border, -1)
        cv2.circle(shape, (30, 30), 20 - width, ink, -1)
        if checked:
            cv2.circle(shape, (30, 30), int(rng.integers(7, 13)), fg, -1)
    if variant == 1:
        # Negative examples for the detector: text fragments, arrows, a
        # framed cross, navigation dots, a square containing other glyphs.
        which = int(rng.integers(4))
        if which != 1:
            shape.fill(value)
        if which == 0:
            cv2.line(shape, (0, 15), (60, 15), border, width)
            cv2.line(shape, (21, 10), (21, 60), fg, width + 1)
        elif which == 1:
            cv2.line(shape, (18, 18), (43, 43), fg, 4)
            cv2.line(shape, (18, 43), (43, 18), fg, 4)
        elif which == 2:
            cv2.fillConvexPoly(
                shape, np.array([[10, 21], [30, 43], [49, 21]], np.int32), fg
            )
        else:
            cv2.putText(
                shape,
                rng.choice(list("013579UPDTakSO")),
                (9, 47),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.6,
                fg,
                width,
            )
    return shape


def drawings(rng, count):
    for _ in range(count):
        boxes = []
        labels = []
        images = []
        for i in range(96):
            n = 1 + i % 4
            bad = i % 5 == 0
            img = glyph(rng, n, int(bad))
            size = int(rng.integers(16, 45))
            image = cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)
            if rng.random() < 0.5:
                image = cv2.GaussianBlur(image, (3, 3), rng.uniform(0.24, 0.81))
            w = int(np.round(size * 0.65))
            left = (size - w) / 2
            shift = rng.uniform(-0.8, 0.8, 2)
            scale = rng.uniform(0.89, 1.16)
            x = i % 12 * 48
            y = i // 12 * 48
            boxes.append(
                [
                    x + left + shift[0] + (1 - scale) * w / 2,
                    y + left + shift[1] + (1 - scale) * w / 2,
                    w * scale,
                    w * scale,
                ]
            )
            images.append(
                cv2.copyMakeBorder(
                    image, 0, 48 - size, 0, 48 - size, cv2.BORDER_REPLICATE
                )
            )
            labels.append(0 if bad else n)
        canvas = np.vstack(
            [np.hstack(images[j : j + 12]) for j in range(0, len(images), 12)]
        )
        yield patches(canvas, boxes), np.asarray(labels)


def collect(split, rng):
    x, y = [], []
    missed = total = 0
    for image, targets in native(split, rng):
        boxes, complete = candidates(image)
        assert complete
        features = patches(image, boxes)
        u, v, w, h = boxes.astype(np.float32).T
        cx, cy = u + w / 2, v + h / 2
        labels = np.zeros(len(boxes), np.int64)
        for a, b, kind, size in targets:
            near = (np.abs(cx - a) <= size * 0.23) & (np.abs(cy - b) <= size * 0.23)
            acceptable = (
                (w >= size * 0.77)
                & (h >= size * 0.77)
                & (w <= size * 1.28)
                & (h <= size * 1.28)
            )
            labels[near] = -1
            labels[near & acceptable] = kind
            missed += int(not (near & acceptable).any())
            total += 1
        x.append(features[labels >= 0])
        y.append(labels[labels >= 0])
    if split == "train":
        for features, labels in drawings(rng, 160):
            x.append(features)
            y.append(labels)
        for features, labels in negatives(rng):
            x.append(features)
            y.append(labels)
    return np.concatenate(x), np.concatenate(y), missed, total


def train(cache, path, seed=15271, epochs=12):
    cv2.setNumThreads(1)
    rng = np.random.default_rng(seed)
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    if not cache.is_file():
        x, y, missed, total = collect("train", rng)
        print("train", x.shape, missed, total, flush=True)
        xx, yy, dev_missed, dev_total = collect("dev", rng)
        print("dev", xx.shape, dev_missed, dev_total, flush=True)
        np.savez_compressed(
            cache,
            x=x,
            y=y,
            dev_x=xx,
            dev_y=yy,
            counts=[missed, total, dev_missed, dev_total],
            seed=seed,
        )
    with np.load(cache, allow_pickle=False) as bank:
        if bank["seed"] != seed:
            raise ValueError("wrong training seed")
        xs = torch.from_numpy(bank["x"])
        ys = torch.from_numpy(bank["y"])
        dx, dy = bank["dev_x"], bank["dev_y"]
        counts = bank["counts"].tolist()
    rng = np.random.default_rng(seed)
    model = nn.Sequential(
        nn.Linear(WIDTH, HIDDEN), nn.SiLU(), nn.Linear(HIDDEN, CLASSES)
    )
    opt = optimizer("shira", model.parameters(), 0.008)
    loss = nn.CrossEntropyLoss()
    curve = []
    for epoch in range(epochs):
        for ids in np.array_split(rng.permutation(len(ys)), 80):
            pred = model(xs[ids] + 0.035 * torch.randn_like(xs[ids]))
            err = loss(pred, ys[ids])
            opt.zero_grad(set_to_none=True)
            err.backward()
            opt.step()
        if epoch in (0, 4, 9, 17, epochs - 1):
            with torch.inference_mode():
                v = loss(model(torch.from_numpy(dx)), torch.from_numpy(dy))
                curve.append([epoch + 1, round(float(v), 6)])
                print("validation", curve[-1], flush=True)
    a, b, c, d = [p.detach().numpy() for p in model.parameters()]
    np.savez_compressed(path, weight=a.T, bias=b, head=c.T, offset=d, version=FORMAT)
    model_np = BoxReader(path)
    p = model_np.scores(dx)
    pred = p.argmax(1)
    pred[p.max(1) < 0.85] = 0
    report = {
        "parameters": sum(z.numel() for z in model.parameters()),
        "seed": seed,
        "epochs": epochs,
        "curve": curve,
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "class_order": ["other", "unchecked", "checked", "radio_off", "radio_on"],
        "sources": {
            "icons_sha256": FLUENT_SHA,
            "icons": 768,
            "fonts": {
                name: hashlib.sha256((FONT_DIR / name).read_bytes()).hexdigest()
                for name in FONTS
            },
        },
        "proposal_train_counts": np.bincount(ys.numpy()).tolist(),
        "proposal_dev_confusion": np.bincount(CLASSES * dy + pred, minlength=CLASSES**2)
        .reshape(CLASSES, CLASSES)
        .tolist(),
        "native_proposals": {
            "train_missed": counts[0],
            "total_train": counts[1],
            "dev_missed": counts[2],
            "total_dev": counts[3],
        },
        "drawings": 160 * 96,
    }
    print(json.dumps(report), flush=True)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("cache", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--report", type=Path)
    a = parser.parse_args()
    result = train(a.cache, a.out)
    if a.report:
        a.report.write_text(json.dumps(result, indent=2) + "\n", encoding="utf8")
