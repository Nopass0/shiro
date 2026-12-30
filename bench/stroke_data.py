"""Collect local, version-pinned SVG corpora and render only selected glyphs.

No decompressed files or scripts from the packages are installed. Only the
train family is allowed in training. "dev" and "held" have separate callers.
"""

from __future__ import annotations

import argparse
import json
import re
import tarfile
from collections import Counter
from hashlib import sha256
from pathlib import Path

import cv2
import numpy as np

from bench.stroke_vocab import DATA
from scripts.get_vision import RAW, download
from shira.glyph_vocab import INDEX
from shira.glyphs import ink

ARCHIVES = (
    (
        "@phosphor-icons/core",
        "core-2.1.1.tgz",
        "313332be6190b724da24107addd781799b48bf76b13963f24501112ffe1baadd",
    ),
    (
        "@mdi/svg",
        "svg-7.4.47.tgz",
        "de92e5dc9ce46c392ab5c53aa7190b19f82b40cb48872a083f788c7e13e91fef",
    ),
    (
        "remixicon",
        "remixicon-3.5.0.tgz",
        "fb32e94751619301fc469d8d5d9b1cc0c2636533a2e754d9f26072a573643b0c",
    ),
    (
        "lucide-static",
        "lucide-static-0.468.0.tgz",
        "d87c47325f0b2ac3ad2d6f056889da32b8f1216eafe4ed6534bc02786effe8cc",
    ),
    (
        "heroicons",
        "heroicons-2.2.0.tgz",
        "6c3e9d04b8495c9512a91b0b08804f2c3614a8e5d7df39bbfe02b6450fb7c640",
    ),
    (
        "ionicons",
        "ionicons-7.4.0.tgz",
        "bf6c7b823ca6b5b75c0fe733c16610b726f68fb70d0b20cd5a3b5cecefadde5c",
    ),
)
PARTS = {"train": (0, 1, 2), "dev": (3,), "held": (4, 5)}
INSTRUCTION = sha256(DATA.encode()).hexdigest()
SIDE = 66


def correspondences(family):
    if family not in range(len(ARCHIVES)):
        raise ValueError("Unknown icon library")
    table = {}
    for line in DATA.splitlines():
        key, *options = line.split()
        if len(options) != len(ARCHIVES):
            raise ValueError(line)
        number = INDEX[key.replace("_", " ")]
        for name in options[family].split("/"):
            if name == "–":
                continue
            if name in table or not re.fullmatch("[a-z0-9-]+", name):
                raise ValueError(name)
            table[name] = number
    return table


def file_label(i, path):
    match = re.fullmatch(r"package/(.+)/([0-9a-z-]+)\.svg", path)
    if not match:
        return None
    directory, name = match.groups()
    if i == 0 and directory.startswith("assets/"):
        w = directory[7:]
        if w in ("thin", "light", "regular", "bold", "fill"):
            return name.removesuffix("-" + w)
    if i == 1 and directory == "svg":
        return name.removesuffix("-outline")
    if i == 2 and directory.startswith("icons/"):
        return re.sub("-(line|fill)$", "", name)
    if i == 3 and directory == "icons":
        return name
    if i == 4 and directory in ("24/outline", "24/solid", "20/solid", "16/solid"):
        return name
    if i == 5 and directory == "dist/svg":
        return re.sub("-(outline|sharp)$", "", name)
    return None


def render(svg):
    import cairosvg

    if not isinstance(svg, bytes) or not 0 < len(svg) <= 64000:
        raise ValueError("Unexpected SVG size")
    if re.search(
        rb"<(?:script|image|use|style|foreignobject|a\b)|\bhref\s*=|url\s*\(|<!DOCTYPE|<!ENTITY|@import|<\?xml-stylesheet",
        svg,
        re.IGNORECASE,
    ):
        raise ValueError("External or executable content")
    data = cairosvg.svg2png(
        bytestring=svg.replace(b"currentColor", b"black"),
        output_height=SIDE,
        output_width=SIDE,
    )
    frame = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_UNCHANGED)
    if frame.shape != (SIDE, SIDE, 4):
        raise ValueError("Missing alpha channel")
    mask = frame[:, :, 3]
    x, y, w, h = cv2.boundingRect(mask)
    if min(w, h) < 1 or mask.mean() > 245:
        raise ValueError("Empty glyph")
    return mask[y : y + h, x : x + w].copy()


def archive(family, online=False):
    directory = RAW / "signs"
    directory.mkdir(exist_ok=True, parents=True)
    package, name, ref = ARCHIVES[family]
    p = directory / name
    if online and not p.exists():
        download(f"https://registry.npmjs.org/{package}/-/{name}", p, ref)
    if p.stat().st_size > 16 * 2**20 or sha256(p.read_bytes()).hexdigest() != ref:
        raise ValueError(name)
    return p


def outlines(i, online=False):
    labels = correspondences(i)
    seen = set()
    with tarfile.open(archive(i, online), "r:gz") as z:
        for member in z:
            name = file_label(i, member.name)
            key = labels.get(name)
            if not key:
                continue
            if (
                member.name in seen
                or not member.isfile()
                or not 0 < member.size <= 64000
            ):
                raise ValueError("Unexpected archive member")
            seen.add(member.name)
            try:
                pattern = render(z.extractfile(member).read())
            except ValueError as exc:
                raise ValueError(member.name) from exc
            yield key, member.name, pattern


def scale(mask, size):
    h, w = mask.shape
    a, b = max(1, round(w * size / max(h, w))), max(1, round(h * size / max(h, w)))
    tile = cv2.resize(mask, (a, b), interpolation=cv2.INTER_AREA)
    return ink(cv2.copyMakeBorder(tile, 3, 3, 3, 3, cv2.BORDER_CONSTANT, value=0))


def populate(root, part, online=False):
    if root.resolve().is_relative_to(Path.cwd().resolve()):
        raise ValueError("Use local scratch outside this checkout")
    root.mkdir(parents=True, exist_ok=True)
    counts = {}
    for i in PARTS[part]:
        family = ARCHIVES[i][0]
        sizes = (
            (11, 13, 15, 16, 18, 21, 24, 29, 32, 42)
            if part == "train"
            else (12, 16, 23, 30)
        )
        inputs, targets, hashes = [], [], []
        for key, name, mask in outlines(i, online):
            targets.append(key)
            hashes.append(sha256(name.encode()).hexdigest()[:16])
            inputs.append(np.stack([scale(mask, s) for s in sizes]))
        dist = Counter(targets)
        report = {
            "classes": len(dist),
            "shapes": len(inputs),
            "total": len(inputs) * len(sizes),
            "maximum_per_class": max(dist.values()),
            "minimum_per_class": min(dist.values()),
            "sha256": ARCHIVES[i][-1],
            "map": INSTRUCTION,
        }
        counts[family] = report
        print(family, report, flush=True)
        np.savez(
            root / f"strokes-{i}.npz",
            x=np.stack(inputs),
            y=np.array(targets, np.int32),
            ids=hashes,
            sizes=sizes,
            map=INSTRUCTION,
            archive=ARCHIVES[i][-1],
        )
    (root / f"{part}-strokes.json").write_text(json.dumps(counts, indent=2) + "\n")


def samples(root, i):
    with np.load(root / f"strokes-{i}.npz", allow_pickle=False) as source:
        if (
            str(source["map"]) != INSTRUCTION
            or str(source["archive"]) != ARCHIVES[i][-1]
        ):
            raise ValueError("Stale training data")
        return source["x"], source["y"], source["sizes"]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("part", choices=PARTS)
    p.add_argument("--online", action="store_true")
    args = p.parse_args()
    cv2.setNumThreads(1)
    populate(args.root, args.part, args.online)
