"""Post-study verification. Fresh Win32 boards projected on unseen photo angles.

Only the views are new photographs. Every caption scored here is generated in
a private window, including visually repeated labels and identifiers differing
by a single digit. Complete labels also occurring in longer phrases are
considered ambiguous. A different original-photo study is never pooled here.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import subprocess
import tempfile
from collections import Counter, defaultdict
from dataclasses import asdict
from pathlib import Path

import cv2
import numpy as np

from bench import window_swift_cache as old
from bench.window_dialog import pages, run
from bench.window_lens_eval import Query, grade, group
from bench.window_photo import overlay, steep
from scripts.open_puzzles import CC, IMAGES, ROOT, digest
from shira.panel import UNIT, polygon
from shira.window_swift import PreviewLens, allow_preview

BASE = Path("data/window-swift")
MANIFEST = BASE / "contrast.json"
FORMS = BASE / "wine"
LOCK = Path("reports/window-contrast-freeze.json")
SOURCE = "bench/window_contrast.c"
N = 12


def registry():
    if (
        digest(MANIFEST.read_bytes().replace(b"\r\n", b"\n"))
        != "2d719627ab9f028d276ea4c2351a5323dcd28efb48739a9867819750041f155d"
    ):
        raise ValueError("Unexpected quadrilaterals")
    previous = dict(old.registry())
    for src, _, field in old.PRIOR:
        previous.update(json.loads(Path(src).read_text("utf8"))[field])
    ids = set(previous)
    accounts, names, hashes = map(
        set, zip(*(old.identities(row) for row in previous.values()), strict=True)
    )
    for f in [*Path("data").glob("panel_*.json"), Path("data/photo_labels.json")]:
        ids.update(json.loads(f.read_text("utf8")))
    items = json.loads(MANIFEST.read_text("utf8"))
    if items["license"] != CC or len(items["photos"]) != 48:
        raise ValueError("Unexpected image count or licence")
    for key, row in items["photos"].items():
        account, name, checksum = old.identities(row)
        if (
            key in ids
            or not name
            or account in accounts
            or name in names
            or checksum in hashes
        ):
            raise ValueError("Repeated photo or photographer")
        if len(key) != 16 or any(c not in "0123456789abcdef" for c in key):
            raise ValueError("Invalid photo ID")
        ids.add(key)
        accounts.add(account)
        names.add(name)
        hashes.add(checksum)
        q = polygon(
            np.float32(row["corners"]).reshape(4, 2) / (np.float32(row["size"]) - 1)
        )
        yield key, row, q


def sha(path):
    blob = path.read_bytes()
    if path.suffix in (".c", ".py", ".json"):
        blob = blob.replace(b"\r\n", b"\n")
    return digest(blob)


def render(out):
    if (
        os.name == "nt"
        or not os.environ.get("WINEPREFIX")
        or not os.environ.get("DISPLAY")
    ):
        raise ValueError("Use an isolated Wine desktop")
    cc = shutil.which("x86_64-w64-mingw32-gcc")
    if not cc:
        raise RuntimeError("Need MinGW")
    out.mkdir(exist_ok=False, parents=True)
    record = {}
    with tempfile.TemporaryDirectory() as directory:
        tmp = Path(directory)
        exe = tmp / "forms.exe"
        subprocess.run(
            [
                cc,
                "-std=c11",
                "-O2",
                "-Werror",
                "-Wall",
                "-Wextra",
                "-municode",
                "-finput-charset=UTF-8",
                str(Path(SOURCE).resolve()),
                "-lcomctl32",
                "-lgdi32",
                "-o",
                str(exe),
            ],
            timeout=90,
            check=True,
        )
        run(exe, tmp, "signs", N)
        for i, (frame, items) in enumerate(pages(tmp)):
            if len(items) != 8 or len({t.label for t in items}) != 7:
                raise ValueError("Expected exactly one duplicate pair")
            filename = f"board-{i:02}.png"
            if not cv2.imwrite(str(out / filename), frame):
                raise OSError("PNG")
            record[filename] = {
                "sha256": sha(out / filename),
                "labels": [asdict(t) for t in items],
            }
    if len(record) != N:
        raise ValueError("Missing board")
    (out / "boards.json").write_text(
        json.dumps(record, indent=2, ensure_ascii=False) + "\n", "utf8"
    )


def questions(items):
    labels = {v["label"] for v in items}
    result = [
        Query(v["label"], "unique", tuple(v["box"])) for v in items if v["kind"] == "id"
    ]
    if len(result) != 4:
        raise ValueError("Expected four references")
    seen = set(labels)
    for item in list(result):
        word, number = item.text.split()
        if len(number) != 4 or not number.isdecimal():
            raise ValueError("Expected four digits")
        # One impossible number per position per ID. Never substitute a
        # string which might actually name a different item on this board.
        for i in range(len(number)):
            for shift in (1, -1, 2, -2, 3, -3, 4, -4, 5):
                changed = str((int(number[i]) + shift) % 10)
                q = word + " " + number[:i] + changed + number[i + 1 :]
                if q not in seen:
                    result.append(Query(q, "changed", None))
                    seen.add(q)
                    break
        result.append(Query(item.text + "7", "appended", None))
    for role in ("duplicate", "subphrase"):
        result.append(
            Query(next(v["label"] for v in items if v["kind"] == role), role, None)
        )
    result.append(Query("8", "single", None))
    if len(result) != 27 or len({v.text for v in result}) != 27:
        raise ValueError("Question budget")
    return result


def boards():
    data = json.loads((FORMS / "boards.json").read_text("utf8"))
    for i in range(N):
        name = f"board-{i:02}.png"
        entry = data[name]
        path = FORMS / name
        if sha(path) != entry["sha256"]:
            raise ValueError("Changed board")
        yield cv2.imread(str(path)), questions(entry["labels"])


def manifest():
    prior = json.loads(Path("reports/window-lens-freeze.json").read_text("utf8"))
    paths = [Path(f) for f in prior if f.startswith(("shira/", "models/"))]
    paths.extend(
        [
            MANIFEST,
            old.STORE,
            Path(SOURCE),
            Path("bench/window_contrast.py"),
            Path("bench/window_dialog.py"),
            Path("bench/window_win32.c"),
            Path("bench/window_lens_eval.py"),
            Path("bench/window_photo.py"),
            Path("bench/window_swift_cache.py"),
            Path("shira/window_swift.py"),
            Path("models/window_swift.onnx"),
            FORMS / "boards.json",
            *sorted(FORMS.glob("board-*.png")),
        ]
    )
    return {str(p.as_posix()): sha(p) for p in paths}


def frozen():
    if manifest() != json.loads(LOCK.read_text("utf8")):
        raise ValueError("The control series changed")
    return sha(LOCK)


def photo(key, row):
    path = ROOT / (key + ".jpg")
    if sha(path) != row["sha256"]:
        raise ValueError("JPEG changed")
    im = cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv2.IMREAD_COLOR)
    if list(im.shape[1::-1]) != row["size"]:
        raise ValueError("JPEG size")
    return im


def evaluate():
    fingerprint = frozen()
    net = PreviewLens()
    cells = list(boards())
    records = defaultdict(Counter)
    counts = Counter()
    for i, (key, row, q) in enumerate(registry()):
        board, tasks = cells[i % len(cells)]
        pic = photo(key, row)
        image = overlay(pic, q, board)
        observation = net.observe(image)
        group_name = "steep" if steep(pic, q) else "mild"
        counts[group_name] += 1
        counts["incomplete"] += not observation.complete
        inv = cv2.getPerspectiveTransform(q, UNIT)
        before, after = [], []
        for item in tasks:
            result = observation.search(item.text)
            before.append(result.box if result else None)
            after.append(
                result.box
                if allow_preview(observation.base, item.text, result)
                else None
            )
        for method, answers in (("without_guard", before), ("preview", after)):
            codes = grade(tasks, answers, board.shape, inv)
            for question, outcome in zip(tasks, codes, strict=True):
                for part in (
                    "all",
                    group_name,
                    question.kind,
                    "ru" if i % 2 == 0 else "en",
                ):
                    records[method + "/" + part][outcome] += 1
        if i % 6 == 5:
            print(i + 1, flush=True)
    if frozen() != fingerprint:
        raise ValueError("Inputs changed during evaluation")
    return {
        "freeze": fingerprint,
        "platform": platform.system(),
        "boards": len(cells),
        "photo_counts": dict(counts),
        "results": group(records),
    }


def main():
    ap = argparse.ArgumentParser()
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--render", type=Path)
    mode.add_argument("--freeze", action="store_true")
    mode.add_argument("--download", action="store_true")
    mode.add_argument("--output", type=Path)
    args = ap.parse_args()
    cv2.setNumThreads(1)
    if args.render:
        render(args.render)
    if args.download:
        for key, row, _ in registry():
            old.verify(
                ROOT / (key + ".jpg"),
                row["sha256"],
                IMAGES.replace("/validation/", "/train/").format(key),
                True,
            )
    if args.freeze:
        list(registry())
        list(boards())
        with LOCK.open("x", encoding="utf8", newline="\n") as file:
            file.write(json.dumps(manifest(), indent=2, sort_keys=True) + "\n")
        print(frozen())
    if args.output:
        if args.output.exists():
            raise FileExistsError("Expected a new output file")
        record = evaluate()
        with args.output.open("x", encoding="utf8", newline="\n") as file:
            file.write(json.dumps(record, indent=2, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
