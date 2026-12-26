"""Independent, licensed photographs of monitors, without human-box annotations."""

from __future__ import annotations

import argparse
import csv
import json
import re
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

from scripts.open_puzzles import CC, METADATA, ROOT, acquire, digest, get

TEST = {
    "test-images-with-rotation.csv": (
        "2018_04/test/test-images-with-rotation.csv",
        "de55c6b8cbda32a79f4a20f28572d54e9c49d527a4006725675764074a51a36d",
    ),
    "test-annotations-bbox.csv": (
        "2018_04/test/test-annotations-bbox.csv",
        "7cd2d47f158b6e752c972a20186f33a2d467c371e326d39e210e2ee89d978d2b",
    ),
}


def select(tune=False):
    ROOT.mkdir(parents=True, exist_ok=True)
    for name, (key, sha) in (METADATA | (TEST if tune else {})).items():
        path = ROOT / name
        if not path.exists():
            data = get("https://storage.googleapis.com/openimages/" + key, 32 << 20)
            if digest(data) != sha:
                raise ValueError("metadata changed")
            path.write_bytes(data)
        if digest(path.read_bytes()) != sha:
            raise ValueError("unexpected metadata")
    with (ROOT / "class-descriptions-boxable.csv").open(encoding="utf8") as f:
        labels = dict(csv.reader(f))
    candidates = defaultdict(list)
    exclude = set()
    boxes = "test-annotations-bbox.csv" if tune else "validation-annotations-bbox.csv"
    with (ROOT / boxes).open(encoding="utf8") as f:
        for x in csv.DictReader(f):
            key = x["ImageID"]
            name = labels[x["LabelName"]]
            if name.startswith("Human ") or name in {
                "Person",
                "Man",
                "Woman",
                "Boy",
                "Girl",
            }:
                exclude.add(key)
            if name not in {"Computer monitor", "Laptop", "Television"} or any(
                x[k] != "0" for k in ("IsDepiction", "IsTruncated", "IsGroupOf")
            ):
                continue
            b = [float(x[k]) for k in ("XMin", "YMin", "XMax", "YMax")]
            if b[2] - b[0] > 0.28 and b[3] - b[1] > 0.18:
                candidates[key].append({"kind": name, "box": b})
    avoid = set()
    if tune:
        avoid = {
            r["url"].split("/")[4].casefold()
            for r in json.loads((ROOT / "monitors.json").read_text("utf8"))
        }
    photos = "test-images-with-rotation.csv" if tune else "validation.csv"
    with (ROOT / photos).open(encoding="utf8") as f:
        for x in csv.DictReader(f):
            k = x["ImageID"]
            if (
                k not in candidates
                or k in exclude
                or x["License"] != CC
                or not re.fullmatch("[a-f0-9]{16}", k)
            ):
                continue
            link = x["OriginalLandingURL"]
            if (
                re.fullmatch(r"https://www\.flickr\.com/photos/[^/ ]+/\d+/?", link)
                and link.split("/")[4].casefold() not in avoid
            ):
                yield {
                    "id": k,
                    "url": link,
                    "author": x["Author"],
                    "boxes": candidates[k],
                }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--tune",
        action="store_true",
        help="reserve validation set and photographers, collect separate Open Images test subset for development",
    )
    tune = parser.parse_args().tune
    if tune:
        from scripts import open_puzzles

        open_puzzles.IMAGES = open_puzzles.IMAGES.replace("/validation/", "/test/")
    with ThreadPoolExecutor(5) as pool:
        rows = [r for r in pool.map(acquire, select(tune)) if r]
    (ROOT / ("camera_tune.json" if tune else "monitors.json")).write_text(
        json.dumps(rows, ensure_ascii=False, indent=2) + "\n", "utf8"
    )
    print("photographs", len(rows))
