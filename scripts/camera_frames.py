"""Keep uniquely sourced display photos for further annotation and independent QA."""

import json
from concurrent.futures import ThreadPoolExecutor

from scripts import open_puzzles
from scripts.open_puzzles import ROOT, acquire, digest


def subset(row):
    # Group all work from the same author, independently of image contents.
    k = row["url"].split("/")[4].casefold()
    return (
        "audit",
        "development",
        "train",
        "train",
        "train",
        "train",
        "train",
        "train",
    )[int(digest(("panel-v2:" + k).encode())[:8], 16) % 8]


def run():
    open_puzzles.IMAGES = open_puzzles.IMAGES.replace("/validation/", "/train/")
    records = json.loads((ROOT / "camera_pool.json").read_text("utf8"))
    queue = []
    seen = set()
    for row in sorted(records.values(), key=lambda r: digest(r["id"].encode())):
        name = row["url"].split("/")[4].casefold()
        if name in seen:
            continue
        seen.add(name)
        queue.append({**row, "split": subset(row)})
    data = []
    with ThreadPoolExecutor(5) as pool:
        for i, row in enumerate(pool.map(acquire, queue)):
            if row:
                data.append(row)
            if i % 100 == 0:
                print(i, len(data), flush=True)
                (ROOT / "camera_collected.json").write_text(
                    json.dumps(data, ensure_ascii=False), "utf8"
                )
    print(len(data), len(queue), flush=True)
    (ROOT / "camera_collected.json").write_text(
        json.dumps(data, ensure_ascii=False), "utf8"
    )


if __name__ == "__main__":
    run()
