"""Pack manually labelled Open Images crops for adaptation, never the final set."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from scripts.open_puzzles import CC, ROOT, digest


def make():
    labels = json.loads(Path("data/panel_tune.json").read_text("utf8"))
    rows = json.loads((ROOT / "camera_tune.json").read_text("utf8"))
    holdout = json.loads((ROOT / "monitors.json").read_text("utf8"))
    forbidden = {r["url"].split("/")[4].casefold() for r in holdout}
    arrays = {"train": [], "validation": []}
    credits = {}
    for entry in rows:
        key = entry["id"]
        author = entry["url"].split("/")[4].casefold()
        if author in forbidden or key not in labels:
            raise ValueError("unexpected split")
        points = labels[key]
        if points == "skip":
            continue
        split = (
            "validation"
            if int(digest(("panel:" + author).encode())[:8], 16) % 5 == 0
            else "train"
        )
        b = (ROOT / (key + ".jpg")).read_bytes()
        if digest(b) != entry["sha256"]:
            raise ValueError("bad image digest")
        image = cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_COLOR)
        frame = cv2.resize(image, (256, 160), interpolation=cv2.INTER_AREA)
        label = points if isinstance(points, list) else [0] * 8
        p = np.float32(label).reshape(4, 2) / np.float32([256, 160])
        if p.any() and not cv2.isContourConvex(p):
            raise ValueError("bad points")
        arrays[split].append((frame, p))
        credits[key] = {k: entry[k] for k in ("author", "url", "sha256")}
        credits[key]["split"] = split
    out = {}
    for split, pairs in arrays.items():
        out[split], out[split + "_corners"] = map(np.stack, zip(*pairs))
        print(
            split,
            len(pairs),
            int(np.count_nonzero(out[split + "_corners"].sum((1, 2)))),
        )
    Path("runs").mkdir(exist_ok=True)
    np.savez_compressed("runs/panel-training.npz", **out)
    meta = {
        "license": CC,
        "source": "Open Images 2018-04 test, private resized copies. Separate validation collection reserved for evaluation.",
        "credits": credits,
    }
    Path("reports/panel_training_sources.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False) + "\n", "utf8"
    )


if __name__ == "__main__":
    make()
