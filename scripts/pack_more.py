"""Append the second, author-disjoint, hand-labelled Open Images collection."""

import json
from pathlib import Path

import cv2
import numpy as np

from scripts.camera_frames import subset
from scripts.open_puzzles import CC, ROOT, digest


def author(src):
    return src["url"].split("/")[4].casefold()


def run():
    excluded = {
        author(s)
        for f in ("monitors", "camera_tune")
        for s in json.loads((ROOT / (f + ".json")).read_text("utf8"))
    }
    labels = json.loads(Path("data/panel_more.json").read_text("utf8"))
    rows = {
        s["id"]: s
        for s in json.loads((ROOT / "camera_collected.json").read_text("utf8"))
    }
    with np.load("runs/panel-training.npz", allow_pickle=False) as base:
        result = {k: list(base[k]) for k in base.files}
    credits = {}
    for key, (part, label) in labels.items():
        src = rows[key]
        if (
            subset(src) != part
            or part not in {"train", "development"}
            or author(src) in excluded
        ):
            raise ValueError("unexpected photo split " + key)
        excluded.add(author(src))
        split = "train" if part == "train" else "validation"
        b = (ROOT / (key + ".jpg")).read_bytes()
        if digest(b) != src["sha256"]:
            raise ValueError("unexpected photo digest")
        frame = cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_COLOR)
        result[split].append(
            cv2.resize(frame, (256, 160), interpolation=cv2.INTER_AREA)
        )
        p = np.float32(label if isinstance(label, list) else [0] * 8).reshape(
            4, 2
        ) / np.float32([256, 160])
        if p.any() and (not cv2.isContourConvex(p) or p.min() < 0 or p.max() > 1):
            raise ValueError("bad quad " + key)
        result[split + "_corners"].append(p)
        credits[key] = {k: src[k] for k in ("author", "url", "sha256")}
        credits[key]["split"] = split
    for k in ("train", "validation"):
        print(k, len(result[k]), sum(p.any() for p in result[k + "_corners"]))
    np.savez_compressed(
        "runs/panel-plus.npz", **{k: np.stack(v) for k, v in result.items()}
    )
    Path("reports/panel_more_sources.json").write_text(
        json.dumps(
            {
                "source": "Open Images train, reduced to 256x160, private crops",
                "license": CC,
                "credits": credits,
            },
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        "utf8",
    )


if __name__ == "__main__":
    run()
