"""ScreenSpot Windows grounding with OCR and the secondary glyph detector."""

from __future__ import annotations

import json
import time
import zipfile
from pathlib import Path

import cv2

from bench.screen_eval import evaluate, read_image, tasks
from shira.icons import Icons
from shira.policy import Policy


def run():
    cache = Path("data/cache/screen1280")
    src = Path("data/raw")
    dest = Path("data/cache/combined")
    dest.mkdir(parents=True, exist_ok=True)
    icons = Icons(Path("models/icons.onnx"), threads=2)
    cv2.setNumThreads(1)
    with zipfile.ZipFile(src / "screenspot.zip") as z:
        for name in sorted(set(row["img_filename"] for row in tasks(src))):
            data = json.loads((cache / (name + ".json")).read_text())
            image = read_image(z, name)
            t = time.perf_counter()
            found = icons(image)
            ms = (time.perf_counter() - t) * 1000
            data["ms"] += ms
            data["icon_ms"] = ms
            data["nodes"].extend([node.json() for node, _ in found])
            data["scores"] = [round(score, 4) for _, score in found]
            (dest / (name + ".json")).write_text(json.dumps(data, ensure_ascii=False))
    stats, decisions = evaluate(src, dest, Policy("models/policy.npz"))
    print(stats)
    (dest / "decisions.json").write_text(json.dumps(decisions, ensure_ascii=False))
    Path("reports/screen_combined.json").write_text(json.dumps(stats, indent=2) + "\n")


if __name__ == "__main__":
    run()
