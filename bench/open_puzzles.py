"""True-frame photo generalisation on disjoint Flickr contributors."""

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

import cv2

from bench.drag import Score
from scripts.drag_data import jigsaw
from scripts.open_puzzles import ROOT, photo
from shira.drag import Drag


def measure(split, count=None):
    records = json.loads((ROOT / f"{split}.json").read_text("utf8"))[:count]
    net = Drag(Path("models"))
    overall, groups = Score(), defaultdict(Score)
    times = []
    for i, row in enumerate(records):
        seed = int(row["id"], 16)
        n = 3 + i % 2
        case = jigsaw(
            47 + seed,
            n,
            ("normal", "scatter", "reverse")[i // 2 % 3],
            cv2.cvtColor(photo(row), cv2.COLOR_BGR2RGB),
            (cv2.INTER_NEAREST, cv2.INTER_AREA, cv2.INTER_LINEAR)[i // 6 % 3],
        )
        rgb = case.render()
        t = time.perf_counter()
        result = net.solve_rgb(rgb, mode="jigsaw")
        ms = 1000 * (time.perf_counter() - t)
        times.append(ms)
        for aggregation in (overall, groups[n]):
            aggregation.add(result, ms, n, "jigsaw", case.identify)
    return {
        "source": "Open Images V4 validation images, 1 photo per Flickr account, CC BY 2.0",
        "practice": False,
        "split": split,
        "measurement": "First observation only, raw shuffled RGB with no reference, wall time without disk or UI",
        "all": overall.report(),
        "size": {str(k): v.report() for k, v in groups.items()},
        "credits": records,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--split", choices=("development", "test"), default="development")
    p.add_argument("--count", type=int)
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    cv2.setNumThreads(1)
    result = measure(args.split, args.count)
    if args.out:
        args.out.write_text(
            json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf8"
        )
    print(result["all"])
