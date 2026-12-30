"""Verify the locked toolbar release on unknown artwork and real screenshots.

Each encoder runs over the same RGB-equivalent inputs in two operating
points. Verify both live decisions against the off-line paired scores.
"""

from __future__ import annotations

import argparse
import json
import time
from hashlib import sha256
from pathlib import Path

import cv2
import numpy as np

from bench.stroke_data import PARTS, samples
from bench.stroke_fit import WEIGHTS
from bench.stroke_matrix import original, panel_record, rolling_hash
from bench.symbol_eval import intervals, percentiles, summary_points
from bench.symbol_set import summary
from shira.glyph_dense import dense_candidates
from shira.glyph_vocab import NAMES
from shira.glyphs import Glyphs
from shira.symbol import (
    ORIGINAL,
    STROKES,
    StrokeEncoder,
    SymbolPoint,
    decision,
    geometry,
    load_model,
)

LOCK = Path("reports/stroke-freeze.json")
DIGEST = "596be40148854651dcc63aade2ccbac0749ba736e8fd30dadf4696c44369fb65"
MODELS = Path("models")
NET = MODELS / "window_strokes.onnx"
RANK = MODELS / "window_symbol.npz"
SCENES = ("fresh", "hero", "ion")
STUDY = Path("reports/stroke-development.json")
INPUTS = [
    WEIGHTS,
    NET,
    RANK,
    STUDY,
    *sorted(Path("bench").glob("stroke_*.py")),
    *(
        Path("shira") / (n + ".py")
        for n in (
            "glyphs",
            "glyph_dense",
            "glyph_contours",
            "glyph_vocab",
            "symbol",
            "language",
            "ocr",
        )
    ),
    *(
        Path("bench") / (n + ".py")
        for n in (
            "symbol_cache",
            "symbol_lessons",
            "glyph_scenes",
            "symbol_fit",
            "symbol_eval",
            "symbol_set",
            "window_archive_set",
        )
    ),
]


def pin(path):
    payload = path.read_bytes()
    if path.suffix in (".py", ".json"):
        payload = payload.replace(b"\r\n", b"\n")
    return sha256(payload).hexdigest()


def manifest():
    result = json.loads(STUDY.read_bytes())
    if any(pin(MODELS / k) != v for k, v in result["sha256"].items()):
        raise ValueError("Selected parameters changed")
    if tuple(result["selection"][0]["limits"]) != STROKES:
        raise ValueError("Chosen threshold mismatch")
    return {
        "inputs": {p.as_posix(): pin(p) for p in INPUTS},
        "previous": list(ORIGINAL),
        "chosen": list(STROKES),
        "fresh": DIGEST,
        "bootstrap": {"draws": 3000, "seed": 291204},
    }


def accuracy(path):
    net = StrokeEncoder(NET)
    prior = Glyphs(MODELS)
    out = {}
    for family in PARTS["held"]:
        pixels, labels, sizes = samples(path, family)
        results = {}
        for size, x in zip(sizes, pixels.transpose(1, 0, 2, 3), strict=True):
            bucket = {}
            for key, engine in (("original", prior), ("learned", net)):
                p = np.concatenate(
                    [
                        engine.net.run(
                            None, {"pixels": chunk[:, None].astype("f") / 255}
                        )[0]
                        for chunk in np.array_split(x, 1 + len(x) // 96)
                    ]
                )
                z = p.argmax(1)
                bucket[key] = int((z == labels).sum())
            results[str(size)] = bucket
        out[str(family)] = {
            "n": len(labels),
            "classes": len(np.unique(labels)),
            "shape_by_size": results,
        }
    return out


def one(section, root, archive):
    real = section == "fresh"
    if real:
        schedule = json.loads((archive / "fresh.json").read_bytes())
        if summary(schedule)["digest"] != DIGEST:
            raise ValueError("Changed schedule")
        one_day = {tuple(info[1:]) for _, info, _ in schedule}
        for split in ("train", "dev", "test"):
            if any(
                tuple(info[1:]) in one_day
                for _, info, _ in json.loads((archive / (split + ".json")).read_bytes())
            ):
                raise ValueError("Repeated image")
    net = load_model(RANK)
    old = Glyphs(MODELS)
    new = StrokeEncoder(NET)
    stream = original(archive, section) if real else panel_record(root, section)
    policies = [
        ("old", old, ORIGINAL),
        ("retuned", old, STROKES),
        ("weights", new, ORIGINAL),
        ("learned", new, STROKES),
    ]
    outcomes = {k: [] for k, _, _ in policies}
    live = {
        "old": SymbolPoint(RANK, old),
        "learned": SymbolPoint(RANK, old, strokes=NET),
    }
    durations = {"old": [], "learned": []}
    ids = []
    groups = []
    known = []
    checksums = []
    for j, (im, questions) in enumerate(stream):
        h, w = im.shape[:2]
        checksums.append((sha256(np.ascontiguousarray(im)).hexdigest(), questions))
        context = None
        for driver, engine, bounds in policies:
            if driver in ("old", "weights"):
                t = time.process_time_ns()
                shapes = dense_candidates(engine, im, 180)
                context = geometry(shapes, (w, h)) if shapes else None
                durations["old" if driver == "old" else "learned"].append(
                    (time.process_time_ns() - t) * 1e-6
                )
            for label, expected in questions:
                target = NAMES[label]
                g, p, skip = decision(net, context, target, bounds)
                valid = False
                if g is not None and len(expected) == 1:
                    x, y = g.point
                    l, u, r, b = expected[0]
                    valid = l <= x / w <= r and u <= y / h <= b
                outcomes[driver].append((valid, skip is None, valid))
                if driver in live:
                    guess = live[driver].suggest(im, target)
                    if (skip is None) != (guess is not None) or (
                        guess is not None
                        and (
                            guess.point != g.point or abs(guess.confidence - p) > 1.0e-5
                        )
                    ):
                        raise ValueError("Live inference mismatch")
                if driver == "old":
                    ids.append(j)
                    groups.append(len(expected))
                    known.append(target)
        if j % 25 == 24:
            print(section, j + 1, len(ids), flush=True)
    table = {k: np.asarray(v, bool) for k, v in outcomes.items()}
    by_n = np.asarray(groups)
    per_class = {}
    for key in sorted(set(known)):
        mask = np.array(known) == key
        per_class[key] = {
            "old": summary_points(table["old"][mask]),
            "learned": summary_points(table["learned"][mask]),
        }
    return {
        "n": len(ids),
        "frames": len(checksums),
        "digest": rolling_hash(checksums),
        "all": {k: summary_points(v) for k, v in outcomes.items()},
        "cpu_ms_for_proposals_and_geometry_p50_p95": {
            k: percentiles(v) for k, v in durations.items()
        },
        "by_targets": {
            int(n): {k: summary_points(v[by_n == n]) for k, v in table.items()}
            for n in sorted(set(groups))
        },
        "paired_frame_95_diff_hits_errors_utility": intervals(ids, outcomes),
        "by_name": per_class,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("archive", type=Path)
    p.add_argument("section", choices=["freeze", "join", "shapes", *SCENES])
    a = p.parse_args()
    cv2.setNumThreads(1)
    lock = manifest()
    if a.section == "freeze":
        with LOCK.open("x", encoding="utf-8") as f:
            json.dump(lock, f, indent=2)
            f.write("\n")
        return
    if json.loads(LOCK.read_bytes()) != lock:
        raise ValueError("Restore the exact code and weights from the frozen commit")
    if a.section == "join":
        out = {"lock": pin(LOCK)}
        for s in ("shapes", *SCENES):
            row = json.loads((a.root / (s + "-held.json")).read_bytes())
            if row["lock"] != pin(LOCK):
                raise ValueError("Different protocol")
            out[s] = row["report"]
        Path("reports/stroke-test.json").write_text(
            json.dumps(out, indent=2, allow_nan=False) + "\n"
        )
    else:
        report = (
            accuracy(a.root)
            if a.section == "shapes"
            else one(a.section, a.root, a.archive)
        )
        print(a.section, report.get("all", report), flush=True)
        (a.root / (a.section + "-held.json")).write_text(
            json.dumps({"lock": pin(LOCK), "report": report}, allow_nan=False) + "\n"
        )


if __name__ == "__main__":
    main()
