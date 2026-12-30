"""First-pass evaluation of the frozen point-or-abstain head.

No tuning, no image or target strings outside of the fixed icon vocabulary
are emitted. Rows are paired by frame for uncertainty calculations.
"""

from __future__ import annotations

import argparse
import json
import time
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path

import cv2
import numpy as np

from bench.symbol_cache import plans, view
from bench.symbol_fit import read
from bench.symbol_panel_score import simple
from bench.symbol_panels import COUNT, SOURCES, art, catalog, panel
from bench.symbol_set import summary
from bench.window_archive_set import image_bytes
from shira.glyph_dense import dense_candidates
from shira.glyphs import Glyphs
from shira.symbol import SymbolPoint, decision, geometry, requested

ROOT = Path("models")
PATH = ROOT / "window_symbol.npz"
FILES = sorted(
    {
        "models/window_symbol.npz",
        "models/window_point.npz",
        "models/glyphs.onnx",
        "models/window_read.onnx",
        "data/atlas-icon-ranges.json",
        *(str(f) for f in Path("bench").glob("symbol_*.py")),
        "bench/window_archive_set.py",
        "bench/glyph_window.py",
        *(
            f"shira/{f}.py"
            for f in (
                "symbol",
                "glyphs",
                "glyph_vocab",
                "glyph_dense",
                "glyph_contours",
                "watch",
                "window_text",
                "window_features",
                "quick_ocr",
                "window_point",
                "language",
            )
        ),
    }
)
LOCK = Path("reports/symbol-freeze.json")


def freeze():
    digests = {}
    for p in FILES:
        data = Path(p).read_bytes()
        if p.endswith((".py", ".json")):
            data = data.replace(b"\r\n", b"\n")
        digests[p] = sha256(data).hexdigest()
    return {
        "inputs": digests,
        "art": {k: v[-2] for k, v in SOURCES.items()},
        "limits": {
            "confidence_at_least": 0.86,
            "class_above": 0.5,
            "backup_at_most": 0.55,
        },
        "bootstrap": {"seed": 291204, "n": 3000, "penalty": 12},
    }


def percentiles(v):
    return [round(float(x), 4) for x in np.percentile(v, [50, 95])]


def summary_points(data):
    first, active, ok = np.asarray(data, dtype=bool).T
    h = int((active & ok).sum())
    w = int((active & ~ok).sum())
    return {
        "first": int(first.sum()),
        "hits": h,
        "wrong": w,
        "skip": int((~active).sum()),
        "utility": h - 12 * w,
    }


def intervals(ids, rows):
    groups, ix = np.unique(ids, return_inverse=True)
    rng = np.random.default_rng(291204)
    repeats = rng.integers(len(groups), size=(3000, len(groups)))

    def base(votes):
        _, active, ok = np.asarray(votes, dtype=bool).T
        return np.column_stack(
            [
                np.bincount(ix, weights=v)
                for v in (active & ok, active & ~ok, active * np.where(ok, 1, -12))
            ]
        )

    ref = base(rows["learned"])
    result = {}
    for k, vs in rows.items():
        if k == "learned":
            continue
        diff = ref - base(vs)
        draw = diff[repeats].sum(axis=1)
        result[k] = {
            "diff": diff.sum(axis=0).astype(int).tolist(),
            "low": np.percentile(draw, 2.5, axis=0).tolist(),
            "high": np.percentile(draw, 97.5, axis=0).tolist(),
        }
    return result


def gather(rows, ids, labels):
    return {
        "requests": len(ids),
        "counts": {k: summary_points(vs) for k, vs in rows.items()},
        "paired_frame_95_learned_minus_in_order_hits_wrong_utility": intervals(
            ids, rows
        ),
        "by_concept": {
            k: summary_points(np.array(rows["learned"])[np.array(labels) == k])
            for k in sorted(set(labels))
        },
    }


def classify(net, s, label, hit):
    g, p, reason = decision(net, s, label)
    ok = False if g is None else bool(hit(g.point))
    learned = ok, reason is None, ok
    if g is None:
        direct = False, False, False
    else:
        point, (a, _, b, *_) = simple(s, label)
        ok = bool(hit(point))
        direct = ok, a >= 0.86 and b <= 0.55, ok
    return learned, direct, reason or "offered", p, g


def real(root, split, model):
    rows = defaultdict(list)
    labels = []
    ids = []
    reasons = Counter()
    totals = Counter()
    timers = defaultdict(list)
    frame = None
    raw = plans(root, split)
    pixels = None
    signatures = set()
    for row, s, observed in read(root, split, "both"):
        i = row["frame"]
        if frame != i:
            frame = i
            name, info, _ = raw[i]
            signatures.add(tuple(info[1:]))
            pixels = view(image_bytes(root, split, name, info))
            timers["glyph_cached_cpu"].append(row["glyph_ms"])
            timers["glyph_plus_ocr_cached_cpu"].append(row["total_ms"])
            model.clear()
        ids.append(i)
        for key in ("base", "explicit"):
            confidence, ok, exists = row[key]
            rows[key].append((exists and ok, confidence >= 0.8, ok))
        label = requested("icon " + row["q"])
        if label != row["label"]:
            raise ValueError("Unknown label routing")
        labels.append(label or "unmapped")
        totals.update({k: int(row[k]) for k in ("visible", "any")})
        totals["mapped"] += int(label is not None)
        # Exact point labels, not equality of neural features.
        valid = set(map(tuple, s.pts[observed])) if s is not None else set()
        learned, direct, why, p, g = classify(
            model.params, s, label, lambda pt, points=valid: tuple(pt) in points
        )
        reasons[why] += 1
        rows["learned"].append(learned)
        rows["direct"].append(direct)
        if label is None:
            continue
        # Compare against live inference from PNGs, including BGR hashing.
        # Excludes file access, OCR privacy pass, interprocess transport and UI.
        state = "reused" if model.cached is not None else "new"
        t = time.perf_counter_ns()
        t1 = time.process_time_ns()
        guess = model.suggest(pixels, label)
        timers[state + "_wall"].append((time.perf_counter_ns() - t) / 1e6)
        timers[state + "_cpu"].append((time.process_time_ns() - t1) / 1e6)
        if (guess is not None) != learned[1] or (
            guess and (guess.point != g.point or abs(guess.confidence - p) > 1e-5)
        ):
            raise ValueError("Cached/live decisions disagree")
    return {
        "source": summary(raw),
        "distinct_png_crc_size": len(signatures),
        "eligible": dict(totals),
        "decision": dict(reasons),
        "ms_median_p95": {k: percentiles(v) for k, v in timers.items()},
        **gather(rows, ids, labels),
    }


def renders(source, model):
    tiles = art(source)
    keys = catalog()
    rows = defaultdict(list)
    labels = []
    ids = []
    groups = []
    for i in range(COUNT):
        frame, truth = panel(tiles, source, i)
        model.clear()
        gs = dense_candidates(model.encoder, frame, 180)
        s = geometry(gs, (frame.shape[1], frame.shape[0])) if gs else None
        for name, boxes in truth.items():
            target = requested(keys[name][0])
            if target != name:
                raise ValueError("Icon name not supported")

            def exact(pt, b=boxes):
                x, y = pt
                return len(b) == 1 and b[0][0] <= x < b[0][2] and b[0][1] <= y < b[0][3]

            learned, direct, _, _, g = classify(model.params, s, target, exact)
            guess = model.suggest(frame, target)
            if (guess is not None) != learned[1] or (guess and guess.point != g.point):
                raise ValueError("Inconsistent panel result")
            labels.append(name)
            ids.append(i)
            groups.append(len(boxes))
            rows["direct"].append(direct)
            rows["learned"].append(learned)
    return {
        "source": source,
        "frames": COUNT,
        **gather(rows, ids, labels),
        "subgroups": {
            str(i): {
                k: summary_points(np.array(v)[np.array(groups) == i])
                for k, v in rows.items()
            }
            for i in (0, 1, 2)
        },
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("split", choices=("freeze", "dev", "test"))
    args = p.parse_args()
    cv2.setNumThreads(1)
    manifest = freeze()
    if args.split == "freeze":
        with LOCK.open("x") as f:
            json.dump(manifest, f, indent=2)
            f.write("\n")
        return
    if manifest != json.loads(LOCK.read_bytes()):
        raise ValueError("Recover the frozen commit to run the first evaluation.")
    model = SymbolPoint(PATH, Glyphs(ROOT))
    source = {"test": "tabler", "dev": "bootstrap"}[args.split]
    sets = {}
    for split in ("train", "dev", "test") if args.split == "test" else ("train", "dev"):
        sets[split] = {tuple(info[1:]) for _, info, _ in plans(args.root, split)}
    if sum(map(len, sets.values())) != len(set.union(*sets.values())):
        raise ValueError("Overlap between splits")
    report = {
        "protocol_sha256": sha256(LOCK.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    }
    report["windows"] = real(args.root, args.split, model)
    print("windows", report["windows"]["counts"], flush=True)
    report["panels"] = renders(source, model)
    print(source, report["panels"]["counts"], flush=True)
    out = Path("reports") / ("symbol-" + args.split + ".json")
    out.write_text(
        json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
