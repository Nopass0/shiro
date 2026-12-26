"""Icon recognition diagnostics on OS-Atlas and generated toolbar scenes only."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from bench.glyph_eval import stats
from shira.glyph_vocab import NAMES
from shira.glyphs import Glyphs, _describe_pixels
from shira.icons import LABELS, Icons
from shira.policy import Policy

# Neutral, dark with white glyphs, subtle contrast, saturated with almost
# identical luma, and flat or outlined controls. Colors in OpenCV BGR order.
PALETTES = {
    "light": ((248, 249, 250), (42, 39, 39)),
    "dark": ((53, 41, 38), (240, 236, 218)),
    "quiet": ((242, 237, 234), (181, 181, 178)),
    "chroma": ((170, 170, 170), (30, 202, 160)),
    "outlined": ((244, 240, 236), (91, 66, 45)),
}


def dev_scores(model, x, y, shape_prior=False):
    if shape_prior:
        p, _ = _describe_pixels(model.net, x)
    else:
        logits = np.concatenate(
            [
                model.net.run(
                    None, {"pixels": batch[:, None].astype(np.float32) / 255.0}
                )[0]
                for batch in np.array_split(x, 1 + len(x) // 96)
            ]
        )
        p = np.exp(logits - logits.max(axis=1, keepdims=True))
        p /= p.sum(axis=1, keepdims=True)
    order = np.argsort(-p, axis=1)
    valid = y > 0
    known = y < len(LABELS)
    return {
        "n": int(valid.sum()),
        "top1": int(((order[:, 0] == y) & valid).sum()),
        "top5": int(((order[:, :5] == y[:, None]).any(axis=1) & valid).sum()),
        "n_legacy_vocabulary": int((valid & known).sum()),
        "top1_legacy_vocabulary": int(((order[:, 0] == y) & valid & known).sum()),
        "unmapped": int((~valid).sum()),
        "unmapped_score_gt_82": int(
            ((order[:, 0] > 0) & (p.max(1) > 0.82) & ~valid).sum()
        ),
    }


def classes(data):
    # One fixed example from each shared class at the held SVG design size.
    seen = {}
    for x, y in zip(data["svg_dev_x"], data["svg_dev_y"], strict=True):
        if 0 < y < len(LABELS):
            seen.setdefault(int(y), x)
    return seen


def draw(canvas, center, alpha, size, palette):
    bg, fg = PALETTES[palette]
    x, y = center
    side = round(size * 32 / 26)
    l, t = x - side // 2, y - side // 2
    a = (
        cv2.resize(alpha, (side, side), interpolation=cv2.INTER_AREA).astype(
            np.float32
        )[:, :, None]
        / 255.0
    )
    canvas[t : t + side, l : l + side] = np.rint(
        (1 - a) * np.asarray(bg) + a * np.asarray(fg)
    )
    pad = max(4, size // 3)
    loc = x - size // 2 - pad, y - size // 2 - pad
    end = x + (size + 1) // 2 + pad, y + (size + 1) // 2 + pad
    if palette == "outlined":
        cv2.rectangle(canvas, loc, end, (194, 187, 172), 1, cv2.LINE_AA)
    return (*loc, *end)


def scene(examples, palette, size, seed):
    bg, _ = PALETTES[palette]
    image = np.full((648, 1152, 3), bg, np.uint8)
    rng = np.random.default_rng(seed)
    ids = rng.permutation(list(examples))
    boxes = []
    for i, k in enumerate(ids):
        x = 60 + 112 * (i % 10) + int(rng.integers(-15, 16))
        y = 31 + 78 * (i // 10) + int(rng.integers(-4, 5))
        boxes.append(draw(image, (x, y), examples[k], size, palette))
        if i % 4 == 0:
            cv2.putText(
                image,
                str(10 + i),
                (x - 8, y + 37),
                0,
                0.37,
                (120, 124, 130),
                1,
                cv2.LINE_AA,
            )
    return image, boxes, ids


def inside(box, point):
    return box[0] <= point[0] < box[2] and box[1] <= point[1] < box[3]


def hit(position, counts, key):
    for k in (1, 5):
        counts[f"{key}_at_{k}"] += int(position is not None and position <= k)


def scene_scores(old, new, policy, examples, palette, size, seed):
    image, boxes, ids = scene(examples, palette, size, seed)
    h, w = image.shape[:2]
    base = Counter()
    test = Counter()
    t = time.process_time_ns()
    old_items = old(image)
    base_ms = (time.process_time_ns() - t) / 1e6
    nodes = [e for e, _ in old_items]
    points = [
        (round((e.box[0] + e.box[2]) * w / 2), round((e.box[1] + e.box[3]) * h / 2))
        for e in nodes
    ]
    t = time.process_time_ns()
    items = new(image)
    test_ms = (time.process_time_ns() - t) / 1e6
    crops = new.describe(image, boxes)
    gallery = np.stack([examples[k] for k in ids])
    refs = new.describe(
        cv2.cvtColor(gallery.reshape(-1, 32), cv2.COLOR_GRAY2BGR),
        [(0, 32 * i, 32, 32 * (i + 1)) for i in range(len(gallery))],
    )
    for k, box, crop, ref in zip(ids, boxes, crops, refs, strict=True):
        query = NAMES[k]
        base["covered"] += int(any(inside(box, p) for p in points))
        j, _ = policy.point(query, nodes)
        base["rank_at_1"] += int(j is not None and inside(box, points[j]))
        for limit in (30, 80, 180):
            test[f"cover_at_{limit}"] += int(
                any(inside(box, v.point) for v in items[:limit])
            )
        test["crop_top1"] += int(crop.label == query)
        test["crop_alternatives"] += int(
            any(name == query for name, _ in crop.labels[:5])
        )
        ranked = [v for _, v in new.rank(query, items)]
        lookup = sorted(items, key=ref.similarity, reverse=True)
        for mode, proposed in (("rank", ranked), ("similarity", lookup)):
            position = next(
                (i for i, v in enumerate(proposed, 1) if inside(box, v.point)), None
            )
            hit(position, test, mode)
    return {
        "palette": palette,
        "size_px": size,
        "n": len(ids),
        "baseline": {
            "counts": dict(base),
            "cpu_ms": round(base_ms, 2),
            "candidates": len(nodes),
        },
        "glyphs": {
            "counts": dict(test),
            "cpu_ms": round(test_ms, 2),
            "candidates": len(items),
        },
    }


def summarize(results):
    total = {}
    for method in ("baseline", "glyphs"):
        counts = Counter()
        for row in results:
            counts.update(row[method]["counts"])
        total[method] = {
            "counts": dict(counts),
            "latency_cpu_ms": stats([row[method]["cpu_ms"] for row in results]),
        }
    return {"n": sum(r["n"] for r in results), **total}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--prepared", type=Path)
    p.add_argument(
        "--native-models",
        type=Path,
        help="Optional model directory for the native-only training ablation",
    )
    p.add_argument("--raw", type=Path, default=Path("data/raw"))
    p.add_argument("--cache", type=Path, default=Path("data/cache"))
    p.add_argument("--models", type=Path, default=Path("models"))
    p.add_argument("--out", type=Path, default=Path("reports/glyph-scenes.json"))
    a = p.parse_args()
    cv2.setNumThreads(1)
    if a.prepared:
        with np.load(a.prepared, allow_pickle=False) as npz:
            corpus = dict(npz)
    else:
        from bench.train_glyphs import prepare

        corpus = prepare(a.raw, a.cache)
    if tuple(corpus["names"]) != NAMES:
        raise ValueError("Stale prepared cache")
    old = Icons(a.models / "icons.onnx", threads=1)
    new = Glyphs(a.models)
    policy = Policy(a.models / "policy.npz")
    native = Glyphs(a.native_models) if a.native_models else None
    scores = {}
    for key in ("svg_dev", "atlas_dev"):
        x, y = corpus[key + "_x"], corpus[key + "_y"]
        scores[key] = {
            name: dev_scores(m, x, y)
            for m, name in ((old, "baseline"), (new, "glyphs"))
        }
    with np.load(a.cache / "icons.npz", allow_pickle=False) as z:
        trained = {
            x.tobytes()
            for seq in (z["x"], corpus["atlas_x"], corpus["svg_x"], corpus["neg_x"])
            for x in seq
        }
        for tag, x, y in (
            ("atlas_dev_disjoint", corpus["atlas_dev_x"], corpus["atlas_dev_y"]),
            ("legacy_atlas_disjoint", z["rx"], z["ry"]),
            ("legacy_fluent_disjoint", z["sx"], z["sy"]),
        ):
            ids = [i for i, tile in enumerate(x) if tile.tobytes() not in trained]
            scores[tag] = {
                model_name: dev_scores(model, x[ids], y[ids])
                for model_name, model in (("baseline", old), ("glyphs", new))
            }
            scores[tag]["with_shape_prior"] = dev_scores(new, x[ids], y[ids], True)
            if native is not None:
                scores[tag]["native_only"] = dev_scores(native, x[ids], y[ids])
        for source, prefix in (("legacy_held_atlas", "r"), ("legacy_held_fluent", "s")):
            scores[source] = {
                name: dev_scores(m, z[prefix + "x"], z[prefix + "y"])
                for m, name in ((old, "baseline"), (new, "glyphs"))
            }
    examples = classes(corpus)
    pages = []
    for i, palette in enumerate(PALETTES):
        for size in (9, 14, 20, 28):
            row = scene_scores(
                old, new, policy, examples, palette, size, 8128 + i * 100 + size
            )
            pages.append(row)
            print(row, flush=True)
    report = {
        "scope": "Development diagnostics only. The network was selected on OS-Atlas and Fluent dev metrics. Input pages contain unique icon identities from the shared vocabulary with synthetic positions and themes. The query is a canonical label. Similarity receives a matching clean reference. It is not free-form task grounding.",
        "glyph_sha256": hashlib.sha256(
            (a.models / "glyphs.onnx").read_bytes()
        ).hexdigest(),
        "exact_duplicates": "Disjoint columns additionally remove all canonical crops with a byte-for-byte match in either training corpus. Original dev numbers are reported for comparison.",
        "native_only_sha256": hashlib.sha256(
            (a.native_models / "glyphs.onnx").read_bytes()
        ).hexdigest()
        if a.native_models
        else None,
        "crop_classification": scores,
        "all": summarize(pages),
        "by_theme": {
            key: summarize([r for r in pages if r["palette"] == key])
            for key in PALETTES
        },
        "by_size": {
            size: summarize([r for r in pages if r["size_px"] == size])
            for size in (9, 14, 20, 28)
        },
        "scenes": pages,
    }
    a.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(report["all"])


if __name__ == "__main__":
    main()
