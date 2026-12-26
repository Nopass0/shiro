"""Icon audit on the familiar public ScreenSpot-v2 Windows regression subset.

No annotation is passed to proposal generation or query ranking. The optional
reference crops and vocabulary checks are upper-bound diagnostics only.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

from bench.screen_eval import point_inside, read_image, tasks
from shira.glyphs import Glyph, Glyphs
from shira.icons import EXTRA, LABELS, Icons, atlas_label, normalize, proposals
from shira.language import ALIASES, Element, clean, matrix
from shira.policy import Policy

MODELS = Path("models")
RAW = Path("data/raw")


def mentions(query):
    """Literal mention proxy for natural-language queries without class IDs."""
    lex = {**{k: k for k in LABELS[1:]}, **EXTRA, **ALIASES}
    words = clean(query).split()
    found = set()
    i = 0
    while i < len(words):
        for k in range(min(4, len(words) - i), 0, -1):
            key = " ".join(words[i : i + k])
            raw = lex.get(key)
            if raw in LABELS[1:]:
                found.add(LABELS.index(raw))
                i += k
                break
        else:
            i += 1
    return found


def image_groups():
    groups = defaultdict(list)
    for task in tasks(RAW):
        if task["data_type"] == "icon":
            groups[task["img_filename"]].append(task)
    return groups


def rect(gt):
    x, y, w, h = gt["bbox"]
    return x, y, x + w, y + h


def overlap(a, b):
    x, y, r, d = a
    u, v, q, k = b
    pixels = max(0, min(q, r) - max(x, u)) * max(0, min(k, d) - max(y, v))
    return pixels / max(1, (r - x) * (d - y) + (q - u) * (k - v) - pixels)


def center(box):
    x, y, r, b = box
    return round((x + r) / 2), round((y + b) / 2)


def old_box(node, w, h):
    return tuple(round(a * b) for a, b in zip(node.box, (w, h, w, h), strict=True))


def record(stats, prefix, gt, points):
    target = next((i for i, p in enumerate(points, 1) if point_inside(gt, p)), None)
    for n in (1, 3, 5, 10, 30, 80, 180):
        stats[prefix + f"_at_{n}"] += int(target is not None and target <= n)
    stats[prefix + "_any"] += int(target is not None)


def stats(values):
    return {
        name: round(float(x), 3)
        for name, x in (
            ("mean", np.mean(values)),
            ("median", np.median(values)),
            ("p95", np.percentile(values, 95)),
        )
    }


def reference_audit(net, gray, gt, exact, classes):
    x, y, r, b = [int(n) for n in rect(gt)]
    sample = normalize(gray[y:b, x:r])
    logits = net.run(None, {"pixels": sample[None, None].astype("f") / 255.0})[0][0]
    p = np.exp(logits - logits.max())
    p /= p.sum()
    order = np.argsort(-p)
    exact["gt_other"] += int(order[0] == 0)
    exact["gt_accepted"] += int(order[0] > 0 and p[order[0]] >= 0.82)
    exact["gt_top1_unique_mention"] += int(len(classes) == 1 and order[0] in classes)
    exact["gt_top5_unique_mention"] += int(
        len(classes) == 1 and bool(classes.intersection(order[:5]))
    )
    exact["gt_top1_any_mention"] += int(order[0] in classes)
    exact["gt_top5_any_mention"] += int(bool(classes.intersection(order[:5])))


def old():
    cv2.setNumThreads(1)
    net = Icons(MODELS / "icons.onnx", threads=1)
    policy = Policy(MODELS / "policy.npz")
    groups = image_groups()
    counts = Counter()
    target_sizes = []
    raw_sizes = []
    accepted = []
    cpu = []
    wall = []
    with zipfile.ZipFile(RAW / "screenspot.zip") as src:
        for name, rows in sorted(groups.items()):
            bgr = read_image(src, name)
            h, w = bgr.shape[:2]
            start = time.perf_counter_ns()
            t = time.process_time_ns()
            items = net(bgr)
            cpu.append((time.process_time_ns() - t) / 1e6)
            wall.append((time.perf_counter_ns() - start) / 1e6)
            nodes = [n for n, _ in items]
            boxes = [old_box(n, w, h) for n in nodes]
            points = [center(b) for b in boxes]
            gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
            raw = proposals(gray)
            raw_sizes.append(len(raw))
            accepted.append(len(items))
            for gt in rows:
                query = gt["instruction"]
                rank, _ = policy.point(query, nodes)
                wanted = mentions(query)
                counts["tasks"] += 1
                counts["direct_label"] += int(bool(atlas_label(query)))
                counts["any_mention"] += int(bool(wanted))
                counts["unique_mention"] += int(len(wanted) == 1)
                counts["policy_top1"] += int(
                    rank is not None and point_inside(gt, points[rank])
                )
                target_sizes.append(min(gt["bbox"][2:]))
                record(counts, "raw", gt, [center(b) for b in raw])
                record(counts, "confidence", gt, points)
                for key, regions in (("raw", raw), ("accepted", boxes)):
                    best = max((overlap(rect(gt), b) for b in regions), default=0.0)
                    counts[key + "_iou25"] += int(best >= 0.25)
                    counts[key + "_iou50"] += int(best >= 0.50)
                reference_audit(net.net, gray, gt, counts, wanted)

    return {
        "images": len(groups),
        "counts": dict(counts),
        "latency_cpu_ms": stats(cpu),
        "latency_wall_ms": stats(wall),
        "raw_candidates": stats(raw_sizes),
        "accepted_candidates": stats(accepted),
        "target_short_side_px": stats(target_sizes),
    }


def _baseline_rank(policy, query, nodes, points):
    if not nodes:
        return []
    z = policy.rank(matrix(query, nodes))
    return [points[i] for i in np.argsort(-z, kind="stable")]


def _classes(crop):
    labels = list(crop.labels[:5])
    if crop.label == "other":
        labels = [("other", 0.0), *labels[:4]]
    return [LABELS.index(label) if label in LABELS else -1 for label, _ in labels]


def paired(scale):
    """One scan and one ranking pass per application, without reference crops.

    Reference-dependent diagnostics are performed later and excluded from timing.
    """
    cv2.setNumThreads(1)
    base = Icons(MODELS / "icons.onnx", threads=1)
    engine = Glyphs(MODELS)
    policy = Policy(MODELS / "policy.npz")
    groups = image_groups()
    counts = Counter()
    lat = defaultdict(list)
    agreement = Counter()
    sizes = defaultdict(list)
    with zipfile.ZipFile(RAW / "screenspot.zip") as src:
        for name, rows in sorted(groups.items()):
            frame = read_image(src, name)
            oh, ow = frame.shape[:2]
            if scale != 1.0:
                frame = cv2.resize(
                    frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA
                )
            h, w = frame.shape[:2]
            start = time.process_time_ns()
            wall = time.perf_counter_ns()
            old_items = base(frame)
            lat["old_scan_cpu"].append((time.process_time_ns() - start) / 1e6)
            lat["old_scan_wall"].append((time.perf_counter_ns() - wall) / 1e6)
            old_nodes = [node for node, _ in old_items]
            old_centers = [center(old_box(node, w, h)) for node in old_nodes]
            old_points = [(x * ow / w, y * oh / h) for x, y in old_centers]
            old_view = [
                Glyph(
                    node.box,
                    pos,
                    node.label,
                    score,
                    ((node.label, score),),
                    np.empty((0,), dtype=np.float32),
                    score,
                )
                for (node, score), pos in zip(old_items, old_centers, strict=True)
            ]
            old_lookup = dict(zip(old_view, old_points, strict=True))
            start = time.process_time_ns()
            wall = time.perf_counter_ns()
            items = engine(frame)
            lat["glyph_scan_cpu"].append((time.process_time_ns() - start) / 1e6)
            lat["glyph_scan_wall"].append((time.perf_counter_ns() - wall) / 1e6)
            points = {v: (v.point[0] * ow / w, v.point[1] * oh / h) for v in items}
            confident = [v for v in items if v.conf >= 0.82]
            new_nodes = [
                Element(v.label, "icon", v.box, source="icon") for v in confident
            ]
            new_points = [points[v] for v in confident]
            sizes["old"].append(len(old_nodes))
            sizes["new"].append(len(items))
            sizes["new_confident"].append(len(confident))
            for gt in rows:
                query = gt["instruction"]
                counts["tasks"] += 1
                start = time.process_time_ns()
                old_rank = _baseline_rank(policy, query, old_nodes, old_points)
                lat["old_rank_cpu"].append((time.process_time_ns() - start) / 1e6)
                start = time.process_time_ns()
                ranked = engine.rank(query, items)
                lat["glyph_rank_cpu"].append((time.process_time_ns() - start) / 1e6)
                new_rank = [points[v] for _, v in ranked]
                old_with_new_rank = [
                    old_lookup[v] for _, v in engine.rank(query, old_view)
                ]
                record(counts, "old_with_glyph_rank", gt, old_with_new_rank)
                same_policy = _baseline_rank(policy, query, new_nodes, new_points)
                for key, coords in (
                    ("old_policy", old_rank),
                    ("old_candidates", old_points),
                    ("glyph_policy", same_policy),
                    ("glyph_confident", new_points),
                    ("glyph_candidates", list(points.values())),
                    ("glyph_rank", new_rank),
                ):
                    record(counts, key, gt, coords)
                a = int(bool(old_rank) and point_inside(gt, old_rank[0]))
                b = int(bool(new_rank) and point_inside(gt, new_rank[0]))
                agreement[f"old_{a}_new_{b}"] += 1
                best = max(
                    (overlap(rect(gt), old_box(v, ow, oh)) for v in items), default=0.0
                )
                counts["glyph_iou25"] += int(best >= 0.25)
                counts["glyph_iou50"] += int(best >= 0.50)

                # Diagnostics only. No annotation is passed above this point.
                x, y, r, b = rect(gt)
                crop = engine.describe(
                    frame,
                    [
                        (
                            max(0, x * w / ow),
                            max(0, y * h / oh),
                            min(w, r * w / ow),
                            min(h, b * h / oh),
                        )
                    ],
                )[0]
                order = _classes(crop)
                classes = mentions(query)
                counts["unique_mention"] += int(len(classes) == 1)
                counts["gt_other"] += int(crop.label == "other")
                counts["gt_accepted"] += int(crop.conf >= 0.82)
                counts["gt_top1_unique_mention"] += int(
                    len(classes) == 1 and order[0] in classes
                )
                counts["gt_top5_unique_mention"] += int(
                    len(classes) == 1 and bool(classes.intersection(order))
                )
                ref = sorted(items, key=crop.similarity, reverse=True)
                record(counts, "gt_reference", gt, [points[v] for v in ref])

    # Exact paired binomial test for a small, familiar regression set.
    wins = agreement["old_0_new_1"]
    losses = agreement["old_1_new_0"]
    disagreements = wins + losses
    p_value = min(
        1.0,
        2
        * sum(math.comb(disagreements, i) for i in range(min(wins, losses) + 1))
        / 2**disagreements,
    )
    return {
        "scale": scale,
        "images": len(groups),
        "counts": dict(counts),
        "paired_top1": {
            **agreement,
            "two_sided_exact_p_descriptive": round(p_value, 6),
        },
        "latency_ms": {k: stats(v) for k, v in lat.items()},
        "candidates": {k: stats(v) for k, v in sizes.items()},
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path)
    p.add_argument(
        "--enhanced", action="store_true", help="Paired comparison of sealed methods"
    )
    args = p.parse_args()
    report = {
        "scope": "ScreenSpot-v2 Windows icon queries only. Public regression data. One CPU thread, original image resolution, no OCR. Counts refer to queries.",
        "vocabulary": "The benchmark has natural instructions and rectangles but no semantic class IDs. GT-crop recognition is diagnostic. unique_mention is the subset with one unambiguous phrase from the existing label and alias tables. Other instructions cannot be assigned an exact reference class this way.",
        "baseline": old(),
    }
    if args.enhanced:
        report.update(
            {
                "note": "glyph_policy runs the old Policy only on scores >= 0.82. old_with_glyph_rank passes approved legacy names and their confidence to the new ranker. glyph_rank uses the new ranker and candidates without confidence filtering. gt_reference uses a target crop drawn from the same image solely as an upper-bound diagnostic. The policy never sees it. Center coverage does not measure selection. Secondary scales use area resampling.",
                "sha256": {
                    path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                    for path in [
                        MODELS / "icons.onnx",
                        MODELS / "glyphs.onnx",
                        Path("shira/glyphs.py"),
                        Path("shira/glyph_vocab.py"),
                        Path("shira/glyph_contours.py"),
                    ]
                },
                "paired": [paired(scale) for scale in (1.0, 0.7, 0.5)],
            }
        )
    text = json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    if args.out:
        args.out.write_text(text, encoding="utf-8")
    print(text, end="")


if __name__ == "__main__":
    main()
