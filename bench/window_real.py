"""Aggregate local advisory worker errors. Never record queries, frames or user actions."""

import argparse
import base64
import hashlib
import json
import math
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from bench.screen_eval import read_image, tasks
from bench.window_set import TEST
from bench.window_wire import ephemeral
from scripts.windesk import ROOT, queries
from shira.read_target import normalized
from shira.skills import printable
from shira.window_point import Cue, WindowPoint


def atlas_rows(directory):
    """Read a local subset of an extracted pinned Windows archive."""
    import ijson

    from scripts.atlas_stream import IMAGE
    from scripts.get_data import CORPORA, digest
    from scripts.target_dataset import day
    from shira.window_row import ROW

    index = Path("data/raw/windows.json")
    if not digest(index, CORPORA["windows"][-1]):
        raise ValueError("Expected pinned Windows metadata")
    selected = defaultdict(list)
    with index.open("rb") as f:
        for item in ijson.items(f, "item", use_float=True):
            name = item["img_filename"]
            if day(name) == "test":
                for entry in item["elements"]:
                    if ROW.fullmatch(entry["instruction"].lower()):
                        assert IMAGE.fullmatch(name.encode())
                        selected[name].append(entry)
    assert len(selected) == 41 and sum(map(len, selected.values())) == 43
    for name, matches in sorted(selected.items()):
        assert len({e["instruction"] for e in matches}) == 1
        task = matches[-1]
        img = directory / (hashlib.sha256(name.encode()).hexdigest() + ".png")
        if not img.is_file():
            img = directory / name
        if not img.is_file():
            raise ValueError("Missing selected Windows image")
        f = cv2.imdecode(np.frombuffer(img.read_bytes(), np.uint8), cv2.IMREAD_COLOR)
        h, w = f.shape[:2]
        if w * h > 2073600:
            scale = min((2073600 / (w * h)) ** 0.5, 3840 / max(w, h))
            f = cv2.resize(
                f, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA
            )
        l, t, r, b = task["bbox"]
        ratio = (r - l) * w / ((b - t) * h)
        kind = "square" if 0.8 <= ratio <= 1.25 else "other"
        # Two images have duplicate annotations on the same overlapping
        # target. Require a hit inside both boxes, and count each query once.
        bounds = [e["bbox"] for e in matches]
        left = np.max(np.asarray(bounds)[:, :2], axis=0)
        right = np.min(np.asarray(bounds)[:, 2:], axis=0)
        assert (left < right).all()
        yield f, [(task["instruction"], (*left, *right), kind)]


def frames(dataset, atlas=None):
    if dataset == "atlas":
        yield from atlas_rows(atlas)
        return
    if dataset == "windesk":
        for path, items in sorted(queries(ROOT, domains=TEST).items()):
            frame = cv2.imread(str(ROOT / path))
            yield frame, [(q, b, path.split("/")[0]) for q, b in items]
        return
    grouped = defaultdict(list)
    for item in tasks(Path("data/raw")):
        x, y, w, h = item["bbox"]
        grouped[item["img_filename"]].append(
            (item["instruction"], (x, y, x + w, y + h), item["data_type"])
        )
    with zipfile.ZipFile("data/raw/screenspot.zip") as src:
        for name, items in sorted(grouped.items()):
            frame = read_image(src, name)
            h, w = frame.shape[:2]
            yield frame, [(q, np.divide(b, (w, h, w, h)), k) for q, b, k in items]


def grade(answer, w, h, bounds):
    assert (
        not answer.get("safe") and not answer.get("unique") and not answer.get("action")
    )
    if answer.get("error"):
        return "worker_error"
    if answer["protected"]:
        return "protected"
    if not answer["found"]:
        return "no_match"
    assert answer["hint"] and 0 < answer["confidence"] <= 1
    l, t, r, b = np.float32(answer["bbox"])
    assert 0 <= l < r <= 1 and 0 <= t < b <= 1
    if not (
        6 <= math.ceil(r * w) - math.floor(l * w) <= 3 * w // 4
        and 5 <= math.ceil(b * h) - math.floor(t * h) <= h // 4
    ):
        return "geometry"
    x, y = round((l + r) * w * 0.5), round((t + b) * h * 0.5)
    x0, y0, x1, y1 = bounds
    return "hit" if x0 * w <= x < x1 * w and y0 * h <= y < y1 * h else "wrong"


def breakdown(values):
    counts = Counter(v[1] for v in values)
    hit, wrong = counts.pop("hit", 0), counts.pop("wrong", 0)
    n = len(values)
    t = [v[2:] for v in values if v[2] is not None]
    ms = (
        np.round(np.percentile(t, [50, 95], axis=0), 2).T.tolist()
        if t
        else [None, None]
    )
    return {
        "n": n,
        "hit": hit,
        "wrong": wrong,
        "abstain": n - hit - wrong,
        "abstain_reason": counts,
        "coverage": round((hit + wrong) / n, 5),
        "conditional_accuracy": round(hit / (hit + wrong), 5) if hit + wrong else None,
        "all_hit_ratio": round(hit / n, 5),
        "roundtrip_ms_p50_p95": ms[0],
        "worker_ms_p50_p95": ms[1],
    }


def diagnostic(rows):
    # A second pass through only the general ranker. The worker sees no labels.
    # Do not tune or lower its operating threshold on archived regression sets.
    point = WindowPoint("models")
    reasons = defaultdict(Counter)
    data = iter(rows)
    for f, items in frames("screenspot"):
        h, w = f.shape[:2]
        for query, bounds, group in items:
            kind, status, *_ = next(data)
            assert group == kind
            if status not in ("wrong", "no_match"):
                continue
            cue = Cue.parse(query.strip())
            screen = point._frame(f, cue, lambda: False)
            first, _ = point.scorer.score(screen, cue)
            x0, y0, x1, y1 = np.multiply(bounds, (w, h, w, h))
            x, y = screen.points.T
            if not np.any((x >= x0) & (x < x1) & (y >= y0) & (y < y1)):
                cause = "no_center"
            elif not first or not (
                x0 <= first.point[0] < x1 and y0 <= first.point[1] < y1
            ):
                cause = "other_first"
            else:
                cause = "correct_first"
            reasons[kind + "_" + status][cause] += 1
    assert next(data, None) is None
    return reasons


def run(dataset, root, wine, atlas=None):
    cv2.setNumThreads(1)
    seq = 1 << 63
    rows = []
    mono = 0
    with ephemeral(root, wine) as (proc, receive):
        for n, (frame, items) in enumerate(frames(dataset, atlas), 1):
            h, w = frame.shape[:2]
            assert 32 <= min(w, h) and max(w, h) <= 3840 and w * h <= 2073600
            mono += int(np.all(frame == frame[:, :, :1]))
            rgb = base64.b64encode(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)).decode(
                "ascii"
            )
            for query, bounds, kind in items:
                q = query.strip()
                if not (2 <= len(q) <= 96 and normalized(q) and printable(q)):
                    rows.append((kind, "invalid", None, None))
                    continue
                if dataset == "atlas":
                    q = f"На форме строка «{q}»"
                seq += 1
                packet = {
                    "cmd": "camera",
                    "op": "watch",
                    "seq": seq,
                    "stream": seq,
                    "hint": True,
                    "repeat": True,
                    "width": w,
                    "height": h,
                    "target": q,
                    "rgb": rgb,
                }
                line = (json.dumps(packet) + "\n").encode("ascii")
                start = perf_counter()
                proc.stdin.write(line)
                proc.stdin.flush()
                ans = receive("camera")
                ms = (perf_counter() - start) * 1000
                assert ans["seq"] == seq and ans.get("op") == "watch"
                status = grade(ans, w, h, bounds)
                rows.append((kind, status, ms, ans["ms"]))
    by_group = {
        g: breakdown([v for v in rows if v[0] == g])
        for g in sorted({v[0] for v in rows})
    }
    report = {
        "frames": n,
        "all": breakdown(rows),
        "by_group": by_group,
        "monochrome_frames": mono,
    }
    if dataset == "screenspot":
        report["second_pass"] = diagnostic(rows)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=["screenspot", "windesk", "atlas"])
    parser.add_argument("--portable", type=Path)
    parser.add_argument("--wine", action="store_true")
    parser.add_argument("--atlas-images", type=Path)
    args = parser.parse_args()
    if args.dataset == "atlas" and not args.atlas_images:
        parser.error("Atlas requires --atlas-images")
    if args.wine and not args.portable:
        parser.error("Wine requires --portable")
    print(
        json.dumps(
            run(args.dataset, args.portable, args.wine, args.atlas_images), indent=2
        )
    )
