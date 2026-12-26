"""Offline evaluation of Shiro's drag proposals, including optional GDI exports."""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import time
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

from scripts.drag_data import TEST_PAINT, board, jigsaw, paint, photo_image, photographs
from shira.drag import Drag, _evidence, _search, _strips

MODES = ("puzzle", "cards", "jigsaw")
SHIFTS = {
    "native": {},
    "scaled_down": {"scale": 0.81, "brightness": 12, "source_light": -8, "noise": 1},
    "scaled_up": {"scale": 1.31, "brightness": -9, "source_light": 9},
}


def snapshot(rgb):
    ok, data = cv2.imencode(
        ".png", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_PNG_COMPRESSION, 1]
    )
    if not ok:
        raise RuntimeError("encoding")
    h, w = rgb.shape[:2]
    return {
        "win": {
            "handle": 225,
            "pid": 678,
            "app": "ShiroBlocks.exe",
            "class": "ShiroBlockLab",
            "rect": [-w, 35, 0, 35 + h],
            "title": "Мастерская · Задания мышью",
        },
        "pixels": base64.b64encode(data).decode("ascii"),
        "via": "PrintWindow",
        "focus": "none",
        "protected": False,
        "nodes": [],
    }


def summary(items):
    if not items:
        return {}
    numbers = np.asarray(items, dtype=np.float64)
    return {
        k: round(float(np.percentile(numbers, p)), 3)
        for p, k in ((50, "p50"), (95, "p95"))
    }


class Score:
    def __init__(self):
        self.metrics = Counter()
        self.skips = Counter()
        self.latency = []
        self.confidence = []

    def add(self, outcome, ms, n, kind, identify):
        stats = self.metrics
        self.latency.append(ms)
        stats["boards"] += 1
        stats["labels"] += n * n
        if outcome["status"] != "ready":
            self.skips[outcome["reason"]] += 1
            return
        self.confidence.append(outcome["confidence"])
        stats["accepted"] += 1
        pairs = [identify(pair) for pair in outcome["pairs"]]
        right = sum(i is not None and i == j for i, j in pairs)
        stats["first_correct"] += int(
            bool(pairs) and pairs[0][0] is not None and pairs[0][0] == pairs[0][1]
        )
        stats["emitted"] += len(pairs)
        stats["correct"] += right
        exact = (
            right == n * n == len(pairs)
            and len({i for i, _ in pairs}) == n * n
            and kind == outcome["kind"]
        )
        stats["solved"] += int(exact)
        stats["wrong_boards"] += int(not exact)

    def report(self):
        return dict(self.metrics) | {
            "abstentions": dict(self.skips),
            "read_ms": summary(self.latency),
            "lowest_score": min(self.confidence, default=None),
        }


def gdi_truth(kind, n, seed):
    """Independent scoring oracle for bench/windows/blocks.c. Never used by inference."""
    state = (seed * 2654435761 + 53) & 0xFFFFFFFF

    def next_value():
        nonlocal state
        state ^= (state << 13) & 0xFFFFFFFF
        state ^= state >> 17
        state ^= (state << 5) & 0xFFFFFFFF
        return state

    def permutation():
        order = list(range(n * n))
        for i in range(n * n - 1, 0, -1):
            j = next_value() % (i + 1)
            order[i], order[j] = order[j], order[i]
        return order

    src = permutation()
    dest = list(range(n * n)) if kind != "cards" else permutation()
    side = {2: 112, 3: 88, 4: 68}[n]
    half = ((side + 16) * n - 10) // 2
    first = (222 - half + next_value() % 21 - 10, 627 - half + next_value() % 13 - 6)
    second = (
        642 - half + next_value() % 26 - 13,
        (321 if kind != "cards" else 383) - half + next_value() % 19 - 9,
    )

    def locate(x, y, origin, perm):
        for i, item in enumerate(perm):
            rel_x = x - origin[0] - i % n * (side + 16)
            rel_y = y - origin[1] - i // n * (side + 16)
            if 3 <= rel_x < side + 3 and 3 <= rel_y < side + 3:
                return item
        return None

    def identify(pair):
        ax, ay = pair["start"]
        bx, by = pair["end"]
        return locate(ax * 866, ay * 832, first, src), locate(
            bx * 866, by * 832, second, dest
        )

    return identify


def with_frame(rgb):
    return cv2.copyMakeBorder(rgb, 32, 8, 8, 8, cv2.BORDER_CONSTANT, value=(45, 50, 60))


def unframe(pair, content):
    h, w = content.shape[:2]
    return {
        name: ((x * (w + 16) - 8) / w, (y * (h + 40) - 32) / h)
        for name in ("start", "end")
        for x, y in [pair[name]]
    }


def gdi(net, folder):
    raw, exterior = Score(), Score()
    grouped = defaultdict(Score)
    for path in sorted(folder.glob("*.ppm")):
        rgb = cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)
        # The solver sees pixels alone. Only the scorer later sees filenames.
        t = time.perf_counter()
        result = net.solve_rgb(rgb)
        ms = (time.perf_counter() - t) * 1000
        kind, dim, seed = path.stem.split("-")
        n = int(dim)
        truth = gdi_truth(kind, n, int(seed))
        raw.add(result, ms, n, kind, truth)
        grouped[kind].add(result, ms, n, kind, truth)
        for brightness in (-11, 13):
            frame = with_frame(
                np.uint8((rgb.astype(np.int16) + brightness).clip(0, 255))
            )
            screen = snapshot(frame)
            t = time.perf_counter()
            result = net.solve(screen)
            ms = (time.perf_counter() - t) * 1000
            exterior.add(
                result,
                ms,
                n,
                kind,
                lambda pair, fn=truth, im=rgb: fn(unframe(pair, im)),
            )
    return {
        "rgb": raw.report(),
        "padded_png": exterior.report(),
        "by_kind": {k: v.report() for k, v in grouped.items()},
    }


def case_for(kind, n, seed, index, force_unique=False):
    layout = ("normal", "reverse", "scatter")[index % 3]
    interpolation = (cv2.INTER_NEAREST, cv2.INTER_AREA, cv2.INTER_LINEAR)[
        (index // 3) % 3
    ]
    families = TEST_PAINT[:3] if force_unique else TEST_PAINT
    if kind == "puzzle" and not force_unique:
        families = (*families, "solid")
    name = families[(index + index // 9) % len(families)]
    if kind == "jigsaw":
        image = paint(np.random.default_rng(seed), name, n)
        return jigsaw(seed, n, layout, image, interpolation), name
    return board(seed, kind, n, layout, name), name if kind == "puzzle" else "symbols"


def generated(net, count):
    mode_stats = defaultdict(Score)
    by_effect = defaultdict(Score)
    by_family = defaultdict(Score)
    by_size = defaultdict(Score)
    for k, kind in enumerate(MODES):
        for n in (2, 3, 4):
            for index in range(count):
                # Use the same composition across effects to isolate resampling.
                seed = 611109 + k * 12000 + n * 1000 + index
                case, family = case_for(kind, n, seed, index)
                for scenario, opts in SHIFTS.items():
                    rgb = case.render(**opts)
                    t = time.perf_counter()
                    pred = net.solve_rgb(rgb, mode=kind)
                    ms = 1000 * (time.perf_counter() - t)
                    for group in (
                        mode_stats[kind],
                        by_effect[kind + "_" + scenario],
                        by_family[kind + "_" + family],
                        by_size[f"{kind}_{n}"],
                    ):
                        group.add(pred, ms, n, kind, case.identify)
        print(kind, json.dumps(mode_stats[kind].report()), flush=True)
    return {
        "per_kind": {k: v.report() for k, v in mode_stats.items()},
        "by_effect": {k: v.report() for k, v in by_effect.items()},
        "by_family": {k: v.report() for k, v in by_family.items()},
        "by_size": {k: v.report() for k, v in by_size.items()},
    }


def chain(net, case, initial=()):
    """Emulate accepting just one proposed move before each observation."""
    history = list(initial)
    before = None
    times = []
    for _ in range(case.n**2 + 1):
        rgb = case.render(history)
        current = snapshot(with_frame(rgb))
        t = time.perf_counter()
        result = net.solve(current, mode=case.kind, before=before)
        times.append(1000 * (time.perf_counter() - t))
        if result["status"] == "ask":
            return result["reason"], history, times
        if (
            (before is not None and result["move_match"] is not True)
            or not result["placed_match"]
            or result["placed"] != len(history)
            or result["remaining"] != case.n**2 - len(history)
        ):
            return "verification", history, times
        if result["status"] == "done" and len(history) == case.n**2:
            return "done", history, times
        if not result["pairs"]:
            return "empty", history, times
        a, b = case.identify(unframe(result["pairs"][0], rgb))
        if a != b or a is None or a in history:
            return "wrong", history, times
        history.append(a)
        before = current
    return "cycle", history, times


def sequences(net, count):
    report = {}
    for k, kind in enumerate(MODES):
        for n in (2, 3, 4):
            stats = Counter()
            overhead = []
            for j in range(count):
                seed = 371189 + 10000 * k + n * 100 + j
                case, _ = case_for(kind, n, seed, j)
                event, history, times = chain(net, case)
                stats[event] += 1
                stats["moves"] += len(history)
                overhead.extend(times)
            report[f"{kind}_{n}"] = dict(stats) | {
                "frames": len(overhead),
                "frame_ms": summary(overhead),
            }
    return report


def controls(net, case):
    """Two unguarded edge-only baselines with known crops and identical search."""
    # Reorder pieces by their observed locations, not the answer key.
    order = sorted(range(len(case.sources)), key=lambda i: case.sources[i][1::-1])
    first, second = _strips([case.pieces[i] for i in order])
    m = len(order)
    axes, u, v = np.where(np.broadcast_to(~np.eye(m, dtype=bool), (2, m, m)))
    left, right = first[axes, u], second[axes, v]
    physical = -np.abs(left[:, 0] - right[:, 0]).mean(axis=(1, 2))
    logits = net.seams.run(None, {"evidence": _evidence(left, right)})[0]
    out = {}
    for name, scores in (("colour", physical), ("neural", logits)):
        table = np.full((2, m, m), -1000.0, dtype=np.float32)
        table[axes, u, v] = scores
        options, values = _search(table, [], lambda: False)
        guess = options[values.argmax()]
        out[name] = int(all(order[p] == i for i, p in enumerate(guess)))
    return out


def photographic(net, path, split):
    images, credits = photographs(path, [split])
    stats = Score()
    groups = defaultdict(Score)
    baselines = Counter()
    for i, raw in enumerate(images[split]):
        n = 2 + i % 3
        scene = jigsaw(
            397370 + i,
            n,
            ("normal", "reverse", "scatter")[i // 3 % 3],
            photo_image(raw),
            (cv2.INTER_NEAREST, cv2.INTER_AREA, cv2.INTER_LINEAR)[i // 9 % 3],
        )
        rgb = scene.render()
        t = time.perf_counter()
        prediction = net.solve_rgb(rgb, mode="jigsaw")
        ms = 1000 * (time.perf_counter() - t)
        stats.add(prediction, ms, n, "jigsaw", scene.identify)
        groups[n].add(prediction, ms, n, "jigsaw", scene.identify)
        baselines.update(controls(net, scene))
    return {
        "all": stats.report(),
        "by_size": {str(k): v.report() for k, v in groups.items()},
        "unguarded_correct_with_oracle_crops": dict(baselines),
    }, credits[split]


def manual_checks(net):
    case, _ = case_for("jigsaw", 3, 4537, 1)
    initial = case.render()
    initial_result = net.solve_rgb(initial, mode="jigsaw")
    i, _ = case.identify(initial_result["pairs"][0])
    other = (i + 1) % 9
    wrong = case.render([i], wrong={i: other})
    changed = case.render([other])
    blocked = {
        "no_move": net.solve_rgb(initial, mode="jigsaw", before=initial),
        "wrong_content": net.solve_rgb(wrong, mode="jigsaw", before=initial),
        "wrong_cell": net.solve_rgb(changed, mode="jigsaw", before=initial),
        "interrupted": net.solve_rgb(initial, mode="jigsaw", cancel=lambda: True),
    }
    for kind in MODES:
        case, _ = case_for(kind, 3, 11871, 0)
        case.pieces[0] = case.pieces[1].copy()
        blocked["duplicate_" + kind] = net.solve_rgb(case.render(), mode=kind)
    return {
        name: result["reason"] if not result["pairs"] else "unsafe"
        for name, result in blocked.items()
    }


def explicit_gdi(net, folder):
    """Known task kind and pixel-only emulation of the next frame."""
    by_mode = defaultdict(Score)
    chains = defaultdict(Counter)
    for path in sorted(folder.glob("*.ppm")):
        kind, n, seed = path.stem.split("-")
        n = int(n)
        rgb = cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)
        prior = None
        observed = set()
        sizes = np.array([rgb.shape[1], rgb.shape[0]] * 2)
        for move in range(n * n + 1):
            t = time.perf_counter()
            r = net.solve_rgb(rgb, mode=kind, before=prior)
            if not move:
                ms = 1000 * (time.perf_counter() - t)
                oracle = gdi_truth(kind, n, int(seed))
                by_mode[kind].add(r, ms, n, kind, oracle)
            if not r["pairs"]:
                chains[kind][r["reason"] or r["status"]] += 1
                break
            pair = r["pairs"][0]
            i, j = oracle(pair)
            if i is None or i != j or i in observed:
                chains[kind]["wrong"] += 1
                break
            observed.add(i)
            prior = rgb
            rgb = rgb.copy()
            x, y, x2, y2 = np.rint(sizes * pair["source_box"]).astype(int)
            l, t, u, v = np.rint(sizes * pair["target_box"]).astype(int)
            rgb[t:v, l:u] = (72, 197, 144)
            rgb[t + 3 : v - 3, l + 3 : u - 3] = prior[y + 3 : y2 - 3, x + 3 : x2 - 3]
            rgb[y:y2, x:x2] = (29, 39, 61)
            chains[kind]["moves"] += 1
    return {
        "scope": "Explicit mode. Only the initial RGB frame is provided by GDI. Later moves are emulated in memory using predicted rectangles.",
        "first_frame": {k: v.report() for k, v in by_mode.items()},
        "sequences": {k: dict(v) for k, v in chains.items()},
    }


def run(args):
    net = Drag(args.models)
    if args.explicit_gdi:
        result = explicit_gdi(net, args.gdi)
        print(json.dumps(result))
        if args.save:
            Path("reports/drag_gdi.json").write_text(
                json.dumps(result, indent=2) + "\n", encoding="utf8"
            )
        return result
    out = {
        "environment": "CPU, one thread. No desktop input. Elapsed time covers solving and PNG decoding where applicable.",
        "models": {
            k: {
                "bytes": (args.models / k).stat().st_size,
                "sha256": hashlib.sha256((args.models / k).read_bytes()).hexdigest(),
            }
            for k in ("drag.onnx", "drag_seams.onnx")
        },
        "synthetic_per_size": args.count,
        "negative_checks": manual_checks(net),
    }
    if args.gdi.exists():
        out["gdi"] = gdi(net, args.gdi)
        print("GDI", json.dumps(out["gdi"]["rgb"]), flush=True)
    if args.count:
        out["synthetic"] = generated(net, args.count)
    if args.chains:
        out["sequences"] = sequences(net, args.chains)
        print("sequences", json.dumps(out["sequences"]), flush=True)
    if args.flowers:
        out["sample"] = args.split
        out["photographs"], credits = photographic(net, args.flowers, args.split)
        print("photos", json.dumps(out["photographs"]), flush=True)
        if args.save and args.split == "test":
            Path("reports/drag_test_credits.json").write_text(
                json.dumps(
                    {
                        "dataset": "TensorFlow Flowers",
                        "license": "https://creativecommons.org/licenses/by/2.0/",
                        "modifications": "Centre crops, resampling and cutting into rectangles for offline evaluation.",
                        "photo_credits": credits,
                    },
                    ensure_ascii=False,
                    indent=2,
                )
                + "\n",
                encoding="utf8",
            )
    if args.save:
        Path("reports/drag.json").write_text(
            json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf8"
        )
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", type=Path, default=Path("models"))
    parser.add_argument("--gdi", type=Path, default=Path("runs/blocks"))
    parser.add_argument("--explicit-gdi", action="store_true")
    parser.add_argument("--count", type=int, default=36)
    parser.add_argument("--chains", type=int, default=4)
    parser.add_argument("--flowers", type=Path)
    parser.add_argument("--split", choices=("validation", "test"), default="validation")
    parser.add_argument("--save", action="store_true")
    args = parser.parse_args()
    if not 0 <= args.count <= 500 or not 0 <= args.chains <= 100:
        parser.error("invalid sample count")
    run(args)
