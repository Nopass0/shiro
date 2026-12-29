"""Проверка замкнутого цикла Широ в учебном Chromium на localhost."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from bench.office_web.isolated import viewport
from bench.office_web.loop import run_agent
from bench.office_web.session import LAYOUTS, THEMES
from shira.shift import Shift


@dataclass(frozen=True)
class Scene:
    seed: int
    width: int = 1280
    height: int = 800
    theme: str = "lagoon"
    layout: str = "left"

    def __post_init__(self):
        viewport(self.width, self.height)
        if not (
            type(self.seed) is int
            and 0 <= self.seed <= 2**31 - 1
            and self.theme in THEMES
            and self.layout in LAYOUTS
        ):
            raise ValueError("Некорректные параметры сценария.")


# These are public known failures. They are neither training nor hidden tests.
REGRESSION = (
    Scene(124922, 1360, 768, "indigo", "right"),
    Scene(456281, 1158, 755, "indigo", "right"),
    Scene(496481, 1610, 778, "lagoon", "left"),
    Scene(952846, 1104, 817, "indigo", "left"),
)


def fresh(seed=3471950):
    """Four balanced style/layout combinations with unseen sizes and seeds."""
    rng = random.Random(seed)
    return tuple(
        Scene(
            rng.randrange(1_000_000, 2**31),
            rng.randrange(970, 1721),
            rng.randrange(704, 1001),
            THEMES[i % 2],
            LAYOUTS[(i // 2) % 2],
        )
        for i in range(16)
    )


def series(args):
    if args.suite == "regression":
        return REGRESSION
    if args.suite == "fresh":
        return fresh()
    if args.suite == "transfer":
        return fresh(2718281)
    if args.cases:
        if args.cases.stat().st_size > 100_000:
            raise ValueError("Слишком большой список сценариев.")
        rows = json.loads(args.cases.read_text(encoding="utf-8"))
        if not isinstance(rows, list) or not 1 <= len(rows) <= 128:
            raise ValueError("Нужен список из 1–128 сценариев.")
        return tuple(Scene(**row) for row in rows)
    return (Scene(args.seed, args.width, args.height, args.theme, args.layout),)


def digest():
    paths = (
        "models/display.onnx",
        "models/glyph_check.onnx",
        "models/dots.npz",
        "models/sight.npz",
        "models/brief.npz",
        "data/sight_route.json",
        "shira/shift.py",
        "shira/dots.py",
        "shira/sight.py",
        "shira/brief.py",
        "shira/brief_shift.py",
        "shira/brief_slots.py",
        "shira/brief_screen.py",
        "shira/brief_model.py",
        "shira/watch.py",
        "shira/quick_ocr.py",
        "shira/printnet.py",
        "bench/office_web/loop.py",
    )
    return {p: hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in paths}


def stats(values):
    if not values:
        return {}
    return {
        "mean": round(float(np.mean(values)), 3),
        "median": round(float(np.median(values)), 3),
        "p95": round(float(np.percentile(values, 95)), 3),
    }


def episode(scene, number, args):
    trace = None
    root = None
    if args.record is not None:
        root = (args.record / f"episode-{number:03d}").absolute()
        root.mkdir(parents=True, exist_ok=False)
        trace = root / "shots"
    agent = Shift()
    # The agent object itself is the callback. Only the isolated harness sees
    # the seed, browser, filesystem, generated case, and end-state verification.
    result = run_agent(
        agent,
        **asdict(scene),
        record=trace,
        root=root,
        max_steps=args.max_steps,
        max_seconds=args.max_seconds,
        chromium=args.chromium,
    )
    if root is not None:
        (root / "choices.json").write_text(json.dumps(agent.notes), encoding="utf-8")
        (root / "result.json").write_text(
            json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
    timing = result["agent_ms"]
    return {
        **asdict(scene),
        "ok": result["ok"],
        "stage": agent.stage,
        "requested_end": agent.end,
        "reason": result["reason"],
        "policy_stop": agent.reason,
        "steps": result["steps"],
        "actions": result["actions"],
        "checks": result["checks"],
        "download_verified": result["download_verified"],
        "reviewed": result["reviewed"],
        "issues": len(result["issues"]),
        "chromium": result["chromium"],
        "policy_ms": stats(timing),
        "interaction_ms": result.get("interaction_ms"),
        "wall_ms": result["wall_ms"],
    }, timing


def run(args):
    scenes = series(args)
    frozen = digest()
    rows = []
    timing = []
    for i, scene in enumerate(scenes, 1):
        row, elapsed = episode(scene, i, args)
        rows.append(row)
        timing.extend(elapsed)
        print(
            f"{i:02d}/{len(scenes)}  {scene.seed}  {scene.width}×{scene.height}  "
            f"{scene.theme} {scene.layout}  "
            f"{'готово' if row['ok'] else 'ошибка'}  "
            f"{row['steps']} действий, этап {row['stage']}",
            flush=True,
        )
    if digest() != frozen:
        raise RuntimeError("Во время проверки изменились входные файлы агента.")
    return {
        "scope": "One generated Russian request at the start, then only viewport PNGs. Isolated Chromium on the local exercise. A pass requires a verified download, all checks, review and explicit stop.",
        "suite": args.suite or ("provided" if args.cases else "single"),
        "sha256": frozen,
        "episodes": len(rows),
        "ok": sum(r["ok"] for r in rows),
        "total_actions": sum(r["steps"] for r in rows),
        "stop_reasons": dict(Counter(r["reason"] for r in rows)),
        "policy_ms": stats(timing),
        "wall_ms": stats([r["wall_ms"] for r in rows]),
        "runs": rows,
    }


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    source = p.add_mutually_exclusive_group()
    source.add_argument("--seed", type=int, default=173)
    source.add_argument("--suite", choices=("regression", "fresh", "transfer"))
    source.add_argument(
        "--cases", type=Path, help="Локальный JSON со списком параметров."
    )
    p.add_argument("--width", type=int, default=1280)
    p.add_argument("--height", type=int, default=800)
    p.add_argument("--theme", choices=THEMES, default="lagoon")
    p.add_argument("--layout", choices=LAYOUTS, default="left")
    p.add_argument("--max-steps", type=int, default=120)
    p.add_argument("--max-seconds", type=float, default=180)
    p.add_argument("--chromium", type=Path, help="Путь к установленному Chromium.")
    p.add_argument(
        "--record",
        type=Path,
        help="Сохранить учебные файлы и кадры в новом подкаталоге для каждого запуска.",
    )
    p.add_argument("--out", type=Path, help="Сохранить сводный отчёт JSON.")
    return p


def main():
    args = parser().parse_args()
    report = run(args)
    if args.out:
        args.out.parent.mkdir(exist_ok=True, parents=True)
        args.out.write_text(
            json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
    print(
        f"Успешно {report['ok']} из {report['episodes']}. Всего действий {report['total_actions']}."
    )
    return int(report["ok"] != report["episodes"])


if __name__ == "__main__":
    raise SystemExit(main())
