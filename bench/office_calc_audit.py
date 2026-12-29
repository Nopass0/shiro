"""Повтор клиентских кадров без запуска Calc и отдельная сверка XLSX."""

from __future__ import annotations

import argparse
import hashlib
import json
import tempfile
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from bench.office_calc import imported
from bench.office_calc_compare import numeric, universal
from bench.office_calc_eval import distribution, generated, should_inject, summary
from bench.office_calc_movie import check
from bench.office_calc_native import cases
from bench.office_calc_window import layout
from bench.office_portable import matches_book, read
from shira.calc_plan import COLUMNS
from shira.calc_read import Grid, Reader
from shira.calc_view import NativeAgent, NativePlanner, Unreadable, View


def audit(folder):
    cv2.setNumThreads(1)
    planner = NativePlanner()
    report = json.loads(read(folder / "result.json"))
    expected = cases(report["suite"])
    if len(report["cases"]) != len(expected):
        raise ValueError("В этом прогоне неполный набор сцен.")
    for model in ("display.onnx", "calc_win.npz"):
        if (
            report["model_sha256"][model]
            != hashlib.sha256(Path("models", model).read_bytes()).hexdigest()
        ):
            raise ValueError("Веса изменились после прогона.")
    results = []
    timings = []
    action_counts = Counter()
    digest = hashlib.sha256()
    cells = 0
    for i, ((seed, mode), case) in enumerate(
        zip(expected, report["cases"], strict=True)
    ):
        root = folder / f"{i:03}"
        result, frames = check(root, planner)
        if any(result[k] != v for k, v in case.items()) or (seed, mode) != (
            result["seed"],
            result["mode"],
        ):
            raise ValueError("Журнал не совпал со сводкой.")
        with tempfile.TemporaryDirectory(prefix="calc-w-check-") as tmp:
            task = generated(Path(tmp), seed, mode, result["scale"])
        commands = Counter(c["action"] for c in result["commands"])
        if (
            list(task.requested) != result["requested"]
            or task.order != result["order"]
            or task.rows != result["rows"]
            or task.edits != result["changed"]
            or task.edits + int(should_inject(task)) != commands["type"]
            or commands["type"] != commands["click"]
            or commands["cancel"] != commands["refocus"]
            or dict(commands) != result["actions"]
            or commands["halt"] != int(task.mode == "missing_data")
            or commands["stop"] != int(task.mode != "missing_data")
            or len(result["decision_ms"]) != len(frames)
            or result["decision_ms"][0] != result["initial_ms"]
            or len(task.expected) != result["saved_cells"]
        ):
            raise ValueError("Обнаружено расхождение в командах.")
        saved = read(root / "Результат.xlsx")
        if not task.edits and not matches_book(
            saved, layout(task.source, result["scale"])
        ):
            raise ValueError("Изменился файл без команды правки.")
        for j in range(len(frames)):
            digest.update(
                hashlib.sha256(read(root / f"{j:02}.png", 16 * 1024**2)).digest()
            )
        digest.update(hashlib.sha256(saved).digest())
        action_counts.update(commands)
        timings.extend(result["decision_ms"][1:])
        cells += len(imported(saved))
        results.append(case)
    if report["summary"] != summary(results, timings):
        raise ValueError("Сводные измерения не совпали.")
    report["replay"] = {
        "frames": sum(action_counts.values()),
        "commands": dict(action_counts),
        "independent_cells": cells,
        "frames_and_workbooks_sha256": digest.hexdigest(),
    }
    return report


def diagnose(root):
    """Только сравнение с фактической историей до первого иного действия."""
    result = json.loads(read(root / "Проверка.json"))
    planner = NativePlanner()
    agent = NativeAgent(planner, result["requested"])
    for i, previous in enumerate(result["commands"]):
        data = read(root / f"{i:02}.png", 16 * 1024**2)
        image = cv2.imdecode(np.frombuffer(data, "u1"), cv2.IMREAD_COLOR)
        try:
            cmd = agent.next(image)
        except Unreadable as err:
            return {"frame": i, "original": previous, "halt": str(err)}
        if (
            cmd.kind != previous["action"]
            or (
                cmd.kind in ("click", "refocus")
                and result.get("retry_geometry") == "quarter"
                and agent.click_point(cmd) != (previous["x"], previous["y"])
            )
            or (cmd.edit and list(cmd.edit.rect) != previous.get("rect"))
            or (cmd.kind == "type" and cmd.edit.value != previous.get("value"))
        ):
            return {"frame": i, "original": previous, "new": str(cmd)}
    return {"frames": len(result["commands"]), "phase": agent.phase}


def compare(folder):
    cv2.setNumThreads(1)
    p = NativePlanner()
    tests = {
        "display": (universal, p.model.titles),
        "calc_linux": (numeric, Reader()),
        "calc_win": (numeric, p.model.numbers),
    }
    metrics = {m: Counter() for m in tests}
    times = {m: [] for m in tests}
    total = []
    digest = hashlib.sha256()
    for i, path in enumerate(sorted(folder.glob("*.json"))):
        raw = read(path.with_suffix(".png"), 16 * 1024**2)
        digest.update(read(path))
        digest.update(raw)
        all_img = cv2.imdecode(np.frombuffer(raw, "u1"), cv2.IMREAD_COLOR)
        before = time.perf_counter_ns()
        plan = p.page(all_img, COLUMNS)
        total.append((time.perf_counter_ns() - before) / 1e6)
        data = json.loads(path.read_bytes())
        if plan.edits or tuple(data["values"][-1]) != plan.observed:
            raise ValueError("При проверке итогов обнаружена ошибка.")
        grid = View.locate(all_img)
        gray = cv2.cvtColor(grid.page(all_img, stabilize=True), cv2.COLOR_BGR2GRAY)
        boxes = Grid.locate(gray)
        rects = [boxes.rect(y, x) for y in range(1, 13) for x in range(1, 4)]
        labels = [x for row in data["values"] for x in row]
        for j in range(3):
            name = list(tests)[(i + j) % len(tests)]
            method, model = tests[name]
            stamp = time.perf_counter_ns()
            actual = method(model, gray, rects)
            times[name].append((time.perf_counter_ns() - stamp) / 1e6)
            metrics[name].update(
                "correct" if a == b else ("rejected" if a is None else "incorrect")
                for a, b in zip(actual, labels, strict=True)
            )
    training = json.loads(read(Path("reports/office-calc-window-training.json")))
    if digest.hexdigest() != training["development"]["sha256"]:
        raise ValueError("Ожидается та же отладочная выборка Windows.")
    return {
        "scope": "Отладочные листы Windows в повторе на Linux. У каждого метода 36 одинаковых ячеек на страницу. Геометрия и предобработка вне времени чтения. Время проверки страницы включает полный детектор сетки, заголовки и вычисления при использовании весов Windows. Последовательность трёх методов циклически сдвигается, отказавшие группы чисел перепроверяются по одной ячейке для сравнения.",
        "development_sha256": digest.hexdigest(),
        "model_sha256": {
            name: hashlib.sha256(Path("models", name).read_bytes()).hexdigest()
            for name in ("calc_win.npz", "calc.npz", "display.onnx")
        },
        "sheet_ms": distribution(total),
        "read_ms": {name: distribution(t) for name, t in times.items()},
        "metrics": metrics,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--out", type=Path)
    cmd = p.add_mutually_exclusive_group()
    cmd.add_argument("--diagnose", action="store_true")
    cmd.add_argument("--compare", action="store_true")
    args = p.parse_args()
    if args.diagnose:
        print(json.dumps(diagnose(args.folder), ensure_ascii=False))
        return
    result = compare(args.folder) if args.compare else audit(args.folder)
    print(
        json.dumps(result["metrics" if args.compare else "replay"], ensure_ascii=False)
    )
    if args.out:
        with args.out.open("x", encoding="utf8") as f:
            f.write(json.dumps(result, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
