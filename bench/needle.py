"""Stream genuine GDI RGB pages without persisting text, pixels or target locations.

This benchmark checks proposals and complete absences. The separate interactive
trial uses the GUI's own post-click feedback to check action success.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from shira.needle import Needle, _observe

QUERIES = {
    "word": (
        "перекрёсток",
        "железнодорожник",
        "этаж",
        "край",
        "река",
        "гость",
        "декабрь",
        "маяк",
    ),
    "phrase": (
        "после грозы",
        "короткий рассказ",
        "поле подо льдом",
        "мягкий знак",
        "речной трамвай",
        "среди высоких сосен",
        "тёплая ночь",
        "шёпот листвы",
    ),
    "visual": ("2024", "1507", "72", "179", "605", "839", "1011", "1888"),
}


def cases(long=False):
    for index, values in enumerate(QUERIES.items()):
        kind, queries = values
        for i, target in enumerate(queries):
            yield (
                21913 + index * 101 + i * 653,
                kind,
                3 + (i * 13 + index) % 14,
                target,
                bool(i % 2),
            )
        if long:
            query = ("гравировка", "заброшенная станция", "1451")[index]
            yield (90136 + index * 901, kind, 1000, query, index == 1)


def _stream(exe, wine, seed, kind, pages, query, present):
    command = ([wine] if wine else []) + [
        str(exe.resolve()),
        str(seed),
        kind,
        str(pages),
        query,
        "present" if present else "absent",
        "rgb",
    ]
    header = b"P6\n866 832\n255\n"
    with subprocess.Popen(command, stdout=subprocess.PIPE) as process:
        for _ in range(pages):
            if process.stdout.read(len(header)) != header:
                raise ValueError("bad P6 stream")
            raw = process.stdout.read(3 * 866 * 832)
            yield np.frombuffer(raw, np.uint8).reshape(832, 866, 3)
        if process.stdout.read(1) or process.wait() != 0:
            raise ValueError("unexpected stream")


def _naive(frame):
    # Standard normalized template matching, no learned verification, word
    # boundaries, case exceptions or visual information from the executable.
    page = _observe(frame)
    needle = cv2.cvtColor(page.sample, cv2.COLOR_RGB2GRAY)
    haystack = cv2.cvtColor(page.frame[141:745, 29:797], cv2.COLOR_RGB2GRAY)
    return float(cv2.matchTemplate(haystack, needle, cv2.TM_CCOEFF_NORMED).max())


def summary(values):
    if not values:
        return {}
    return {f"p{q}": round(float(np.percentile(values, q)), 3) for q in (50, 95, 99)}


def run(exe, wine, models, long):
    cv2.setNumThreads(1)
    solver = Needle(models)
    rows = []
    by_kind = {kind: [] for kind in QUERIES}
    stats = {kind: Counter() for kind in QUERIES}
    for task in cases(long):
        seed, kind, pages, _, present = task
        previous = None
        completed = None
        for i, frame in enumerate(_stream(exe, wine, *task), 1):
            # All exported pages are drained; later pages supply no information
            # to a chain that has already stopped at a candidate.
            if completed:
                continue
            start = time.perf_counter()
            result = solver.solve_rgb(frame, before=previous)
            by_kind[kind].append((time.perf_counter() - start) * 1000)
            if not present and i <= 8:
                baseline = _naive(frame)
                stats[kind].update(
                    {
                        "absent_sample": 1,
                        "ncc_098_proposals": int(baseline >= 0.98),
                        "ncc_099999_proposals": int(baseline >= 0.99999),
                        "solver_proposals": int(result["step"] == "click"),
                    }
                )
            if result["step"] == "scroll":
                previous = frame
                continue
            valid = (
                result["kind"] == kind
                and result["visited"] == i
                and result["pages"] == pages
            )
            if present:
                valid = (
                    valid and result["step"] == "click" and result["status"] == "ready"
                )
            else:
                valid = (
                    valid
                    and i == pages
                    and result["status"] == "done"
                    and result["reason"] == "not_found"
                )
            completed = {
                "seed": seed,
                "kind": kind,
                "pages": pages,
                "expected_present": present,
                "visited": i,
                "outcome": result["step"] or result["reason"],
                "passed": valid,
            }
        if completed is None:
            raise RuntimeError("solver tried to scroll beyond the last page")
        rows.append(completed)
        print(json.dumps(completed), flush=True)
    all_ms = [x for values in by_kind.values() for x in values]
    return {
        "protocol": "P6 stream of Win32 GDI pages. Present trials measure proposals only. No clicks.",
        "renderer": "Wine" if wine else "Windows",
        "executable_sha256": hashlib.sha256(exe.read_bytes()).hexdigest(),
        "weights_sha256": hashlib.sha256(
            (models / "needle.onnx").read_bytes()
        ).hexdigest(),
        "opencv": cv2.__version__,
        "threads": 1,
        "trials": len(rows),
        "passed": sum(row["passed"] for row in rows),
        "pages_read": len(all_ms),
        "positive_proposals": sum(
            r["outcome"] == "click" and r["expected_present"] for r in rows
        ),
        "false_proposals": sum(
            r["outcome"] == "click" and not r["expected_present"] for r in rows
        ),
        "completed_absences": sum(
            r["passed"] and not r["expected_present"] for r in rows
        ),
        "read_rgb_ms": summary(all_ms),
        "read_by_kind_ms": {k: summary(v) for k, v in by_kind.items()},
        "negative_sample": {k: dict(v) for k, v in stats.items()},
        "cases": rows,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--exe", type=Path, default=Path("runs/needle/ShiroNeedle.exe"))
    parser.add_argument("--wine", default=None)
    parser.add_argument("--models", type=Path, default=Path("models"))
    parser.add_argument("--long", action="store_true")
    parser.add_argument("--report", type=Path, default=Path("reports/needle.json"))
    args = parser.parse_args()
    report = run(args.exe, args.wine, args.models, args.long)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "cases"}))
