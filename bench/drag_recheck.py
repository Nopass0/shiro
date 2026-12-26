"""Paired CPU replay of visual rechecks. No native interaction or external data."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

from bench.drag import MODES, case_for, snapshot, unframe, with_frame
from shira import drag

SEED = 84061


class Redecode(drag.Drag):
    """Use the same rules and seam cache, discarding only the prior visual parse."""

    def solve(self, *args, **kwargs):
        self._previous = None
        return super().solve(*args, **kwargs)


def _measure(engine, mode, current, previous):
    start = time.perf_counter_ns()
    cpu = time.process_time_ns()
    answer = engine.solve(current, mode, before=previous)
    elapsed = (
        (time.process_time_ns() - cpu) / 1e6,
        (time.perf_counter_ns() - start) / 1e6,
    )
    return answer, elapsed


def _summary(values):
    median, p95 = np.percentile(values, [50, 95])
    return {
        "p50": round(float(median), 3),
        "p95": round(float(p95), 3),
        "sum": round(float(values.sum()), 3),
    }


def _report(entries):
    values = np.asarray(entries)
    row = {"n": len(entries)}
    for i, label in enumerate(("cpu_ms", "wall_ms")):
        prior, cache = values[:, 0, i], values[:, 1, i]
        row[label] = {
            "redecode": _summary(prior),
            "reuse": _summary(cache),
            "factor": round(float(prior.sum() / cache.sum()), 3),
        }
    return row


def replay(models):
    cv2.setNumThreads(1)
    engines = (Redecode(models), drag.Drag(models))
    times = defaultdict(list)
    tasks = steps = proposals = 0
    for mode in MODES:
        for n in (2, 3, 4):
            for index in range(2):
                case, _ = case_for(mode, n, SEED + 100 * n + index, index, True)
                previous = None
                history = []
                for step in range(n * n + 1):
                    # Both implementations see the same image. Screen capture, RGB
                    # generation and PNG encoding are excluded from the timer.
                    image = case.render(history)
                    frame = snapshot(with_frame(image)) | {"via": "RGB"}
                    order = (0, 1) if (step + index) % 2 == 0 else (1, 0)
                    results = {
                        i: _measure(engines[i], mode, frame, previous) for i in order
                    }
                    first, old = results[0]
                    second, new = results[1]
                    if first != second or second["retry"] or not second["placed_match"]:
                        raise ValueError("The two visual plans disagree")
                    if step and second["move_match"] is not True:
                        raise ValueError("Unverified move")
                    steps += 1
                    proposals += len(second["pairs"])
                    if step:
                        times[mode].append((old, new))
                        times["all_rechecks"].append((old, new))
                    else:
                        times["initial"].append((old, new))
                    if not second["pairs"]:
                        if (
                            step != n * n
                            or second["status"] != "done"
                            or len(set(history)) != n * n
                        ):
                            raise ValueError("Incomplete puzzle")
                        tasks += 1
                        break
                    a, b = case.identify(unframe(second["pairs"][0], image))
                    if a is None or a != b or a in history:
                        raise ValueError("Incorrect pair")
                    history.append(a)
                    previous = frame
    return {
        "experiment": "Single-core, synthetic, matched PNG inputs. Both planners use the same current code. Redecode drops the previous native visual observation before each call. Both retain the same seam cache.",
        "timing": "Alternating order. Excludes capture, PNG encoding, mouse gestures and waiting for user approval.",
        "sha256_drag_py": hashlib.sha256(Path(drag.__file__).read_bytes()).hexdigest(),
        "python": platform.python_version(),
        "platform": platform.system(),
        "numpy": np.__version__,
        "opencv": cv2.__version__,
        "seed": SEED,
        "completed_series": tasks,
        "equal_plans": steps,
        "equal_pairs": proposals,
        **{key: _report(entries) for key, entries in times.items()},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path, default=Path("models"))
    parser.add_argument("--out", type=Path, default=Path("reports/drag-recheck.json"))
    args = parser.parse_args()
    text = json.dumps(replay(args.models), indent=2) + "\n"
    args.out.parent.mkdir(exist_ok=True, parents=True)
    args.out.write_text(text, "utf8")
    print(text, end="")
