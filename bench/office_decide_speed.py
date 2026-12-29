"""Парное сравнение полного и локального чтения одних и тех же кадров."""

import argparse
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import cv2
import numpy as np

from integrations.office.decide import WindowAddress, choose, load_model, see
from bench.office_decide_verify import CASES, verify


def scenes(folder):
    verified = verify(folder)
    for name, goal in CASES.items():
        path = folder if name == "main" else folder / name
        events = json.loads((path / "route.json").read_bytes())["events"]
        frames = [
            e["detail"]
            for e in events
            if e["kind"] == "frame" and not e["detail"]["capture"]
        ]
        decisions = [e["detail"] for e in events if e["kind"] == "policy"]
        for frame, policy in zip(frames, decisions, strict=True):
            image = cv2.imdecode(
                np.frombuffer((path / frame["file"]).read_bytes(), np.uint8),
                cv2.IMREAD_COLOR,
            )
            yield image, goal, policy, verified["branches"][name]["screens_sha256"]


def timing(values):
    return {
        "samples": len(values),
        "median_ms": round(median(values), 3),
        "p95_ms": round(float(np.percentile(values, 95)), 3),
    }


def measure(folder):
    frames = list(scenes(folder))
    reader = WindowAddress()
    values = load_model()
    elapsed = {True: [], False: []}
    infer = []
    for mode in (False, True):
        see(frames[0][0], reader, full=mode)
    for j in range(2):
        for i, (image, goal, policy, _) in enumerate(frames):
            observations = []
            first = (i + j) % 2 == 0
            for full in [first, not first]:
                start = perf_counter()
                obs = see(image, reader, full=full)
                ready = perf_counter()
                action, confidence = choose(obs, goal, policy["read"], values)
                end = perf_counter()
                if (
                    action != policy["action"]
                    or abs(confidence - policy["score"]) > 0.00001
                ):
                    raise ValueError("Разный выбор")
                observations.append(obs)
                elapsed[full].append((ready - start) * 1000)
                infer.append((end - ready) * 1000)
            if observations[0] != observations[1]:
                raise ValueError("Изменились отметки или точка")
    return {
        "recordings": sorted({f[-1] for f in frames}),
        "frames": len(frames),
        "alternate_rounds": 2,
        "full": timing(elapsed[True]),
        "local": timing(elapsed[False]),
        "decision": timing(infer),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    measurement = measure(args.folder)
    with args.out.open("x", encoding="utf8") as file:
        print(json.dumps(measurement, indent=2), file=file)
    print(measurement)
