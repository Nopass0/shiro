"""Offline grounding audit on the existing English ScreenSpot-v2 Windows split."""

from __future__ import annotations

import base64
import json
import time
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

from bench.screen_eval import point_inside, read_image, tasks
from shira.ground import Ground, center
from shira.memory import Memory
from shira.plan_tokens import Goal, Op, Ref, Step
from shira.policy import Policy


def sample(image):
    h, w = image.shape[:2]
    m = max(w, h)
    if m > 1700:
        image = cv2.resize(
            image, (1700 * w // m, 1700 * h // m), interpolation=cv2.INTER_AREA
        )
    ok, encoded = cv2.imencode(".png", image, [cv2.IMWRITE_PNG_COMPRESSION, 1])
    if not ok:
        raise ValueError("PNG")
    return {
        "win": {
            "app": "example.exe",
            "pid": 1,
            "handle": 1,
            "title": "",
            "class": "Test",
            "rect": [0, 0, w, h],
        },
        "nodes": [],
        "focus": "none",
        "protected": False,
        "pixels": base64.b64encode(encoded).decode("ascii"),
    }


def measure():
    cv2.setNumThreads(1)
    src = Path("data/raw")
    models = Path("models")
    memory = Memory()
    policy = Policy(models / "policy.npz")
    ground = Ground(models, Path(".local/models"), policy, memory)
    indexed = defaultdict(list)
    for row in tasks(src):
        indexed[row["img_filename"]].append(row)
    by_type = {"icon": Counter(), "text": Counter()}
    latencies = []
    with zipfile.ZipFile(src / "screenspot.zip") as archive:
        for i, (name, rows) in enumerate(sorted(indexed.items())):
            image = read_image(archive, name)
            h, w = image.shape[:2]
            snap = sample(image)
            start = time.perf_counter()
            obs = ground.observe(snap, lambda: False)
            latencies.append((time.perf_counter() - start) * 1000)
            for row in rows:
                query = row["instruction"]
                stats = by_type[row["data_type"]]
                stats["total"] += 1
                if obs.protected:
                    stats["protected"] += 1
                    continue
                index, _ = policy.point(query, obs.nodes)
                ranked = ground.rank(
                    obs, Goal.CLICK, Step(Op.CLICK, Ref.TARGET), query, query
                )

                def hit(node, row=row, w=w, h=h):
                    x, y = center(node)
                    return point_inside(row, (int(x * w), int(y * h)))

                stats["proposal_reachable"] += int(any(hit(n) for n in obs.nodes))
                stats["unrestricted_policy_hits"] += int(
                    index is not None and hit(obs.nodes[index])
                )
                if not ranked:
                    stats["abstained"] += 1
                elif len(ranked) == 1 and ranked[0].exact:
                    stats["proposed"] += 1
                    stats["proposed_hits"] += int(hit(ranked[0].node))
                else:
                    stats["asked_choice"] += 1
                    stats["choice_includes_hit"] += int(
                        any(hit(c.node) for c in ranked)
                    )
            if (i + 1) % 20 == 0:
                print(i + 1, "images", flush=True)
    memory.close()
    return {
        "split": "ScreenSpot-v2, Windows. Existing local regression set, English instructions, no UIA.",
        "method": "Ground.observe on PNG up to 1700 px, one CPU thread. Rank directly on the English target. A proposal still requires host confirmation. No desktop input or OS integration.",
        "images": len(indexed),
        "tasks": sum(c["total"] for c in by_type.values()),
        "by_type": by_type,
        "observation_ms": {
            key: round(float(np.percentile(latencies, p)), 1)
            for key, p in (("p50", 50), ("p95", 95))
        },
    }


if __name__ == "__main__":
    report = measure()
    print(report)
    Path("reports/actions-screen.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
