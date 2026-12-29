"""Validate the optional timing adapter and measure a single Java controller.

Only the probabilities, dimensions and timing statistics enter the report.
No video frames or game assets are exported.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from bench.motion_cache import kernel
from bench.motion_eval import load
from bench.motion_java import actions, compile_java, replay
from bench.react import BASE, base, history, sha
from bench.react_choose import realize
from bench.react_joint import classify
from bench.react_release import LOCK, MODELS, report
from bench.react_search import reference, reset
from scripts.motion import policy_files


def representations(frames):
    features = kernel()[0](frames)
    net = load(BASE)
    with torch.no_grad():
        encoded = torch.relu(net.encoder(torch.from_numpy(features)[None]))
        memory, _ = net.memory(encoded)
        plan = net.plan(memory)
        output = net.motor(torch.cat([encoded, memory, torch.tanh(plan)], -1))
        vis = torch.cat([encoded, memory], -1)[0].numpy()
        scores = np.concatenate(
            [output[0].numpy(), plan[0].numpy(), features[:, -4:]], 1
        )
    return vis, scores, history(len(frames), [0])


def test(a):
    torch.set_num_threads(1)
    with np.load(a.clip, allow_pickle=False) as f:
        meta = json.loads(f["meta"].tobytes())
        if meta["part"] != "dev":
            raise ValueError("parity uses dev only")
        frames = f["frames"]
    data = representations(frames)
    d = json.loads(LOCK.read_text())
    trials = {}
    value = {
        "episode": meta["episode"],
        "frames": len(frames),
        "source": meta["sha256"],
        "lock": sha(LOCK),
        "java": "JDK21, serial GC, 1 core, no AVX or SuperWord. Local CPU under concurrent load. YUV: Java vs full-precision PyTorch replay. RGB: same episode decoded at 128x72 for timing. No game, GL, disk or input latency included.",
        "trials": trials,
    }
    if a.rgb:
        if a.rgb.stat().st_size != len(frames) * 128 * 72 * 3:
            raise ValueError("RGB length")
        value["rgb_sha256"] = hashlib.file_digest(
            a.rgb.open("rb"), "sha256"
        ).hexdigest()
    with TemporaryDirectory() as root:
        folder = Path(root)
        yuv = folder / "stream.yuv"
        frames.tofile(yuv)
        for preset, role in (
            ("timing", "primary"),
            ("timing_alternate", "other_optimizer"),
        ):
            _, resources = policy_files(preset)
            binary = resources["shiro/motion.bin"]
            compile_java(folder, binary.read_bytes())
            raw_java, timing = replay(folder, yuv, "yuv", a.warm, a.core)
            actual, angles = actions(raw_java)
            probs, cfg = classify(MODELS / (preset + ".npz"), data)
            old = base(data[1])
            params = d["candidates"][d["selected"][role]]["params"]
            choices = reference(probs, old, [0], params)
            want, look = reset(realize(old, choices), [0])
            bad = np.any(want[:, :7] != actual[:, :7], axis=1)
            gaps = np.abs(look - angles)
            r = {
                "model": cfg["opt"],
                "binary": sha(binary),
                "mean_abs_logit_gap": float(
                    np.abs(data[1][:, :50] - raw_java[:, :50]).mean()
                ),
                "key_mismatches": int(bad.sum()),
                "max_angle_gap": float(gaps.max()),
                "angle_mismatches_above_0_001_deg": int(
                    np.count_nonzero(gaps.max(axis=1) > 0.001)
                ),
                "yuv": timing,
                "rgb": [],
            }
            if np.any(bad) or r["angle_mismatches_above_0_001_deg"]:
                print("mismatch", r, flush=True)
                raise AssertionError("review numerical differences")
            if a.rgb:
                prior = None
                for i in range(a.repeats):
                    seen, trial = replay(folder, a.rgb, "rgb", a.warm, a.core)
                    if prior is not None and not np.array_equal(seen, prior):
                        raise AssertionError("repeated run changed decisions")
                    r["rgb"].append(trial)
                    prior = seen
            trials[preset] = r
            print(
                preset,
                r["key_mismatches"],
                r["max_angle_gap"],
                [x["wall_ms"]["p95"] for x in r["rgb"]],
                flush=True,
            )
    report(a.output, value)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("clip", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--rgb", type=Path)
    p.add_argument("--warm", type=int, default=2200)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--core", type=int, default=0)
    test(p.parse_args())
