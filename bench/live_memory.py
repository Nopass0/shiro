"""Launch an isolated Rust speech replay, sampling only its own local process tree.

No existing applications are inspected. Sampling stops with the test process.
Memory totals can double-count a shared or memory-mapped page. Private commit
and working set are distinct measurements. Neither is a graphics memory meter.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import platform
import subprocess
import time
from pathlib import Path

import psutil

CASES = [
    "lockhelp",
    "deskhelp",
    "cliphelp",
    "movehelp",
    "folderhelp",
    "freezehelp",
    "inboxhelp",
    "caption",
    "interrupt",
    "recalltime",
    "recallmove",
    "recallpet",
    "voiceart",
    "voicepitch",
    "voicework",
]


def executable():
    build = [
        "cargo",
        "--config",
        "profile.test.package.shiro.opt-level=2",
        "test",
        "--locked",
        "--bin",
        "shiro",
        "--no-run",
        "--message-format=json",
    ]
    logs = subprocess.check_output(
        build, text=True, encoding="utf8", errors="replace"
    ).splitlines()
    files = [
        row["executable"]
        for line in logs
        if line.strip().startswith("{")
        for row in [json.loads(line)]
        if row.get("executable")
        and row["target"]["name"] == "shiro"
        and row["profile"]["test"]
    ]
    if len(files) != 1 or not Path(files[0]).is_file():
        raise RuntimeError("missing test harness")
    return files[0]


def sample(root):
    # .venv/Scripts/python.exe may use a redirector process. Count both the
    # redirectors and their children, plus the entire Rust client harness.
    parents = [root] + root.children(recursive=True)
    result = []
    for i, proc in enumerate(parents):
        with (
            contextlib.suppress(psutil.NoSuchProcess, psutil.AccessDenied),
            proc.oneshot(),
        ):
            mem = proc.memory_info()
            cpu = proc.cpu_times()
            result.append(
                (
                    int(i > 0),
                    mem.rss,
                    getattr(mem, "private", 0),
                    round((cpu.system + cpu.user) * 1000, 3),
                    proc.num_threads(),
                )
            )
    return result


def profile(exe, case, dest, frames, affinity):
    started = time.monotonic()
    parent = psutil.Process()
    old = parent.cpu_affinity()
    selected = sorted(old)[:affinity]
    env = {
        **os.environ,
        "SHIRO_LAB_PLAYBACK": "1",
        "SHIRO_MIC_DEMO": case,
        "SHIRO_CHAT_IMAGES": "1" if frames else "0",
        "SHIRO_CHAT_OUTPUT": str(dest),
    }
    parent.cpu_affinity(selected)
    try:
        cmd = [exe, "conversation_live", "--ignored", "--nocapture", "--test-threads=1"]
        p = subprocess.Popen(cmd, env=env)
    finally:
        parent.cpu_affinity(old)
    child = psutil.Process(p.pid)
    times = []
    interval = 0.13
    dest.mkdir(parents=True, exist_ok=True)
    try:
        while p.poll() is None:
            dt = time.monotonic() - started
            if dt > 210:
                raise TimeoutError("speech replay took over 210 seconds")
            try:
                rows = sample(child)
            except psutil.NoSuchProcess:
                break
            if rows:
                times.append(
                    [
                        round(dt * 1000, 1),
                        len(rows),
                        sum(r[1] for r in rows),
                        sum(r[2] for r in rows),
                        sum(r[4] for r in rows),
                        rows[0][1],
                        sum(r[1] for r in rows[1:]),
                        round(sum(r[3] for r in rows), 3),
                    ]
                )
            time.sleep(interval)
    finally:
        if p.poll() is None:
            with contextlib.suppress(subprocess.TimeoutExpired):
                p.wait(timeout=2)
            if p.poll() is None:
                with contextlib.suppress(psutil.NoSuchProcess):
                    for owned in child.children(recursive=True):
                        with contextlib.suppress(psutil.NoSuchProcess):
                            owned.terminate()
                p.terminate()
        status = p.wait(timeout=10)
    if not times:
        raise RuntimeError("test exited before first sample")
    peak = max(t[2] for t in times)
    fields = [
        "t_ms",
        "processes",
        "rss_sum",
        "private_committed_win",
        "threads",
        "harness_rss",
        "children_rss",
        "cpu_sum_ms",
    ]
    result = {
        "case": case,
        "platform": platform.platform(),
        "cpu": platform.processor(),
        "affinity": len(selected),
        "sample_delay": interval,
        "columns": fields,
        "frames": frames,
        "peak_sample": dict(zip(fields, max(times, key=lambda t: t[2]), strict=True)),
        "peak_by_counter": dict(
            zip(fields, map(max, zip(*times, strict=True)), strict=True)
        ),
        "returncode": status,
        "samples": times,
    }
    (dest / "processes.json").write_text(
        json.dumps(result, ensure_ascii=False) + "\n", "utf8"
    )
    print(
        case,
        len(selected),
        status,
        "peak working set sum MiB",
        round(peak / (1 << 20), 1),
        "max processes",
        result["peak_by_counter"]["processes"],
        flush=True,
    )
    return (
        status == 0
        and max(t[1] for t in times) >= 3
        and (dest / "result.json").is_file()
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dest", type=Path)
    p.add_argument("cases", choices=CASES, nargs="+")
    p.add_argument("--cpus", type=int, choices=(1, 2, 3, 4), default=4)
    p.add_argument("--images", nargs="*", choices=CASES, default=[])
    p.add_argument("--exe", type=Path)
    args = p.parse_args()
    path = args.exe or executable()
    if os.name == "nt":
        import ctypes

        ctypes.windll.kernel32.SetErrorMode(1 | 2)
    failures = []
    for case in args.cases:
        if not profile(path, case, args.dest / case, case in args.images, args.cpus):
            failures.append(case)
    if failures:
        raise SystemExit("not verified: " + ", ".join(failures))
