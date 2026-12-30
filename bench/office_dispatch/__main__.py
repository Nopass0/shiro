"""Проверка на вымышленных данных. Ввод ограничен учебной страницей и её окном приёмки."""

from __future__ import annotations

import argparse
import os
import platform
from pathlib import Path

import cv2

from .command import check
from .narrate import live_speaker
from .papers import sha
from .replay import replay
from .session import Lab, execute, json_save, plans
from .summary import metrics


def run(a):
    check(a.exe is not None and 0 <= a.seed < 1 << 31, "command")
    check(a.limit is None or 1 <= a.limit <= 12, "limit")
    check(not a.play or os.name == "nt", "playback")
    out = a.out
    out.mkdir(exist_ok=False, parents=True)
    actor = Lab(
        a.exe,
        a.base,
        visible=a.visible,
        fresh=a.fresh,
        speaker=live_speaker(a.live_voice) if a.live_voice else None,
        play=a.play,
    )
    report = {
        "seed": a.seed,
        "fresh": a.fresh,
        "limit": a.limit,
        "platform": platform.platform(),
        "wine": os.name != "nt",
        "visible": a.visible,
        "live_voice": a.live_voice is not None,
        "weights": sha(Path("models/office_dispatch.npz").read_bytes()),
        "desk_c": sha(Path("bench/office_dispatch/desk.c").read_bytes()),
    }
    rows = []
    for i, (trial, seed) in enumerate(plans(a.seed, a.fresh, a.limit)):
        t = execute(actor, out / f"task-{i:02}", trial, seed)
        print(
            i,
            trial.fault,
            seed,
            t["ok"],
            t.get("end"),
            t.get("elapsed_ms"),
            t.get("error", ""),
            flush=True,
        )
        rows.append(t)
    report["metrics"] = metrics(rows)
    json_save(out / "report.json", report)
    return report["metrics"]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--exe", type=Path, help="Собранный из desk.c dispatch.exe")
    p.add_argument("--seed", type=int, default=5270031)
    p.add_argument("--base", type=Path, default=Path(".local/models"))
    p.add_argument("--limit", type=int)
    p.add_argument("--visible", action="store_true")
    p.add_argument(
        "--play",
        action="store_true",
        help="Дополнительно воспроизвести реплики в Windows",
    )
    p.add_argument(
        "--live-voice", type=Path, help="Вычислить ответы при исполнении, каталог cl15"
    )
    p.add_argument("--fresh", action="store_true")
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    cv2.setNumThreads(1)
    result = replay(a.out) if a.verify else run(a)
    print(result, flush=True)
    if not result["passed"] or result["passed"] != result["sessions"]:
        raise SystemExit("Есть незавершённые задания")


if __name__ == "__main__":
    main()
