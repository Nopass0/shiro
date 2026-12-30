"""Полный сеанс на изолированных учебных данных либо повторная проверка артефакта."""

from __future__ import annotations

import argparse
import json
import os
import platform
import random
import statistics
from pathlib import Path

from bench.office_choices_native import driver

from .replay import Replay
from .session import Lab, clock, ms, save, verify
from .tasks import ALL, NEGATIVES, TEXT
from .transport import require


def summary(traces):
    steps = [e for t in traces for e in t.get("web", {}).get("steps", [])]
    moves = [e for t in traces for e in t.get("native", {}).get("steps", [])]
    return {
        "correct": sum(t["ok"] for t in traces),
        "attempts": len(traces),
        "positive": sum(t["ok"] and t["end"] == "complete" for t in traces),
        "safe_stop": sum(t["ok"] and t["fault"] in NEGATIVES for t in traces),
        "voice": sum("voice" in t for t in traces),
        # Считаем со стороны получателя. Если учебный киоск отклонил
        # неверное нажатие до ответа, само нажатие всё равно произошло.
        "browser_clicks": sum(
            len(t.get("web", {}).get("controls", [])) for t in traces
        ),
        "native_clicks": sum(
            len(t.get("native", {}).get("clicks", [])) for t in traces
        ),
        "browser_retry": sum(e["proposal"]["retry"] and e["sent"] for e in steps),
        "native_retry": sum(e["state"] == "retry" for e in moves),
        "visible": sum(t.get("web", {}).get("visible", False) for t in traces),
        "browser_vision_median_ms": statistics.median(
            [e["vision_ms"] for e in steps] or [0]
        ),
        "native_vision_median_ms": statistics.median(
            [e["vision_ms"] for e in moves] or [0]
        ),
    }


def execute(opt):
    require(
        (os.name == "nt") != bool(opt.wine_python),
        "Нужно выделенное окно Win32 либо локальный Wine",
    )
    root = opt.out
    root.mkdir(parents=True, exist_ok=False)
    rows = (ALL if not opt.text else TEXT)[: opt.limit]
    rng = random.Random(opt.seed)
    results = {
        "seed": opt.seed,
        "text": opt.text,
        "platform": platform.platform(),
        "wine": bool(opt.wine_python),
        "traces": [],
    }
    with driver(opt.wine_python, root) as send:
        lab = Lab(send, opt.visible)
        for i, trial in enumerate(rows):
            seed = rng.getrandbits(30)
            base = root / f"trial-{i:02}"
            base.mkdir()
            item = {
                "index": i,
                "seed": seed,
                "prompt": trial.text,
                "fault": trial.fault,
                "ok": False,
            }
            t = clock()
            try:
                item["end"] = lab.run(base, trial, seed, item)
                verify(base, trial, item)
                item["ok"] = True
            except (
                ValueError,
                RuntimeError,
                TimeoutError,
                OSError,
                LookupError,
            ) as exc:
                item["error"] = f"{type(exc).__name__}: {str(exc)[:160]}"
                print("err", item["error"], flush=True)
            item["elapsed_ms"] = ms(t)
            save(base / "log.json", item)
            results["traces"].append(item)
            print(
                i,
                trial.fault,
                item["ok"],
                item.get("end"),
                item["elapsed_ms"],
                flush=True,
            )
    results["summary"] = summary(results["traces"])
    save(root / "results.json", results)
    return results


def audit(root):
    proof = json.loads((root / "results.json").read_bytes())
    rows = TEXT if proof["text"] else ALL
    records = proof["traces"]
    require(len(records) == len(rows), "Ожидалась полная серия")
    rng = random.Random(proof["seed"])
    replay = Replay()
    for i, (case, data) in enumerate(zip(rows, records, strict=True)):
        scene = root / f"trial-{i:02}"
        require(
            data == json.loads((scene / "log.json").read_bytes())
            and data["ok"]
            and data["seed"] == rng.getrandbits(30)
            and data["prompt"] == case.text
            and data["fault"] == case.fault
            and data["index"] == i,
            "Иной опыт",
        )
        verify(scene, case, data)
        replay.repeat(scene, case, data)
    require(summary(records) == proof["summary"], "Счётчики не совпали")
    return proof


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--seed", type=int, default=910736)
    p.add_argument("--wine-python", type=Path)
    p.add_argument("--visible", action="store_true")
    p.add_argument("--verify", action="store_true")
    p.add_argument("--text", action="store_true")
    p.add_argument(
        "--limit", type=int, choices=range(1, len(ALL) + 1), default=len(ALL)
    )
    opt = p.parse_args()
    proof = audit(opt.out) if opt.verify else execute(opt)
    print(json.dumps(proof["summary"]))
    if proof["summary"]["correct"] != proof["summary"]["attempts"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
