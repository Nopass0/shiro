"""Измерить локальную политику на одних и тех же PNG без участия браузера."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import subprocess
import sys
import tempfile
from dataclasses import asdict
from pathlib import Path
from time import perf_counter_ns, thread_time_ns

import psutil

from bench.office_agent import fresh, stats
from bench.office_variants import SERIES, inputs, write
from bench.office_web.records import Files, create_case
from shira.office_recovery import AdaptiveShift
from shira.shift import FINISH

MODES = {
    "quick": {"grouped": False},
    "grouped": {"grouped": True},
}


def memory(process):
    """Пиковая резидентная память процесса, если доступна в данной ОС."""
    if sys.platform in ("linux", "darwin"):
        import resource

        scale = 1024 if sys.platform == "linux" else 1
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * scale
    return getattr(process.memory_info(), "peak_wset", None)


def trace(root, index, scene):
    folder = root / f"{index:02d}-combined-adaptive"
    result = json.loads((folder / "result.json").read_text("utf8"))
    if not result["complete"] or any(result[k] != v for k, v in asdict(scene).items()):
        raise ValueError("Нужно записать четыре полных пилотных сеанса combined.")
    actions = folder / "shots" / "actions.jsonl"
    if actions.stat().st_size > 500_000:
        raise ValueError("Журнал слишком большой.")
    expected = [json.loads(line) for line in actions.read_text("utf8").splitlines()]
    if len(expected) != result["steps"] + 1 or not 2 <= len(expected) <= 105:
        raise ValueError("Неверная длина журнала.")
    with tempfile.TemporaryDirectory(prefix="office-replay-") as tmp:
        request = create_case(scene.seed, Files(tmp)).brief + FINISH
    for n, event in enumerate(expected, 1):
        name = f"{n:04d}.png"
        if event.pop("image") != name:
            raise ValueError("Нарушена нумерация кадров.")
        path = folder / "shots" / name
        if path.stat().st_size > 12 * 1024**2:
            raise ValueError("Кадр слишком большой.")
        yield path.read_bytes(), request if n == 1 else None, event


def replay(root, mode):
    process = psutil.Process()
    start = process.memory_info().rss
    t = thread_time_ns()
    agent = AdaptiveShift(**MODES[mode])
    initialization = (thread_time_ns() - t) / 1e6
    loaded = process.memory_info().rss
    values, wall, episodes = [], [], []
    corpus = hashlib.sha256()
    for i, scene in enumerate(fresh(SERIES["pilot"])[:4], 1):
        cpu = []
        mismatch = []
        read = 0
        for png, request, wanted in trace(root, i, scene):
            corpus.update(hashlib.sha256(png).digest())
            before = perf_counter_ns()
            tic = thread_time_ns()
            action = agent(png, request)
            cpu.append(round((thread_time_ns() - tic) / 1e6, 3))
            wall.append(round((perf_counter_ns() - before) / 1e6, 3))
            if action != wanted:
                mismatch.append(len(cpu))
            if action["action"] != "stop":
                read += agent.sight.index.read_count
        values.extend(cpu)
        episodes.append(
            {
                **asdict(scene),
                "calls": len(cpu),
                "cpu_ms": stats(cpu),
                "end": agent.stage,
                "mismatch": mismatch,
                "new_ocr_patches": read,
                "rss_bytes": process.memory_info().rss,
            }
        )
    return {
        "mode": mode,
        "initialization_cpu_ms": round(initialization, 3),
        "imported_rss_bytes": start,
        "loaded_rss_bytes": loaded,
        "peak_rss_bytes": memory(process),
        "calls": len(values),
        "matched": len(values) - sum(len(e["mismatch"]) for e in episodes),
        "input_sha256": corpus.hexdigest(),
        "cpu_ms": stats(values),
        "wall_ms": stats(wall),
        "runs": episodes,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--worker", choices=MODES)
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    if a.worker:
        print(json.dumps(replay(a.folder, a.worker)))
        return 0
    if not a.out:
        p.error("Нужен путь к отчёту --out.")
    frozen = inputs()
    rows = []
    for mode in MODES:
        outs = subprocess.check_output(
            [
                sys.executable,
                "-m",
                "bench.office_replay",
                str(a.folder),
                "--worker",
                mode,
            ]
        )
        row = json.loads(outs)
        print(mode, row["matched"], row["calls"], row["cpu_ms"], flush=True)
        rows.append(row)
    if inputs() != frozen or len({r["input_sha256"] for r in rows}) != 1:
        raise RuntimeError("Условия измерения изменились.")
    report = {
        "scope": "Повтор четырёх учебных записей combined из серии pilot, один поток и отдельный процесс на вариант. Время загрузки PNG с диска и подготовка поручения исключены. Пик RSS включает интерпретатор, подготовку поручения и загрузку моделей. Браузер не запущен. Точность означает совпадение действия со своим журналом до оптимизации.",
        "platform": platform.system(),
        "python": platform.python_version(),
        "sha256": {
            **frozen,
            "bench/office_replay.py": hashlib.sha256(
                Path(__file__).read_bytes()
            ).hexdigest(),
        },
        "results": rows,
    }
    write(a.out, report)
    return int(any(r["matched"] != r["calls"] for r in rows))


if __name__ == "__main__":
    raise SystemExit(main())
