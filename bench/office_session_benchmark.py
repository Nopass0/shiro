"""Измерение повторных запросов OCR в отдельном процессе с реальными учебными кадрами."""

import argparse
import base64
import hashlib
import json
import math
import os
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path

import cv2
import numpy as np

TESTS = (
    (
        "labels",
        "08-scan.png",
        (230, 330, 362, 488),
        "Сверь заказы и сумму без объёма",
        "ok",
        2,
    ),
    (
        "units",
        "шт-кадр-0.png",
        (230, 312, 560, 571),
        "Итоги шт наименьшие 2",
        "amount_ok",
        2,
    ),
    (
        "missing",
        "08-scan.png",
        (230, 330, 362, 488),
        "Сверь заказы и закупки",
        "missing",
        0,
    ),
    ("counts", "кадр-0.png", (230, 312, 560, 571), "Итоги ₽ ровно -9", "amount_ok", 2),
    (
        "other",
        "08-scan.png",
        (230, 330, 362, 488),
        "Сверь объём и заказы без суммы",
        "ok",
        2,
    ),
)


def query(directory, entry):
    _, name, (left, top, right, bottom), phrase, _, _ = entry
    data = (directory / name).read_bytes()
    image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if image is None or image.shape != (870, 1120, 3):
        raise ValueError("Неверный учебный кадр")
    ok, png = cv2.imencode(".png", image[top:bottom, left:right])
    if not ok:
        raise ValueError("Ошибка кодирования")
    return json.dumps(
        {"png": base64.b64encode(png).decode("ascii"), "query": phrase},
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode("utf8")


def command():
    return [
        sys.executable,
        "-I",
        "-X",
        "utf8",
        "-B",
        "-u",
        "-c",
        "import sys,runpy;sys.path.insert(0,'.');runpy.run_module(sys.argv.pop(1),run_name='__main__')",
        "integrations.office.choices",
    ]


def validate(raw, expected):
    r = json.loads(raw)
    if (
        r["reason"] != expected[4]
        or len([h for h in r["hits"] if h.get("selected", True)]) != expected[5]
    ):
        raise ValueError(expected[0], r["reason"], [h["label"] for h in r["hits"]])
    return r


def resident_kib(pid):
    file = Path("/proc") / str(pid) / "status"
    if not file.is_file():
        return None
    return int(
        next(
            v.split()[1]
            for v in file.read_text().splitlines()
            if v.startswith("VmRSS:")
        )
    )


def measure(pages, environment, session):
    args = command() + (["--session"] if session else [])
    samples, elapsed, rss = [], [], []
    started = time.perf_counter()
    with subprocess.Popen(
        args,
        env=environment,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
    ) as proc:
        watch = threading.Timer(25 * len(pages), proc.kill)
        watch.start()
        try:
            for index, page in enumerate(pages):
                t = started if index == 0 else time.perf_counter()
                proc.stdin.write(page + b"\n")
                proc.stdin.flush()
                result = proc.stdout.readline(16512)
                elapsed.append(round((time.perf_counter() - t) * 1000, 3))
                if session:
                    key, _, result = result.partition(b" ")
                    if key != hashlib.sha256(page).hexdigest().encode():
                        raise ValueError("Утеряна связь со снимком")
                    rss.append(resident_kib(proc.pid))
                if not result.endswith(b"\n"):
                    raise ValueError("Незавершённый ответ")
                samples.append(result)
            proc.stdin.close()
            if proc.wait(timeout=10) or proc.stdout.read(1):
                raise ValueError("Внеочередной ответ или аварийное завершение")
            complete = (time.perf_counter() - started) * 1000
        finally:
            watch.cancel()
            if proc.poll() is None:
                proc.kill()
    return samples, elapsed, rss, complete


def record(mail, numbers, rounds):
    pages = [
        query(mail if entry[1].endswith("scan.png") else numbers, entry)
        for entry in TESTS
    ]
    environment = {
        k: v for k, v in os.environ.items() if k.upper() in {"SYSTEMROOT", "WINDIR"}
    }
    environment.update(
        OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1"
    )
    durations = {"one_shot": [], "startup": [], "reuse": []}
    full = {"one_shot": [], "session": []}
    rss, order = [], []
    for k in range(rounds):
        indices = [(i + k) % len(pages) for i in range(len(pages))]
        order.append(indices)
        sequence = [pages[i] for i in indices]
        for kind in [(k % 2) == 1, (k % 2) == 0]:
            if kind:
                current, elapsed, memory, total = measure(sequence, environment, True)
                durations["startup"].append(elapsed[0])
                durations["reuse"].extend(elapsed[1:])
                full["session"].append(round(total, 3))
                rss.extend(memory)
            else:
                reference = []
                total = 0.0
                for page in sequence:
                    output, elapsed, _, interval = measure([page], environment, False)
                    total += interval
                    reference.extend(output)
                    durations["one_shot"].extend(elapsed)
                full["one_shot"].append(round(total, 3))
        for index, trial, base in zip(indices, current, reference, strict=True):
            if validate(trial, TESTS[index]) != validate(base, TESTS[index]):
                raise ValueError("Ответ изменился при повторном чтении")
    return {
        "platform": sys.platform,
        "python": sys.version.split()[0],
        "affinity": len(os.sched_getaffinity(0))
        if hasattr(os, "sched_getaffinity")
        else None,
        "source": ["Windows 52566271334", "Windows 52560446938"],
        "tasks": [entry[0] for entry in TESTS],
        "input_sha256": [hashlib.sha256(page).hexdigest() for page in pages],
        "order": order,
        "equivalent": rounds * len(TESTS),
        "response_ms": durations,
        "complete_round_ms": full,
        "medians_ms": {k: round(statistics.median(v), 3) for k, v in durations.items()},
        "p95_ms": {
            k: sorted(v)[math.ceil(0.95 * len(v)) - 1] for k, v in durations.items()
        },
        "total_ms": {k: round(sum(v), 3) for k, v in full.items()},
        "rss_kib": rss,
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mail", type=Path)
    cli.add_argument("numbers", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--rounds", default=10, type=int, choices=range(1, 13))
    args = cli.parse_args()
    result = record(args.mail, args.numbers, args.rounds)
    with args.output.open("x", encoding="utf-8") as out:
        out.write(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(result["medians_ms"], result["total_ms"])
