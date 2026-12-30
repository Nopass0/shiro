"""Сверить защиту от утраты действий до и после подключения в DeskLink.

Прогоняет локальный JSONL синтетической речи без окон и внешних действий.
Не запускает клиента, не обрабатывает файлы пользователя. Граф декодера
фиксируется аудиостендом отдельно, здесь сравниваются одни и те же слова.
"""

import argparse
import hashlib
import json
import time
from collections import Counter
from pathlib import Path

import numpy as np

from bench.office_request_audio import BASE
from bench.office_spoken_eval import KEYS, metric, requests
from shira import office_request as p
from shira.desk_link import DeskLink


def inspect(source, split, graph):
    cases = [json.loads(line) for line in source.read_text("utf8").splitlines()]
    labels = requests(split)
    if len(cases) != len(labels):
        raise ValueError("Неполные входные данные")
    bridge = DeskLink(Path("models"), lambda _: None)
    output = []
    counts = {}
    times = []
    for i, (reference, sample) in enumerate(zip(labels, cases, strict=True), 1):
        if (
            any(sample[k] != v for k, v in reference.items())
            or len(sample["sha256"]) != 64
        ):
            raise ValueError("Изменились условия проверки")
        trial = {
            "index": i,
            "audio": sample["sha256"],
            "heard": sample["heard"],
            "completed": sample["completed"],
        }
        expected = reference["expected"]
        for role in ("text", "heard"):
            text = sample[role]
            proposed = None
            outcome = "incomplete"
            valid = role == "text" or (
                sample["completed"] and p.normal(text).startswith("учебная почта ")
            )
            if valid:
                seq = 2 * i + int(role == "heard")
                start = time.thread_time_ns()
                reply = bridge.request(
                    {
                        "cmd": "deskwork",
                        "seq": seq,
                        "op": "office_plan",
                        "seed": BASE,
                        "text": text,
                    }
                )
                elapsed = (time.thread_time_ns() - start) * 1.0e-6
                if i > 1:
                    times.append(elapsed)
                if (
                    reply["seq"] != seq
                    or "text" in reply
                    or bridge.work is not None
                    or bridge.policy is not None
                ):
                    raise ValueError(
                        "Нарушены условия обращения к локальному планировщику"
                    )
                if "office_plan" in reply:
                    goal = reply["office_plan"]
                    proposed = {k: goal[k] for k in KEYS}
                    outcome = "proposal"
                else:
                    error = reply.get("error", "")
                    if not error:
                        raise ValueError("Нет ответа на команду")
                    outcome = {
                        p.UNSUPPORTED: "clarify",
                        p.INVALID: "forbidden",
                        p.CONDITION: "condition",
                    }.get(error)
                    if outcome is None and error.startswith(
                        "Не удалось разобрать все части задания."
                    ):
                        outcome = "unknown_object"
                    if outcome is None:
                        raise ValueError("Неожиданная ошибка обработчика")
            status = metric(expected, proposed)
            trial[role + "_plan"] = proposed
            trial[role + "_reason"] = outcome
            trial[role + "_status"] = status
            counts.setdefault(role, Counter())[status] += 1
        output.append(trial)
    return {
        "split": split,
        "graph": graph,
        "parser_sha256": hashlib.sha256(Path(p.__file__).read_bytes()).hexdigest(),
        "weights": p.DIGEST,
        "guard": getattr(p, "GUARD_HASH", None),
        "cpu_ms": dict(
            zip(
                ("median", "p95"),
                np.round(np.percentile(times, [50, 95]), 4),
                strict=True,
            )
        ),
        "counts": counts,
        "cases": output,
    }


def compare(before, after, verbose):
    for key in ("split", "graph", "weights"):
        if before[key] != after[key]:
            raise ValueError("Нет соответствия версий")
    changes = {}
    details = []
    for a, b in zip(before["cases"], after["cases"], strict=True):
        if any(a[k] != b[k] for k in ("index", "audio", "heard", "completed")):
            raise ValueError("Разные данные в паре")
        for role in ("text", "heard"):
            key = role + "_plan"
            if b[key] != a[key] and b[key] is not None:
                raise ValueError("Фильтр добавил команду")
            old, new = a[role + "_status"], b[role + "_status"]
            if old != new:
                changes.setdefault(role, Counter())[old + "_to_" + new] += 1
            if verbose and (old != new or new in ("wrong", "false_plan")):
                print(role, b["index"], old, new, b["heard"])
        details.append(
            {
                k: v
                for k, v in b.items()
                if not k.endswith("_plan")
                or b[k.replace("_plan", "_status")] in ("wrong", "false_plan")
            }
        )
    return {
        "graph": before["graph"],
        "split": before["split"],
        "before": {k: v for k, v in before.items() if k != "cases"},
        "after": {k: v for k, v in after.items() if k != "cases"},
        "changes": changes,
        "cases": details,
    }


def main():
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("input", type=Path)
    args.add_argument(
        "--split",
        default="session",
        choices=["session", "dev", "held", "check", "blind", "limits"],
    )
    args.add_argument("--compare", type=Path)
    args.add_argument("--graph", choices=["fp16", "q7", "q8"], required=True)
    args.add_argument("--out", type=Path, required=True)
    args.add_argument("--verbose", action="store_true")
    opt = args.parse_args()
    report = inspect(opt.input, opt.split, opt.graph)
    print(opt.split, opt.graph, report["counts"])
    if opt.compare:
        report = compare(json.loads(opt.compare.read_bytes()), report, opt.verbose)
        print(report["changes"])
    with opt.out.open("x", encoding="utf8") as f:
        print(json.dumps(report, indent=2, ensure_ascii=False), file=f)


if __name__ == "__main__":
    main()
