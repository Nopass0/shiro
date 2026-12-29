"""Прогон «снимок — действие — проверка» в отдельном экземпляре Calc."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import random
import statistics
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import cv2

from bench.office_calc import SCALES, header_hashes, imported, isolated, patch, snapshot
from bench.office_web.artifacts import workbook
from bench.office_web.records import TEAMS, ZONES
from bench.office_web.session import Session
from bench.office_web.verify import truth
from shira.calc_plan import COLUMNS, Agent, Planner, Unreadable

REGIMES = ("blank", "wrong", "partial", "typo", "unchanged", "missing_data")
EARLIER = (576983278, 21407081, 16752611)


@dataclass
class Task:
    seed: int
    mode: str
    scale: int
    requested: tuple[str, ...]
    source: bytes
    expected: dict
    edits: int
    order: list[int]
    rows: int


def change(number):
    return number + 1 if number % 10 != 9 else number - 1


def generated(root, seed, mode, scale):
    """Скрытые исходные данные и правильные ответы только для проверяющего."""
    rng = random.Random(seed)
    if mode == "transfer":
        s = Session(root, seed, defer_review=True)
        _, rows = truth(s.case, s.files)
        group = s.case.group
        count = len(rows) - 2
    else:
        count = rng.randint(3, 11)
        group = rng.choice(("zone", "team"))
        names = ZONES if group == "zone" else TEAMS
        rows = [
            ("Район" if group == "zone" else "Бригада", "Заказов", "Объём", "Сумма, ₽")
        ]
        for i in range(count):
            n = rng.randint(1, 145)
            units = n * rng.randint(2, 22)
            amount = units * rng.randint(3, 350)
            rows.append((names[i % len(names)] + f" {i + 1}", n, units, amount))
        rows.append(("Итого", *(sum(row[j] for row in rows[1:]) for j in range(1, 4))))
    book = workbook(group, rows[1:-1])
    order = list(range(4))
    rng.shuffle(order)
    todo = list(COLUMNS)
    rng.shuffle(todo)
    if mode == "partial":
        todo = todo[: rng.randint(1, 2)]
    elif mode == "transfer":
        todo = ["Сумма", "Объём", "Заказов"]
    changes = {}
    changed = 0
    for j in range(1, 4):
        address = f"{'ABCD'[j]}{len(rows)}"
        if mode == "unchanged" or (mode == "wrong" and j == 2):
            continue
        if mode in ("partial", "wrong") or (mode == "transfer" and j == 1):
            changes[address] = change(rows[-1][j])
        else:
            changes[address] = None
        changed += int(COLUMNS[j - 1] in todo)
    if mode == "missing_data":
        changes[f"C{rng.randint(2, count + 1)}"] = None
        changed = 0
    # Ожидается только исправление запрошенных итогов. Некорректные
    # значения в соседних, не запрошенных колонках менять запрещено.
    expect = {}
    for i, row in enumerate(rows, 1):
        for col, j in zip("ABCD", order, strict=True):
            value = row[j]
            if mode == "missing_data" or (j and COLUMNS[j - 1] not in todo):
                value = changes.get(f"{'ABCD'[j]}{i}", value)
            if value is not None:
                expect[f"{col}{i}"] = value
    return Task(
        seed,
        mode,
        scale,
        tuple(todo),
        patch(book, changes, order),
        expect,
        changed,
        order,
        count,
    )


def ms(start):
    return round((time.perf_counter_ns() - start) / 1e6, 3)


def should_inject(task):
    return task.mode in ("typo", "transfer", "route")


def record(path, raw):
    if path is not None:
        with path.open("xb") as stream:
            stream.write(raw)


def interact(app, planner, task, dest=None, *, actor=Agent, captured=None):
    """Из среды к визуальному агенту идут только BGR-кадры и названия колонок."""
    if dest is not None:
        dest.mkdir(parents=True, exist_ok=False)
        record(dest / "Исходный.xlsx", task.source)
    # Агент не получает путь к книге, масштаб, адреса, номер задания и эталоны.
    agent = actor(planner, task.requested)
    ticks, commands = [], []
    injected = False
    reason = ""
    start = time.perf_counter_ns()
    app.generated(task.source, task.scale)
    extra_frames = 0
    image = None
    for i in range(15):
        if commands and commands[-1]["action"] == "type":
            try:
                image, count = app.settled(image)
            except TimeoutError as e:
                reason = str(e)
                break
            extra_frames += count - 1
        else:
            image = app.frame()
        if captured is not None:
            captured()
        snapshot(dest, f"{i:02}.png", image)
        t = time.perf_counter_ns()
        try:
            decision = agent.next(image)
        except Unreadable as e:
            ticks.append(ms(t))
            reason = str(e)
            commands.append({"action": "halt"})
            break
        ticks.append(ms(t))
        action = {"action": decision.kind}
        commands.append(action)
        if decision.kind == "stop":
            break
        if decision.kind in ("click", "refocus"):
            x, y = (
                agent.click_point(decision)
                if actor is not Agent
                else decision.edit.center()
            )
            action.update(
                x=x, y=y, header=decision.edit.header, rect=decision.edit.rect
            )
            app.click(x, y)
        elif decision.kind == "cancel":
            app.cancel()
        elif decision.kind == "type":
            value = decision.edit.value
            typed = value
            if should_inject(task) and not injected:
                injected = True
                typed = change(value)
            action.update(
                typed=typed,
                value=value,
                header=decision.edit.header,
                rect=decision.edit.rect,
            )
            app.type(typed)
        else:
            raise ValueError("Недопустимая команда.")
    else:
        reason = "Превышен лимит действий."
    if actor is not Agent and (agent.phase != "done" or reason):
        # При неподтверждённом фокусе не сохраняем даже ранее введённые числа.
        # На диске остаётся исходный файл, временный процесс будет закрыт.
        saved = app.unchanged()
    else:
        saved = app.save()
    elapsed = ms(start)
    if dest is not None:
        record(dest / "Результат.xlsx", saved)
    return agent, commands, ticks, injected, reason, extra_frames, elapsed, saved


def evaluate(app, planner, task, dest=None, *, actor=Agent):
    agent, commands, ticks, injected, reason, extra_frames, elapsed, saved = interact(
        app, planner, task, dest, actor=actor
    )
    actual = imported(saved)
    actions = Counter(item["action"] for item in commands)
    edits = task.edits + int(should_inject(task))
    if task.mode == "missing_data":
        success = (
            agent.phase == "halted"
            and actions == {"halt": 1}
            and reason == "Пустое значение в исходных строках."
        )
    else:
        success = (
            agent.phase == "done"
            and injected == should_inject(task)
            and agent.corrections == int(injected)
        )
    success &= actual == task.expected and actions["click"] == actions["type"] == edits
    success &= (
        actions["cancel"] == actions["refocus"] == getattr(agent, "recoveries", 0)
    )
    stats = {
        "seed": task.seed,
        "os": platform.system(),
        "transport": "kit" if actor is Agent else "window",
        "mode": task.mode,
        "scale": task.scale,
        "order": task.order,
        "rows": task.rows,
        "requested": task.requested,
        "actions": dict(actions),
        "initial_ms": ticks[0],
        "full_ms": elapsed,
        "changed": task.edits,
        "extra_frames": extra_frames,
        "readback": agent.readback,
        "corrections": agent.corrections,
        "injected": injected,
        "reason": reason,
        "saved_cells": len(actual),
        "saved_correct": actual == task.expected,
        "ok": success,
    }
    if actor is not Agent:
        stats["retry_geometry"] = "quarter"
        stats["opening_extra"] = app.opening_extra
    if dest is not None:
        trace = dict(
            stats,
            commands=commands,
            decision_ms=ticks,
            sha256=hashlib.sha256(saved).hexdigest(),
        )
        record(
            dest / "Проверка.json",
            (json.dumps(trace, ensure_ascii=False, indent=2) + "\n").encode(),
        )
    return stats, ticks


def distribution(times):
    t = sorted(times)
    return {
        "count": len(t),
        "median": round(statistics.median(t), 3),
        "p95": t[math.ceil(0.95 * len(t)) - 1],
        "max": t[-1],
    }


def summary(results, ticks):
    groups = {}
    for mode in ("transfer", *REGIMES):
        subset = [r for r in results if r["mode"] == mode]
        if subset:
            groups[mode] = {
                "count": len(subset),
                "passed": sum(r["ok"] for r in subset),
            }
    actions = Counter()
    for row in results:
        actions.update(row["actions"])
    return {
        "count": len(results),
        "passed": sum(r["ok"] for r in results),
        "by_mode": groups,
        "saved_correct": sum(r["saved_correct"] for r in results),
        "nonempty_saved_cells": sum(r["saved_cells"] for r in results),
        "actions": dict(actions),
        "injected": sum(r["injected"] for r in results),
        "corrections": sum(r["corrections"] for r in results),
        "extra_frames": sum(r["extra_frames"] for r in results),
        "initial_ms": distribution([r["initial_ms"] for r in results]),
        "followup_ms": distribution(ticks) if ticks else None,
        "full_ms": distribution([r["full_ms"] for r in results]),
    }


def run(args):
    cv2.setNumThreads(1)
    planner = Planner()
    rng = random.Random(args.seed)
    cases = (
        [(seed, "transfer", 10 + j) for j, seed in enumerate(EARLIER)]
        if args.transfer
        else []
    )
    seeds = rng.sample(range(1, 2**31), args.count)
    if set(seeds).intersection(EARLIER):
        raise ValueError("Пересечение с предыдущими заданиями.")
    for i, seed in enumerate(seeds):
        cases.append((seed, REGIMES[i % len(REGIMES)], SCALES[i % len(SCALES)]))
    if args.out.exists() or not cases:
        raise ValueError("Нужен новый путь отчёта и непустой список заданий.")
    if args.record is not None:
        args.record.mkdir(parents=True, exist_ok=False)
    results, ticks = [], []
    with isolated(args.program, args.headers) as (app, version):
        for i, (seed, mode, scale) in enumerate(cases):
            task = generated(app.root, seed, mode, scale)
            dest = args.record / f"{i:03}" if args.record is not None else None
            result, times = evaluate(app, planner, task, dest)
            if not result["ok"]:
                print(json.dumps(result, ensure_ascii=False), flush=True)
            elif (i + 1) % 10 == 0:
                print(f"Заданий завершено {i + 1}.", flush=True)
            results.append(result)
            ticks.extend(times[1:])
    report = {
        "scope": "Отдельный движок Calc через LibreOfficeKit без окон. Синтетические книги. Получает изображение страницы и список заголовков. Изменяет через события мыши и клавиатуры, после сохранения независимая проверка всех значений. Полное время включает открытие и сохранение, без сборки, старта процесса, загрузки моделей и проверки XML. Начальное время от кадра до команды. Время последующих решений включает остановки.",
        "platform": platform.platform(),
        "version": version,
        "headers_sha256": header_hashes(args.headers),
        "model_sha256": hashlib.sha256(
            Path("models/calc.npz").read_bytes()
        ).hexdigest(),
        "seed": args.seed,
        "summary": summary(results, ticks),
        "cases": results,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    record(args.out, (json.dumps(report, ensure_ascii=False, indent=2) + "\n").encode())
    print(json.dumps(report["summary"], ensure_ascii=False), flush=True)
    return int(not all(row["ok"] for row in results))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--program", type=Path, required=True)
    p.add_argument("--headers", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--record", type=Path)
    p.add_argument("--seed", type=int, default=783591)
    p.add_argument("--count", type=int, default=30)
    p.add_argument("--transfer", action="store_true")
    args = p.parse_args()
    if not 0 <= args.count <= 250:
        p.error("Допускается до 250 новых заданий за прогон.")
    raise SystemExit(run(args))


if __name__ == "__main__":
    main()
