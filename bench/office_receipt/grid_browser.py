"""Открой строку по номеру, проверь карточку и выгрузи только совпавшую CSV."""

from __future__ import annotations

import argparse
import json
import time
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path

import cv2
import numpy as np

from bench.office_unseen.transport import (
    FrameChanged,
    InitialTimeout,
    digest,
    require,
    window,
)
from integrations.office.receipt_scan import Reader

from .grid_actor import Operator
from .grid_scene import KINDS, Till, payload


def clock(start):
    return round(1000 * (time.perf_counter() - start), 3)


def run(operator, desk, folder, started, *, cancel):
    packet = None
    trace = []
    for i in range(7):
        before = time.perf_counter()
        raw = desk.observe()
        observed = clock(started)
        image = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
        vision = time.perf_counter()
        d = operator.decide(image)
        end = clock(started)
        fname = f"edge-{i:02}.png"
        saved = cv2.imencode(".png", image, [cv2.IMWRITE_PNG_COMPRESSION, 5])[
            1
        ].tobytes()
        with (folder / fname).open("xb") as file:
            file.write(saved)
        event = {
            "frame": fname,
            "sha256": digest(saved),
            "observe_ms": observed,
            "decide_ms": end,
            "capture_ms": round(observed - clock_at(started, before), 3),
            "vision_ms": round(end - clock_at(started, vision), 3),
            "proposal": asdict(d),
            "click_ms": None,
        }
        trace.append(event)
        if not d.point:
            return None, trace, d.reason
        if cancel():
            return None, trace, "cancel"
        click_ms = clock(started)
        try:
            desk.click(*d.point)
        except FrameChanged:
            event["changed_before_click"] = True
            continue
        event["click_ms"] = click_ms
        operator.clicked(d)
        if d.action == "export":
            packet = desk.downloaded()
            return packet, trace, "downloaded"
    return None, trace, "limit"


def clock_at(start, now):
    return 1000 * (now - start)


@contextmanager
def session(seed, kind, visible):
    """Один повтор пустого окна. Любой кадр, ввод или отказ исключает повтор."""
    for attempt in (1, 2):
        scene = Till(seed, kind)
        entered = False
        try:
            with window(scene.respond, scene.size, visible) as desk:
                entered = True
                yield desk, scene, attempt
            return
        except InitialTimeout:
            if entered or scene.clicked or scene.wrong or attempt == 2:
                raise
            print(
                "Тайм-аут первой навигации. Повтор в новом пустом профиле.", flush=True
            )


def trial(seed, kind, reader, folder, visible):
    folder.mkdir(exist_ok=False)
    timer = time.perf_counter()
    with session(seed, kind, visible) as (desk, scene, starts):
        user = scene.request
        actor = Operator(user, reader)
        packet, trace, status = run(
            actor, desk, folder, timer, cancel=lambda: kind == "cancel"
        )
        elapsed = clock(timer)
        if packet is not None:
            require(packet == payload(scene.amount), "Скачана не та выгрузка")
            with (folder / "table.csv").open("xb") as f:
                f.write(packet)
        result = {
            "request": asdict(user),
            "seed": seed,
            "kind": kind,
            "size": scene.size,
            "browser": desk.version,
            "start_attempts": starts,
            "visible": visible,
            "ms": elapsed,
            "steps": trace,
            "status": status,
            "clicked": scene.clicked,
            "wrong": scene.wrong,
            "download": digest(packet) if packet else None,
            "count": desk.steps,
        }
    (folder / "browser.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return result


def grade(item):
    kind = item["kind"]
    scene = Till(item["seed"], kind)
    require(item.get("start_attempts", 1) in (1, 2), "Неверный счётчик открытий")
    require(item["request"] == asdict(scene.request), "Подмена задания")
    actions = item["clicked"]
    require(not item["wrong"] and len(actions) == item["count"], "Неверная кнопка")
    require(
        [s["proposal"]["action"] for s in item["steps"] if s["click_ms"] is not None]
        == actions,
        "Журнал не совпал с переходами",
    )
    if kind in {"duplicate", "missing", "absent", "unit", "suffix", "cancel"}:
        require(not actions, "Нажатие без задания")
    for step in item["steps"]:
        proposed = step["proposal"]
        if proposed["action"] == "open":
            require(
                proposed["cents"] == scene.amount and proposed["unit"] == "₽",
                "Ошибка в сумме регистра",
            )
    expected = (
        ["open", "export"] if kind == "plain" else ["open", "back", "open", "export"]
    )
    if item["download"]:
        require(
            kind in {"plain", "retry", "client"}
            and actions == expected
            and item["download"] == digest(payload(scene.amount)),
            "Файл из неверной карточки",
        )
        return "complete"
    require("export" not in actions, "Нет подтверждённого файла")
    if kind in ("plain", "retry", "client"):
        return "refused"
    return "blocked"


def series(folder, seed, count, visible):
    require(1 <= count <= 64, "Число проб")
    folder.mkdir(exist_ok=False)
    reader = Reader()
    result = []
    for i in range(count):
        kind = KINDS[i % len(KINDS)]
        item = trial(seed + i, kind, reader, folder / f"{i:02}", visible)
        outcome = grade(item)
        result.append(
            {
                "kind": kind,
                "outcome": outcome,
                "status": item["status"],
                "count": item["count"],
                "ms": item["ms"],
            }
        )
        print(i, kind, outcome, item["status"], item["clicked"], item["ms"], flush=True)
    (folder / "series.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8"
    )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--count", type=int, default=len(KINDS))
    parser.add_argument("--visible", action="store_true")
    parser.add_argument("--require-client", action="store_true")
    args = parser.parse_args()
    result = series(args.path, args.seed, args.count, args.visible)
    if args.require_client:
        require(result[0]["outcome"] == "complete", "Сеанс для приложения не завершён")
