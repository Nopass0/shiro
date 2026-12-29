"""Ши́ро выполняет смену в локальном учебном окружении, без входа в аккаунты."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import secrets
import tempfile
import threading
import time
from collections import Counter
from contextlib import contextmanager
from pathlib import Path

from bench.office_web.isolated import viewport
from bench.office_web.loop import FINISH, Trace, parse_action
from bench.office_web.records import DRAFT, safe_directory
from bench.office_web.server import LocalServer
from bench.office_web.session import Session
from bench.office_web.verify import LABELS, check

from .browser import window
from .pipe import Closed
from .pixels import PortableShift

KINDS = {
    "click": "щелчок",
    "type": "ввод",
    "key": "клавиши",
    "scroll": "прокрутка",
    "stop": "остановка",
}
FILES = (
    "models/display.onnx",
    "models/glyph_check.onnx",
    "models/window_caption.onnx",
    "models/sight.npz",
    "models/dots.npz",
    "models/brief.npz",
    "models/office_focus.npz",
    "data/sight_route.json",
)


@contextmanager
def serving(session):
    # На базовом стенде снимки делались со скрытой мигающей кареткой.
    # Скрыв её в статическом CSS, не меняем DOM и не читаем данные страницы.
    with LocalServer(session, 0) as server:
        # В Windows есть Segoe UI. Для тех же метрик, что при обучении в
        # Chromium с Liberation Sans, выбираем совместимый по ширине Arial.
        server.assets["/ui.css"] += (
            b"\n:root{font-family:Arial,sans-serif}"
            b"input,textarea{caret-color:transparent}\n"
        )
        worker = threading.Thread(
            target=server.serve_forever, args=(0.05,), daemon=True
        )
        worker.start()
        try:
            yield server.url
        finally:
            server.shutdown()
            worker.join(timeout=2)


def output_path(directory):
    if directory is None:
        base = os.getenv("LOCALAPPDATA") if os.name == "nt" else tempfile.gettempdir()
        if not base:
            raise Closed("Не найдена локальная папка для результатов.")
        directory = Path(base) / "Shiro" / "OfficePractice"
    folder = Path(directory).absolute()
    if str(folder).startswith(("\\\\", "//")):
        raise Closed("Используй локальный диск для учебной папки.")
    ancestor = folder
    while not ancestor.exists() and ancestor.parent != ancestor:
        ancestor = ancestor.parent
    safe_directory(ancestor)
    folder.mkdir(exist_ok=True, parents=True)
    return safe_directory(folder)


def prepare():
    if not all(Path(x).is_file() for x in FILES):
        raise Closed("Запусти тренировку из корня полностью распакованной сборки.")
    return PortableShift()


def exercise(args, *, gate=None):
    viewport(args.width, args.height)
    if not 0 <= args.seed <= 2**31 - 1 or not 50 <= args.delay <= 2000:
        raise ValueError("Проверь номер задания и задержку от 50 до 2000 мс.")
    agent = prepare()
    folder = output_path(args.out)
    session = Session(
        folder, args.seed, theme=args.theme, layout=args.layout, defer_review=True
    )
    root = session.files.root
    if gate is not None:
        gate.begin(root)
    print(f"Новая учебная папка — {root}", flush=True)
    print("Для остановки нажми Ctrl+C в консоли или закрой учебное окно.", flush=True)
    text = session.case.brief + FINISH
    print(text, flush=True)
    trace = Trace(root / "Кадры" if args.record else None)
    result = {
        "system": platform.system(),
        "seed": args.seed,
        "theme": args.theme,
        "layout": args.layout,
        "width": args.width,
        "height": args.height,
        "visible": args.show,
        "delay_ms": args.delay,
        "rapid": bool(getattr(args, "rapid", False)),
        "capture_ms": [],
        "gate_ms": [],
        "dispatch_ms": [],
        "injected_typo": False,
        "download_verified": False,
        "elapsed_ms": [],
        "ok": False,
        "reason": "limit",
    }
    actions = Counter()
    started = time.monotonic()
    draft = None
    stage = "browser_start"
    client = None
    try:
        with (
            serving(session) as url,
            window(
                url, args.width, args.height, browser=args.browser, show=args.show
            ) as client,
        ):
            result["browser"] = client.version
            result["startup_ms"] = round((time.monotonic() - started) * 1000, 1)
            deadline = started + 240 + args.delay * 0.1
            for n in range(100):
                if time.monotonic() >= deadline:
                    raise Closed("Истекло время смены.")
                start = time.perf_counter_ns()
                stage = "first_paint" if n == 0 else "capture"
                png = client.capture(args.delay / 1000, rapid=result["rapid"])
                result["capture_ms"].append(
                    round((time.perf_counter_ns() - start) / 1e6, 3)
                )
                start = time.perf_counter_ns()
                stage = "perception"
                action = parse_action(
                    agent(png, text if n == 0 else None), args.width, args.height
                )
                result["elapsed_ms"].append(
                    round((time.perf_counter_ns() - start) / 1e6, 3)
                )
                trace.add(png, action)
                kind = action["action"]
                if kind == "stop":
                    result["reason"] = "stop"
                    break
                if kind == "type":
                    detail = action["text"]
                elif kind == "key":
                    detail = (
                        "Выделить число для исправления"
                        if action["key"] == "Control+a"
                        else action["key"]
                    )
                else:
                    detail = agent.last_goal + f"  ({action['x']}, {action['y']})"
                print(f"{n + 1:02d}  {KINDS[kind]}  {detail}", flush=True)
                if (
                    args.typo
                    and not result["injected_typo"]
                    and kind == "type"
                    and action["text"].isdecimal()
                ):
                    value = action["text"]
                    action = {
                        **action,
                        "text": value[:-1] + str((int(value[-1]) + 1) % 10),
                    }
                    result["injected_typo"] = True
                    print(
                        f"Стенд подменяет сумму {value} на {action['text']}.",
                        flush=True,
                    )
                start = time.perf_counter_ns()
                stage = "permission"
                if gate is not None:
                    gate.propose(n + 1, action, png)
                result["gate_ms"].append(
                    round((time.perf_counter_ns() - start) / 1e6, 3)
                )
                start = time.perf_counter_ns()
                stage = "input"
                client.dispatch(action)
                result["dispatch_ms"].append(
                    round((time.perf_counter_ns() - start) / 1e6, 3)
                )
                actions[kind] += 1
            result["requests"] = client.requests
            result["local_requests"] = dict(client.local_requests)
            result["repeat_captures"] = client.repeats
            stage = "download"
            draft = client.downloaded()
    except (KeyboardInterrupt, Closed, OSError, ValueError) as error:
        result["reason"] = "interrupted"
        result["failure"] = (
            str(error) if isinstance(error, Closed) else type(error).__name__
        )
        result["failure_stage"] = stage
        if client is not None:
            result["load_events"] = dict(client.loads)
            result["requests_before_stop"] = client.requests
    # Сравнение выполняется один раз, после закрытия браузера и сервера.
    verified = check(session)
    reviewed = session.events[-1:] == ["review"]
    if draft is not None and session.body and draft == session.files.read("out", DRAFT):
        result["download_verified"] = True
        result["download_sha256"] = hashlib.sha256(draft).hexdigest()
        with (root / "Загруженный черновик.eml").open("xb") as stream:
            stream.write(draft)
    result.update(
        checks=verified["checks"],
        reviewed=reviewed,
        actions=dict(actions),
        events=session.events,
        frames_saved=trace.frames,
        trace_truncated=trace.truncated,
        policy_stop=agent.reason,
        observed=dict(agent.observed),
        wall_ms=round((time.monotonic() - started) * 1000, 1),
    )
    result["ok"] = bool(
        result["reason"] == "stop"
        and reviewed
        and verified["ok"]
        and result["download_verified"]
        and (
            not args.typo
            or (result["injected_typo"] and agent.observed["correction"] == 1)
        )
    )
    with (root / "Проверка.json").open("x", encoding="utf8") as report:
        json.dump(result, report, ensure_ascii=False, indent=2)
        report.write("\n")
    print()
    for key, passed in result["checks"].items():
        print("  +" if passed else "  −", LABELS[key])
    if result["ok"]:
        print("Смена завершена. Скачанный черновик совпал с локальным. Отправки нет.")
    else:
        print("Смена не завершена.", result.get("failure") or result["policy_stop"])
    print(f"Результаты — {root}")
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--browser", choices=("edge", "chrome", "auto"), default="auto")
    p.add_argument("--seed", type=int, default=secrets.randbelow(2**31))
    p.add_argument("--width", type=int, default=1280)
    p.add_argument("--height", type=int, default=800)
    p.add_argument("--theme", choices=("lagoon", "indigo"), default="lagoon")
    p.add_argument("--layout", choices=("left", "right"), default="left")
    p.add_argument(
        "--delay", type=int, default=100, help="Пауза между кадрами в миллисекундах."
    )
    p.add_argument(
        "--rapid", action="store_true", help="Быстрый захват PNG как в клиенте."
    )
    p.add_argument(
        "--show", action="store_true", help="Показать окно учебного браузера."
    )
    p.add_argument(
        "--typo", action="store_true", help="Подменить последнюю цифру при вводе суммы."
    )
    p.add_argument(
        "--record", action="store_true", help="Сохранить кадры и команды для разбора."
    )
    p.add_argument("--out", type=Path, help="Родительский каталог учебных папок.")
    p.add_argument(
        "--check",
        action="store_true",
        help="Проверить модели локально, не открывая браузер.",
    )
    args = p.parse_args()
    try:
        if args.check:
            prepare()
            print("Модели офисной смены загружены.")
            return 0
        return int(not exercise(args)["ok"])
    except (OSError, Closed, ValueError) as error:
        print(f"Не удалось начать смену. {error}")
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
