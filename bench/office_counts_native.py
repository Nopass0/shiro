"""Отбор разделов по количеству записей. Изолированные флажки Win32.

Учебный источник используется только для независимой сверки и оценки.
Решатель Inspect получает запрос и снимок. Обратной связи с источником нет.
"""

import argparse
import hashlib
import json
import platform
import random
import time
from dataclasses import asdict
from pathlib import Path

import cv2
import numpy as np

from bench.office_choices_native import MODES, ROOT, check, driver, summary
from integrations.office.choices import Choice
from integrations.office.counts import Guard, Inspect
from integrations.office.digits import Digits

STYLES = (
    ("Tahoma", 18, 738, 47),
    ("Arial", 19, 746, 50),
    ("Calibri", 21, 787, 49),
    ("Segoe UI", 20, 729, 42),
    ("Times New Roman", 22, 843, 48),
    ("Verdana", 18, 740, 40),
)

LABELS = (
    (
        "Заказы",
        "Платежи",
        "Расходы",
        "Поставки",
        "Аванс",
        "Выплаты",
        "Скидки",
        "Возвраты",
        "Услуги",
    ),
    (
        "Рейсы",
        "Заявки",
        "Выезды",
        "Курьеры",
        "Отгрузки",
        "Письма",
        "Посылки",
        "Склады",
        "Доставка",
    ),
    (
        "Наряды",
        "Договоры",
        "Материалы",
        "Бригады",
        "Проверки",
        "Партии",
        "Сметы",
        "Протоколы",
        "Задачи",
    ),
)

MODES_COUNTING = (
    "largest",
    "smallest",
    "equal",
    "inclusive",
    "strict",
    "below",
    "zero",
    "inclusive_low",
    "conflict",
    "missing",
    "tie",
    "modified",
)


def sample(rng, j):
    """Заданные индексы правильных строк существуют только в оценщике."""
    names = list(LABELS[j % len(LABELS)])
    rng.shuffle(names)
    ascending = sorted(rng.sample(range(12, 9600), len(names)))
    rule = MODES_COUNTING[j]
    chosen = []
    if rule == "largest":
        command = "наибольшие 3"
        chosen = names[-3:]
    elif rule == "smallest":
        command = "наименьшие 2"
        chosen = names[:2]
    elif rule == "equal":
        ascending[4] = ascending[3]
        command = f"ровно {ascending[3]}"
        chosen = names[3:5]
    elif rule == "inclusive":
        ascending[6] = ascending[5]
        command = f"не меньше {ascending[5]}"
        chosen = names[5:]
    elif rule == "strict":
        ascending[6] = ascending[5]
        command = f"больше {ascending[5]}"
        chosen = names[7:]
    elif rule == "below":
        command = f"меньше {ascending[4]}"
        chosen = names[:4]
    elif rule == "zero":
        ascending[:2] = [0, 0]
        command = "ровно 0"
        chosen = names[:2]
    elif rule == "inclusive_low":
        ascending[3] = ascending[2]
        command = f"не больше {ascending[2]}"
        chosen = names[:4]
    elif rule == "tie":
        ascending[-3] = ascending[-2]
        command = "наибольшие 2"
    else:
        command = "наибольшие 3"
    source = ascending.copy()
    shown = list(map(str, ascending))
    if rule == "conflict":
        # Изменена строка вне требуемой тройки.
        shown[2] = str(ascending[2] + 1)
    if rule == "modified":
        # Перестановка значений в двух строках, сумма прежняя.
        shown[2], shown[8] = shown[8], shown[2]
    if rule == "missing":
        shown[5] = ""
    order = list(range(len(names)))
    rng.shuffle(order)
    return (
        [(names[i], source[i]) for i in order],
        [shown[i] for i in order],
        f"Итоги шт {command}",
        chosen,
    )


def confirm_current(frame, proposal, model, send, command):
    """Перед вводом сравнить два снимка. Допускается одна перерисовка.

    При изменении кадра не повторяем команду по старой точке. Для новой
    пары независимых снимков повторяем чтение и сравниваем всё решение.
    Изменение даже одной координаты, оценки или метки означает отказ.
    """
    fresh = send("refresh")
    if np.array_equal(frame, fresh):
        return True, frame, None
    start = time.perf_counter()
    second = model.inspect(fresh, command)
    elapsed = round(1000 * (time.perf_counter() - start), 3)
    same = bool(proposal and second == proposal)
    stable = bool(same and np.array_equal(fresh, send("refresh")))
    return (
        stable,
        fresh if stable else frame,
        {
            "old": hashlib.sha256(frame.tobytes()).hexdigest(),
            "new": hashlib.sha256(fresh.tobytes()).hexdigest(),
            "same_proposal": same,
            "stable": stable,
            "read_ms": elapsed,
        },
    )


def run_one(model, send, out, key, profile, n, style, rng):
    source, shown, query, wanted = sample(rng, n)
    names = [s[0] for s in source]
    mode = MODES[(n + profile) % 3]
    seed = rng.randrange(2**31)
    frame = send("start", names=names, counts=shown, mode=mode, style=style, seed=seed)
    guard = Guard(source, query)
    model.clear()
    steps = []
    for j in range(9):
        name = f"{key}-{j}.png"
        start = time.perf_counter()
        proposal = model.inspect(frame, query)
        action = guard.next(proposal)
        elapsed = (time.perf_counter() - start) * 1000
        unchanged = None
        changed = None
        if action.state == "click":
            # Запрос обновления возвращает только свежий кадр своего окна.
            unchanged, frame, changed = confirm_current(
                frame, proposal, model, send, query
            )
            if changed:
                elapsed += changed["read_ms"]
        cv2.imencode(".png", frame)[1].tofile(out / name)
        steps.append(
            {
                **asdict(action),
                "ms": round(elapsed, 3),
                "frame": name,
                "confirmed": unchanged,
                "redraw": changed,
                "proposal": [asdict(p) for p in proposal],
            }
        )
        if action.state != "click" or j == 8 or not unchanged:
            break
        frame = send("click", x=action.x, y=action.y)
    result = send("finish")
    return {
        "case": n,
        "rule": MODES_COUNTING[n],
        "mode": mode,
        "style": style,
        "seed": seed,
        "names": names,
        "source": source,
        "visible": shown,
        "command": query,
        "wanted": wanted,
        "steps": steps,
        **check(wanted, names, mode, steps, result),
    }


def run(args):
    args.out.mkdir(parents=True, exist_ok=False)
    out = args.out.resolve()
    rng = random.Random(args.seed)
    model = Inspect(
        Choice(ROOT / "models"), Digits(ROOT / "models" / "office_digits.npz")
    )
    rows = []
    full = {
        "build": platform.version(),
        "renderer": "Wine" if args.wine_python else "Windows",
        "seed": args.seed,
        "weights": {
            p: hashlib.sha256((ROOT / "models" / p).read_bytes()).hexdigest()
            for p in (
                "window_box.npz",
                "window_caption.onnx",
                "office_digits.npz",
                "office_initial.npz",
            )
        },
        "scenarios": rows,
    }
    with driver(args.wine_python, out) as send:
        for j, style in enumerate(STYLES[: args.profiles]):
            for n in range(len(MODES_COUNTING)):
                row = run_one(model, send, out, f"{j:02}-{n:02}", j, n, style, rng)
                rows.append(row)
                print(
                    style[0],
                    row["rule"],
                    row["mode"],
                    row["steps"][-1]["state"],
                    row["ok"],
                    flush=True,
                )
            full["summary"] = summary(rows)
            full["modes"] = {
                mode: summary([r for r in rows if r["mode"] == mode]) for mode in MODES
            }
            (out / "result.json").write_text(
                json.dumps(full, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
            )
    return full


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--seed", type=int, required=True)
    cli.add_argument("--wine-python", type=Path)
    cli.add_argument("--profiles", type=int, choices=range(1, 7), default=6)
    result = run(cli.parse_args())["summary"]
    print(json.dumps(result, ensure_ascii=False), flush=True)
    if result["wrong"]:
        raise SystemExit("Окно получило лишние нажатия.")


if __name__ == "__main__":
    main()
