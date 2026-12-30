"""Снимки двух отдельных окон LibreOffice на Windows. Только учебные вложения."""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import platform
import random
import tempfile
import time
from pathlib import Path

import cv2

from integrations.office.pair_win import KINDS, Session, validate
from integrations.office.statement import compose
from integrations.office.totals import inspect

from .office_calc_msi import DIGEST

TITLES = (
    "Прокат",
    "Печать бирок",
    "Гравировка",
    "Тара",
    "Покрытие",
    "Пусконаладка",
    "Месячный абонемент",
    "Утилизация",
    "Складские сборы",
    "Витрины",
    "Залог",
    "Обработка дерева",
    "Пропуска",
    "Чистка фильтров",
    "Затраты на связь",
    "Доставка тары",
    "Упаковка",
    "Переезд",
    "Фотопечать",
    "Сбор за проезд",
    "Обработка швов",
    "Новые этикетки",
    "Печать инструкций",
    "Примерка",
    "Техническая вода",
    "Замена шин",
    "Пряжа",
    "Расходы на кофе",
)


def checked(ok):
    if not ok:
        raise ValueError("Не удалось подтвердить учебную пару")


def printable(n):
    negative = "-" if n < 0 else ""
    u, v = divmod(abs(n), 100)
    return f"{negative}{u},{v:02d}"


EXTRA = (
    "Ламинация",
    "Стойки регистрации",
    "Хранение сырья",
    "Монтаж полок",
    "Спортивный инвентарь",
    "Поставка угля",
    "Обработка чехлов",
    "Фильтры грубой очистки",
    "Тестирование устройств",
    "Пакеты для обжарки",
    "Сортировка ягод",
    "Подарочные наборы",
    "Ночная доставка",
    "Аренда экрана",
    "Техника для выставки",
    "Страховые взносы",
    "Замена аккумуляторов",
    "Развозка материалов",
    "Проездные",
    "Уход за растениями",
    "Печатные карты",
    "Покраска стоек",
    "Прокладка кабеля",
    "Сверление",
    "Сушка",
    "Заправка картриджей",
)


def generated(seed, count, *, transfer=False, missing=False):
    """Первый столбец и значения строк в письмо не попадают."""
    rng = random.Random(seed)
    chosen = [name + ", ₽" for name in rng.sample(EXTRA if transfer else TITLES, count)]
    original = rng.randint(6, 17)
    columns = []
    for i in range(count):
        n = rng.choice(
            [
                rng.randint(100, 994),
                rng.randint(10513, 98606),
                rng.randint(102000, 2345007),
            ]
        )
        if (i + seed) % 7 == 0:
            n = -n
        correction = rng.choice([1, -1, 0, -38, 46, -167, 391, 1550, -7894])
        if transfer:
            n = rng.choice((n, 0, rng.randint(-1501341, 1549038), rng.randint(0, 99)))
            correction = rng.choice((1, -1, 0, rng.randint(-19723, 24473), n))
        prior = n - correction
        if missing and i == 0:
            prior = None
        numbers = [rng.randint(-1856, 30494) for _ in range(original - 1)]
        columns.append([*numbers, n - sum(numbers), prior])
    rows = [";".join(["Подразделение", *chosen])]
    for j in range(original + 1):
        title = f"Учебная группа {j + 1}" if j < original else "Итого"
        rows.append(
            ";".join(
                [
                    title,
                    *(
                        printable(values[j]) if values[j] is not None else ""
                        for values in columns
                    ),
                ]
            )
        )
    raw = ("\r\n".join(rows) + "\r\n").encode("utf8")
    answer = inspect(
        {
            "kind": "csv",
            "sheet": 0,
            "encoding": "auto",
            "separator": ";",
            "data": base64.b64encode(raw).decode("ascii"),
            "selected": list(range(1, count + 1)),
            "audit": True,
        }
    )
    letter = compose(
        {
            "book": answer["output"],
            "audit": answer["audit"],
            "count": original,
            "different": False,
        }
    )
    packet = {"summary": answer["audit"], "report": letter["body"]}
    att, _ = validate(packet)
    truth = []
    for name, col in zip(chosen, columns, strict=True):
        old, now = col[-1], sum(col[:-1])
        truth.append([name, old, now, now - old if old is not None else None])
    expected = [
        [
            title,
            *(
                printable(n).replace("-", "−") if n is not None else "—"
                for n in amounts
            ),
        ]
        for title, *amounts in truth
    ]
    actual = [[t, *(n.replace(" ", "") for n in vals)] for t, *vals in att["rows"]]
    checked(actual == expected and att["count"] == original)
    return packet, truth


def digest(data):
    return hashlib.sha256(data).hexdigest()


def capture(seed, n, out, *, transfer=False):
    checked(
        os.name == "nt"
        and os.getenv("GITHUB_ACTIONS") == "true"
        and os.getenv("RUNNER_OS") == "Windows"
    )
    root = Path(os.environ["RUNNER_TEMP"]).resolve(strict=True)
    program = Path(os.environ["CALC_PROGRAM"]).resolve(strict=True)
    checked(program == root / "shiro-libreoffice" / "unpacked" / "office" / "program")
    checked(10000 <= seed <= 990000000 and 1 <= n <= 64)
    out.mkdir(parents=True, exist_ok=False)
    results = []
    report = {
        "seed": seed,
        "n": n,
        "transfer": transfer,
        "platform": platform.platform(),
        "msi": DIGEST,
        "scope": "Временные процессы Calc и Writer под Windows. Значения и файлы созданы программно. Ввода в другие окна нет.",
        "cases": results,
    }
    for k in range(n):
        count = (2, 3, 4, 5, 3, 2)[k % 6]
        zoom = (115, 100, 120, 105, 110, 120)[k % 6]
        if transfer:
            zoom = (104, 118, 116, 107, 112, 123)[k % 6]
        packet, truth = generated(
            seed + k, count, transfer=transfer, missing=transfer and k % 5 == 0
        )
        payloads = validate(packet)[1]
        case = {"i": k, "zoom": zoom, "truth": truth, "windows": []}
        results.append(case)
        with tempfile.TemporaryDirectory(dir=root, prefix="shiro-windows-") as private:
            task = Session(packet, Path(private), program)
            if transfer:
                start = time.perf_counter()
                seen = {}

                def update(kind, image, n, ready, seen=seen):
                    seen[kind] = image, n

                try:
                    frames = task.pair(zoom, observe=update)
                    case["ok"] = True
                except (ValueError, RuntimeError, OSError) as error:
                    frames = seen
                    case.update(
                        ok=False,
                        error=type(error).__name__,
                        win=getattr(error, "winerror", None),
                    )
                    if type(error).__name__ == "Failure":
                        case["stage"] = str(error)
                case["ms"] = round(1000 * (time.perf_counter() - start))
                for kind in KINDS:
                    entry = {
                        "kind": kind,
                        "ok": case["ok"],
                        "input": digest(payloads[kind]),
                    }
                    if kind in frames:
                        last, count = frames[kind]
                        buf = cv2.imencode(".png", last)[1].tobytes()
                        path = out / f"{k:03}-{kind}.png"
                        path.write_bytes(buf)
                        entry.update(frame=digest(buf), file=path.name, count=count)
                    case["windows"].append(entry)
                print(
                    k,
                    "pair",
                    case.get("stage", case.get("error", "ok")),
                    case["ms"],
                    flush=True,
                )
                (out / "source.json").write_text(
                    json.dumps(report, ensure_ascii=False, indent=2), encoding="utf8"
                )
                if k and not all(c["ok"] for c in results):
                    break
                continue
            for kind in KINDS:
                last = None

                def observe(image, num, _ready):
                    nonlocal last
                    last = image

                entry = {"kind": kind, "input": digest(payloads[kind])}
                case["windows"].append(entry)
                t0 = time.perf_counter()
                try:
                    pixels, reads = task.capture(
                        kind, zoom=zoom, observe=observe, timeout=30.0
                    )
                    entry.update(count=reads, ok=True)
                    last = pixels
                except (ValueError, RuntimeError, OSError) as error:
                    entry.update(
                        ok=False,
                        error=type(error).__name__,
                        win=getattr(error, "winerror", None),
                    )
                    if type(error).__name__ == "Failure":
                        entry["stage"] = str(error)
                entry["ms"] = round(1000 * (time.perf_counter() - t0))
                if last is not None:
                    buf = cv2.imencode(".png", last)[1].tobytes()
                    path = out / f"{k:03}-{kind}.png"
                    path.write_bytes(buf)
                    entry.update(frame=digest(buf), file=path.name)
                print(
                    k,
                    kind,
                    entry.get("stage", entry.get("error", "ok")),
                    entry.get("win"),
                    entry["ms"],
                    flush=True,
                )
                (out / "source.json").write_text(
                    json.dumps(report, ensure_ascii=False, indent=2), encoding="utf8"
                )
        if k and not all(w["ok"] for c in results for w in c["windows"]):
            break
    checked(len(results) == n and all(w["ok"] for c in results for w in c["windows"]))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--seed", type=int, required=True)
    cli.add_argument("--count", type=int, required=True)
    cli.add_argument("--transfer", action="store_true")
    opts = cli.parse_args()
    capture(opts.seed, opts.count, Path("staging/calc/apps"), transfer=opts.transfer)
