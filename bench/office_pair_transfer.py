"""Связный локальный сеанс с двумя копиями и проверкой окна внешней программы.

Все документы созданы после выбора seed, хранение в отдельной пустой папке.
Код не работает с почтовым ящиком и не отправляет письмо.
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import random
import subprocess
import tempfile
import time
from decimal import Decimal as D
from pathlib import Path

from integrations.office.matching import MISSING

from . import office_outbox as document
from . import office_subset_workflow as route
from .office_columns import manifest
from .office_match_verify import SHA, WEIGHTS, request
from .office_outbox import digest, read, require

MARKER = b"shiro-office-transfer-01"
FOLDER = "office-transfer"
LEFT = ["Доход чистый ₽", "Номер заказа", "Расходы старые ₽"]
RIGHT = ["Расходы новые ₽", "Код заказа", "Доход валовый ₽"]
CHOSEN = (RIGHT[0], RIGHT[2])
SPEC = (
    (
        23,
        132781,
        "focused",
        "Сравни валовый доход и чистый доход. В письмо разницы больше ста рублей.",
        route.LABEL,
        "income",
    ),
    (
        24,
        432588,
        "focused",
        "Сравни новые расходы и старые расходы, в письмо разницы больше ста рублей.",
        route.LABEL,
        "cost",
    ),
    (
        25,
        432585,
        "neutral",
        "Проверь расходы новые и доход валовый.",
        "Сверь расходы новые и доход валовый",
        "column",
    ),
)


def prompt(spec, raw):
    idx = spec[0]
    if idx == 25:
        return manifest(spec, raw)
    ref = route.prompt(spec, raw)
    ref["expected"].update(fields={23: [0, 2], 24: [2, 0]}[idx], forms=True)
    return ref


def example(seed):
    rng = random.Random(seed)
    keys = rng.sample(range(1000, 9999), 16)
    income_delta = [10000, -10000, 2973, -2973, 1, -1] + [0] * 10
    cost_delta = [10001, -10001, 10000, -10000, 1, -1] + [0] * 10
    rng.shuffle(income_delta)
    rng.shuffle(cost_delta)
    target = [rng.randint(74000, 93500), rng.randint(40010, 66040)]
    left = [LEFT]
    right = []
    for i, (key, di, dc) in enumerate(zip(keys, income_delta, cost_delta, strict=True)):
        inc, cost = (
            (rng.randint(-1150, 7800), rng.randint(-875, 6900)) if i < 15 else target
        )
        # Две пары начисления/возврата. Их общая сумма нулевая. Даже при
        # крайних случайных числах смешение доходов с расходами пересекает
        # порог минимум в четырёх строках (33000 − 8950 − 10001 > 10000).
        if i < 4:
            inc += 33000 if i % 2 == 0 else -33000
        code = f"К-{key:04}"
        left.append([document.amount(inc), code, document.amount(cost)])
        right.append([D(cost + dc) / 100, code, D(inc + di) / 100])
        target = [target[0] - inc, target[1] - cost]
    rng.shuffle(right)
    src = "".join(";".join(row) + "\r\n" for row in left).encode()
    return src, [RIGHT, *right]


def with_footer(seed):
    raw, book = example(seed)
    totals = [sum(r[i] for r in book[1:]) for i in (0, 2)]
    # Первую разницу замечаем, но пока оставляем сверку. При второй
    # открываем эту же книгу и проверяем оба расхождения по итогам.
    book.append([totals[0] - D("0.51"), "Итого", totals[1] + D("0.32")])
    return raw, book


def summary(seed, change=0):
    """Сторонний расчёт. Для воспроизведения сводки переносим ключ влево."""
    _, rows = with_footer(seed)
    rows[1][2] += D(change) / 100
    items = [[RIGHT[1], RIGHT[0], RIGHT[2]]]
    for a, code, b in rows[1:]:
        items.append(
            [code, document.amount(int(a * 100)), document.amount(int(b * 100))]
        )
    return "".join(";".join(row) + "\r\n" for row in items).encode()


def roundtrip(raw, program):
    """Запускаем только для байтов собственного генератора в новом профиле."""
    if os.name == "nt":
        root = Path(os.environ["RUNNER_TEMP"]).resolve(strict=True)
        require(
            os.getenv("RUNNER_OS") == "Windows"
            and os.getenv("GITHUB_ACTIONS") == "true"
            and program.resolve(strict=True)
            == root / "shiro-libreoffice" / "unpacked" / "office" / "program",
            "Неизвестная установка LibreOffice",
        )
    exe = program / ("soffice.com" if os.name == "nt" else "soffice")
    with tempfile.TemporaryDirectory(prefix="office-transfer-") as directory:
        base = Path(directory).resolve(strict=True)
        original = base / "input.xlsx"
        original.write_bytes(raw)
        export = base / "export"
        export.mkdir()
        command = [
            str(exe.resolve(strict=True)),
            "-env:UserInstallation=" + (base / "profile").as_uri(),
            "--headless",
            "--nologo",
            "--nodefault",
            "--norestore",
            "--nofirststartwizard",
            "--convert-to",
            "xlsx:Calc MS Excel 2007 XML",
            "--outdir",
            str(export),
            str(original),
        ]
        if os.name == "nt":
            from integrations.office.pair_win import Platform

            for name in ("Roaming", "Local"):
                (base / name).mkdir()
            api = Platform()
            with api.task(command, program, base) as job:
                until = time.monotonic() + 120
                while api.members(job):
                    require(time.monotonic() < until, "Истекло время экспорта Calc")
                    time.sleep(0.06)
        else:
            import signal

            with subprocess.Popen(
                command,
                cwd=base,
                start_new_session=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            ) as process:
                try:
                    require(process.wait(timeout=180) == 0, "Ошибка экспорта Calc")
                except BaseException:
                    if process.poll() is None:
                        os.killpg(process.pid, signal.SIGKILL)
                    raise
        require(read(original) == raw, "Преобразователь изменил исходник")
        return read(export / original.name)


def sources(folder, seed, program):
    require(
        folder.name == FOLDER and type(seed) is int and 1_000_000 <= seed < 990_000_000,
        "Новая папка и целое начальное значение",
    )
    route.prepare(
        folder,
        seed,
        table=with_footer,
        marker=MARKER,
        convert=lambda raw: roundtrip(raw, program),
    )
    info = json.loads(read(folder / "source.json", 1024))
    require(
        info["converted_from"] != info["files"][route.SECOND],
        "Книга не прошла через Calc",
    )
    (folder / document.BAD).write_bytes(document.invalid(seed, summary, CHOSEN))
    return check_sources(folder)


def check_sources(folder):
    seed = route.source_check(folder, table=with_footer, marker=MARKER)
    require(
        read(folder / document.BAD) == document.invalid(seed, summary, CHOSEN),
        "Подмена испытания",
    )
    data = request(*[read(folder / name) for name in route.INPUTS])
    require(
        digest(WEIGHTS.read_bytes()) == SHA
        and not data["ok"]
        and data["error"] == MISSING,
        "Автоматический выбор до уточнения неоднозначен",
    )
    return seed


def prelude():
    return [
        "view.overview",
        "click.Сравнить два файла",
        "view.open",
        "view.first",
        "view.second",
        "click.Подобрать по данным",
        "view.ambiguous",
        "view.listed",
        "click.Сказать условие",
        "view.armed",
        "view.income",
        "click.Выбрать показатели",
        "view.approved_income",
        "click.Сравнить строки",
        "view.none",
        "click.Проверить итог второй выгрузки",
        "view.decline",
        "click.Оставить сравнение",
        "view.returned",
        "click.Очистить",
        "view.cleared",
        "view.listed",
        "click.Сказать условие",
        "view.armed",
        "view.cost",
        "click.Выбрать показатели",
        "view.approved_cost",
        "click.Сравнить строки",
        "view.compared",
        "click.Сохранить сопоставление",
        "view.match",
        "click.Сохранить черновик EML",
        "view.letter",
        "click.Проверить итог второй выгрузки",
        "view.reason",
        "click.Открыть копию для проверки",
        "view.again",
        "view.listed",
        "click.Назвать столбцы",
        "view.armed",
        "view.column",
        "click.Выбрать по окну",
        "view.selection",
    ]


def audit_voice(folder, events):
    from .office_request_stream import delivery

    result = {}
    points = [
        i
        for i, step in enumerate(events)
        if step["kind"] == "frame" and step["detail"]["stage"] == "armed"
    ]
    for n, (spec, pos) in enumerate(zip(SPEC, points, strict=True)):
        index, *_, name = spec
        ref = prompt(spec, read(folder / f"spoken-{index}.wav", 160000))
        require(
            ref == json.loads(read(folder / f"spoken-{index}.json", 2048)),
            "Изменился эталон синтеза",
        )
        trace = json.loads(read(folder / f"{name}.json", 64 << 10))
        stats = delivery(trace, ref)
        begin = trace["stream_start_ms"]
        require(
            trace["goal_matches"]
            and stats["voiced_segments"] == 1
            and trace["worker_reused"] == (n > 0)
            and trace["proposal"] == ref["expected"]
            and not trace["question"]
            and events[pos]["ms"] <= begin
            and begin + trace["proposal_ms"] <= events[pos + 1]["ms"]
            and events[pos + 1]["detail"]["stage"] == name,
            "Пропуск голоса или ложное подтверждение",
        )
        result[name] = {
            "source": ref["text"],
            "decision": trace["proposal"],
            "start_ms": begin,
            **stats,
        }
    return result


def visible_selection(folder, events):
    """Второй проход OCR по сохранённым кадрам. Координаты извлекаются заново."""
    import cv2
    import numpy as np

    from shira.window_address import WindowAddress

    points = {"scan": [], "selection": []}
    scanner = WindowAddress("models")
    for event in events:
        detail = event["detail"]
        if event["kind"] != "frame" or detail["stage"] not in points:
            continue
        if detail["stage"] == "scan" and points["scan"]:
            continue
        frame = read(folder / detail["file"], 2 << 20)
        image = cv2.imdecode(np.frombuffer(frame, np.uint8), cv2.IMREAD_COLOR)
        scanner.clear()
        observed = scanner.scan(image)
        target = detail["stage"] == "selection"
        for name in CHOSEN:
            hits = [h for h in observed if h.text.casefold() == name.casefold()]
            require(
                len(hits) == 1 and hits[0].checked is target,
                "Флажок не подтверждён по снимку",
            )
            points[detail["stage"]].append(
                {"label": name, "xy": list(hits[0].point), "checked": target}
            )
    require(all(len(p) == 2 for p in points.values()), "Не хватает снимков выбора")
    return points


def verify(folder, *, windows=False, browser=False):
    seed = check_sources(folder)
    _, rows = with_footer(seed)
    pair = route.products(
        folder, seed, table=example, right_prior=rows[-1][0], tamper_file=document.BAD
    )
    source = summary(seed)
    files = document.proof_files(
        folder / document.RESULT,
        source,
        read(folder / route.SECOND),
        CHOSEN,
        *document.totals(source, CHOSEN),
        layout=[1, 0, 2],
    )
    report = document.trace(
        folder, seed, files, windows or browser, "transfer", windows
    )
    record = json.loads(read(folder / "route.json", 128 << 10))
    events = record["events"]
    require(
        record["captures"] == report["ocr"] >= 2
        and record["width"] == 892
        and record["height"] == 832
        and [e["detail"] for e in events if e["kind"] == "drop"]
        == [*route.INPUTS, "fixture", "fixture"]
        and events[-1]["kind"] == "complete"
        and not list(folder.glob("Отменено*"))
        and set(folder.rglob("*.eml"))
        == {
            folder / document.BAD,
            folder / document.RESULT / document.DRAFT,
            folder / route.OUT / route.MESSAGE,
        },
        "Несоответствие последовательности или лишний файл",
    )
    if windows:
        require(
            report["transport"].startswith("Win32 ")
            and record["print_window"] + record["wm_printclient"] == report["frames"]
            and "native" in report,
            "Ожидаются все снимки живого клиентского окна и внешних приложений",
        )
    if report["browser"]:
        from integrations.office.pair_pixels import cents
        from integrations.office.proof import inspect

        png = read(folder / "browser.png", 4 << 20)
        seen, _ = inspect(base64.b64encode(png).decode("ascii"))
        expected = [
            [{"kind": "amount", "cents": cents(value)} for value in row[1:]]
            for row in files["totals"]
        ]
        require(
            seen == expected, "Цифры на втором снимке браузера расходятся с расчётом"
        )
        report["browser_recheck"] = {"cells": 6, "image": digest(png)}
    return {
        **report,
        "pair": pair,
        "speech": audit_voice(folder, events),
        "visible": visible_selection(folder, events),
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    action = cli.add_mutually_exclusive_group(required=True)
    action.add_argument("--prepare", type=int)
    action.add_argument("--verify", action="store_true")
    cli.add_argument("folder", type=Path)
    cli.add_argument("--base", type=Path, default=Path(".local/models"))
    cli.add_argument("--program", type=Path)
    cli.add_argument("--windows", action="store_true")
    cli.add_argument("--browser", action="store_true")
    args = cli.parse_args()
    if args.verify:
        report = verify(args.folder, windows=args.windows, browser=args.browser)
        with (args.folder / "checked.json").open("x", encoding="utf8") as f:
            json.dump(report, f, ensure_ascii=False, indent=2)
        print(
            {name: report[name] for name in ("seed", "ms", "frames", "clicks", "ocr")}
        )
    else:
        require(args.program is not None, "Нужен проверенный LibreOffice")
        sources(args.folder, args.prepare, args.program)
        route.synthesize(args.folder, args.base, specs=SPEC, reference=prompt)
