"""Две связанные проверки своих учебных таблиц. Звук cl15 создаётся локально."""

from __future__ import annotations

import argparse
import io
import itertools
import json
import random
import wave
from decimal import Decimal as D
from email import policy
from email.parser import BytesParser
from pathlib import Path

from PIL import Image

from shira.deskwork.office import read_book

from .office_columns import manifest
from .office_outbox import digest, read, require
from .office_pair_verify import BOOK, HEAD, MESSAGE, OUT, STATES, audit_raw
from .office_request_stream import delivery

FIRST = "Начисления.csv"
SECOND = "Возвраты.xlsx"
INPUTS = (FIRST, SECOND)
SOURCE = b"shiro-office-condition-01"
LABEL = "Модуль разницы больше 100,00 ₽"
SPEC = (
    (
        17,
        509238,
        "focused",
        "Сравни две таблицы. В письмо только дубли.",
        "Повторяющиеся ключи",
        "duplicate",
    ),
    (
        18,
        418040,
        "neutral",
        "В черновик только разницы свыше ста рублей.",
        LABEL,
        "amount",
    ),
)
CHOICE = [[1, 2], [1, 0]]
TAG = "Идентификаторы в письмо не включать"


def example(seed):
    rng = random.Random(seed)
    ids = rng.sample(range(1000, 9999), 16)
    delta = [10001, -10001, 10000, -10000, 1, -1] + [0] * 10
    rng.shuffle(delta)
    a = [["Сектор", "Талон", "Начислено ₽"]]
    b = [["После сверки, ₽", "Метка", "Окно"]]
    for i, (code, gap) in enumerate(zip(ids, delta, strict=True)):
        before = rng.randint(10501, 588000) * (-1 if i % 5 == 0 else 1)
        name = f"К-{code:04}"
        a.append(
            [f"Зона {i % 3}", name, format(D(before) / 100, ".2f").replace(".", ",")]
        )
        b.append([D(before + gap) / 100, name, f"Отдел {i % 4}"])
    rows = b[1:]
    rng.shuffle(rows)
    return "".join(";".join(row) + "\r\n" for row in a).encode(), [b[0], *rows]


def prepare(folder, seed, *, table=example, marker=SOURCE, convert=None):
    from openpyxl import Workbook
    from openpyxl.styles import Font

    folder.mkdir(parents=True, exist_ok=False)
    (folder / "fixture").write_bytes(marker)
    a, b = table(seed)
    (folder / FIRST).write_bytes(a)
    wb = Workbook()
    wb.properties.creator = "Shiro"
    wb.properties.description = TAG
    ws = wb.active
    ws.title = "Возвраты"
    for row in b:
        ws.append(row)
    for c in ws[1]:
        c.font = Font(name="Arial", bold=True)
    for cells in ws.iter_rows(min_row=2, max_col=1):
        cells[0].number_format = "#,##0.00"
    ws.freeze_panes = "A2"
    original = io.BytesIO()
    wb.save(original)
    source = original.getvalue()
    with (folder / SECOND).open("xb") as target:
        target.write(convert(source) if convert else source)
    info = {
        "seed": seed,
        "files": {name: digest((folder / name).read_bytes()) for name in INPUTS},
    }
    if convert:
        info["converted_from"] = digest(source)
    (folder / "source.json").write_text(
        json.dumps(info, ensure_ascii=False, indent=2) + "\n", encoding="utf8"
    )


def prompt(spec, payload):
    ref = manifest(spec, payload)
    ref["expected"]["draft"] = True
    return ref


def synthesize(folder, base, *, specs=SPEC, reference=prompt):
    from .office_repair_data import synthesizer

    voice = synthesizer("cl15", base, None)
    for spec in specs:
        index, number, mode, text, *_ = spec
        raw = voice({"seed": number, "mode": mode, "text": text})
        audio = io.BytesIO()
        with wave.open(audio, "wb") as wav:
            wav.setparams((1, 2, 16000, 0, "NONE", "NONE"))
            wav.writeframes(raw.tobytes())
        payload = audio.getvalue()
        ref = reference(spec, payload)
        with (folder / ref["wav"]).open("xb") as wav:
            wav.write(payload)
        with (folder / f"spoken-{index}.json").open("x", encoding="utf8") as out:
            json.dump(ref, out, ensure_ascii=False, indent=2)


def source_check(folder, *, table=example, marker=SOURCE):
    require(read(folder / "fixture", 100) == marker, "Источник данных")
    info = json.loads(read(folder / "source.json", 1024))
    seed = info["seed"]
    require(
        type(seed) is int and 1_000_000 <= seed < 990_000_000,
        "Неправильное значение seed",
    )
    a, b = table(seed)
    src, book = (read(folder / name, 1 << 20) for name in INPUTS)
    require(
        a == src
        and digest(a) == info["files"][FIRST]
        and digest(book) == info["files"][SECOND],
        "Подмена исходных файлов",
    )
    from openpyxl import load_workbook

    wb = load_workbook(io.BytesIO(book), read_only=True, data_only=True)
    entries = [list(row) for row in wb.active.values]
    for row in entries[1:]:
        for idx, cell in enumerate(row):
            if isinstance(cell, (float, int)):
                row[idx] = D(str(cell))
    require(
        wb.sheetnames == ["Возвраты"]
        and wb.properties.description == TAG
        and b == entries,
        "Изменено содержимое книги",
    )
    return seed


def products(folder, seed, *, table=example, right_prior=None, tamper_file=None):
    from collections import Counter

    from shira.deskwork.office import workbook

    root = folder / OUT
    require(
        {f.name for f in folder.glob("*.eml")}
        == ({tamper_file} if tamper_file else set())
        and {f.name for f in root.iterdir()} == {BOOK, MESSAGE},
        "Письмо или таблица вне разрешённой папки",
    )
    source, other = table(seed)
    original = [s.split(";") for s in source.decode().splitlines()[1:]]
    reference = {key: (i, value) for i, (value, key, _) in enumerate(other[1:], 2)}
    truth = []
    for i, (_, key, raw) in enumerate(original, 2):
        j, y = reference[key]
        x = D(raw.replace(",", "."))
        truth.append([key, STATES[int(y != x)], i, j, x, y, y - x])
    x_total = sum(row[4] for row in truth)
    y_total = sum(row[5] for row in truth)
    over = [row for row in truth if abs(row[-1]) > 100]
    require(
        x_total == y_total
        and sorted(row[-1] for row in over) == [D("-100.01"), D("100.01")],
        "Проверка должна различать порог и превышение на копейку",
    )
    raw = read(root / BOOK, 2 << 20)
    audit_raw(raw)
    sheets = read_book(raw)
    require(list(sheets) == ["Итоги", "Отбор", "Сверка"], "Изменились страницы книги")
    for key, rows in [("Отбор", over), ("Сверка", truth)]:
        page = sheets[key]
        require(
            page[0] == HEAD
            and Counter(map(tuple, page[1:])) == Counter(map(tuple, rows)),
            f"Ошибка листа {key}",
        )
    totals = {r[0]: r[1] for r in sheets["Итоги"][1:]}
    require(
        totals
        == {
            "Единица": "₽",
            "Строк в первой": 16,
            "Строк во второй": 16,
            **dict(zip(STATES, [10, 6, 0, 0, 0, 0, 0], strict=True)),
            "Первая по строкам": x_total,
            "Вторая по строкам": y_total,
            "Вторая минус первая": 0,
            "Первая по прежнему итогу": None,
            "Вторая по прежнему итогу": right_prior,
            "Отклонение первой": None,
            "Отклонение второй": None if right_prior is None else y_total - right_prior,
            "Отбор": LABEL,
            "Подходит строк": 2,
        },
        "Итоги или отбор не совпадают",
    )
    eml = read(root / MESSAGE, 2 << 20)
    letter = BytesParser(policy=policy.default).parsebytes(eml)
    require(
        not letter.defects
        and len(letter) == 4
        and {s.lower() for s in letter}
        == {"x-unsent", "subject", "mime-version", "content-type"}
        and letter["X-Unsent"] == "1"
        and letter["Subject"] == "Просьба проверить отобранные записи",
        "Лишние заголовки в файле письма",
    )
    parts = list(letter.iter_parts())
    require(
        len(parts) == 2
        and parts[0].get_content_type() == "text/plain"
        and parts[1].get_filename() == "Сверка.xlsx",
        "Лишнее вложение или неожиданный формат",
    )
    expected = (
        "Здравствуйте!\n\nПрошу сверить записи из двух выгрузок. Условие отбора — "
        + LABEL
        + ".\nРазницы по условию — 2.\n\nВо вложении указано только количество. Исходные строки остаются у меня."
    )
    require(
        parts[0].get_content().replace("\r\n", "\n") == expected,
        "Изменился текст письма",
    )
    audit = parts[1].get_payload(decode=True)
    minimal = {
        "Сверка": [["Что проверить", "Число записей"], ["Разницы по условию", 2]]
    }
    require(
        read_book(audit) == minimal
        and audit_raw(audit) == audit_raw(workbook(minimal)),
        "Письмо содержит исходные строки или лишние свойства",
    )
    return {
        "book": digest(raw),
        "draft": digest(eml),
        "attachment": digest(audit),
        "recipients": 0,
        "all_rows": len(truth),
        "unmatched": 6,
        "selected": len(over),
        "equal_totals": True,
        "total": f"{x_total:.2f}",
        "delta": [f"{row[-1]:.2f}" for row in over],
    }


def evidence(folder, windows, *, specs=SPEC, reference=prompt, named=False):
    proof = json.loads(read(folder / "route.json", 128 << 10))
    rows = proof["events"]
    require(
        proof["width"] == 892
        and proof["height"] == 832
        and proof["captures"] == 0
        and all(a["ms"] <= b["ms"] for a, b in itertools.pairwise(rows)),
        "Неправильный размер окна или ход испытания",
    )
    require(
        all(
            row["kind"] in {"drop", "driver", "frame", "scroll", "checked"}
            for row in rows
        ),
        "Посторонние события в журнале",
    )
    require(
        rows[-1]["kind"] == "checked"
        and rows[-1]["detail"]
        == {"originals_unchanged": True, "partial_in_chat": False, "files": 2},
        "Нет подтверждения исходных файлов",
    )
    require(
        [r["detail"] for r in rows if r["kind"] == "drop"] == list(INPUTS),
        "Неверные входные файлы",
    )
    buttons = [r["detail"] for r in rows if r["kind"] == "driver"]
    require(
        [v["label"] for v in buttons]
        == [
            "Сравнить два файла",
            "Подобрать по данным",
            "Сказать условие",
            *(["Выбрать показатели"] if named else []),
            "Сравнить строки",
            "Очистить",
            "Сказать условие",
            *(["Выбрать показатели"] if named else []),
            "Сравнить строки",
            "Сохранить сопоставление",
            "Сохранить черновик EML",
        ]
        and all(0 < v["x"] < 892 and 0 < v["y"] < 832 for v in buttons),
        "Неподтверждённые действия или подстановка условия",
    )
    frames = [(i, r["detail"]) for i, r in enumerate(rows) if r["kind"] == "frame"]
    if windows:
        require(
            proof["transport"].startswith("Win32 ")
            and proof["print_window"] + proof["wm_printclient"] == len(frames),
            "Для отчёта нужны снимки настоящего окна Win32",
        )
    required = [
        "overview",
        "open",
        "first",
        "second",
        "ambiguous" if named else "chosen",
        "listed",
        "armed",
        "price" if named else "duplicate",
        *(["approved_price"] if named else []),
        "none",
        "cleared",
        "listed",
        "armed",
        "amount",
        *(["approved_amount"] if named else []),
        "compared",
        "book",
        "draft",
    ]
    require(
        [f["stage"] for i, f in frames if f["stage"] != "review"] == required,
        "Не хватает снимков подтверждения",
    )
    last = None
    for i, f in frames:
        file = f"{i:02}-{f['stage']}.png"
        require(
            f["file"] == file and not f["capture"],
            "Ввод не должен зависеть от скрытого снимка",
        )
        raw = read(folder / file, 2 << 20)
        # Перед второй диктовкой список показывается сразу за очищенным
        # полем. Пока микрофон уже включён, эти два снимка идентичны.
        require(
            digest(raw) != last
            or f["stage"] == "listed"
            and i > 0
            and rows[i - 1]["kind"] == "frame"
            and rows[i - 1]["detail"]["stage"] == "cleared",
            "Действие не изменило кадр",
        )
        with Image.open(io.BytesIO(raw)) as im:
            require(
                im.size == (892, 832) and im.format == "PNG", "Снимок неверного размера"
            )
            im.verify()
        last = digest(raw)
    armed = [i for i, f in frames if f["stage"] == "armed"]
    commands = {}
    for spec, pos in zip(specs, armed, strict=True):
        index, *_, name = spec
        ref = reference(spec, read(folder / f"spoken-{index}.wav", 160000))
        require(
            ref == json.loads(read(folder / f"spoken-{index}.json", 2048)),
            "Подмена голосового задания",
        )
        sample = json.loads(read(folder / f"{name}.json", 64 << 10))
        entry = delivery(sample, ref)
        tick = sample["stream_start_ms"]
        require(
            sample["goal_matches"]
            and entry["voiced_segments"] == 1
            and sample["worker_reused"] == (index == specs[1][0])
            and sample["proposal"] == ref["expected"]
            and rows[pos]["ms"]
            <= tick
            <= tick + sample["proposal_ms"]
            <= rows[pos + 1]["ms"]
            and rows[pos + 1]["detail"]["stage"] == name
            and not sample["question"],
            "Неподтверждённое условие",
        )
        commands[name] = {"source": ref["text"], "result": sample["proposal"], **entry}
    return {
        "transport": proof["transport"],
        "frames": len(frames),
        "confirmations": len(buttons),
        "spoken": commands,
        "total_ms": rows[-1]["ms"],
        "selection_ms": next(
            r["ms"]
            for _, r in enumerate(rows)
            if r["kind"] == "frame"
            and r["detail"]["stage"] == ("ambiguous" if named else "chosen")
        )
        - next(
            r["ms"]
            for r in rows
            if r["kind"] == "driver" and r["detail"]["label"] == "Подобрать по данным"
        ),
    }


def verify(folder, *, windows=False):
    from .office_match_verify import SHA, WEIGHTS, request

    seed = source_check(folder)
    a, b = [read(folder / name, 1 << 20) for name in INPUTS]
    proposed = request(a, b)
    require(
        digest(WEIGHTS.read_bytes()) == SHA
        and proposed["ok"]
        and proposed["suggestion"] == CHOICE
        and proposed["comparison"] is None,
        "Выбор модели не подтверждён",
    )
    return dict(
        seed=seed,
        weights=SHA,
        columns=CHOICE,
        source="Учебный синтез cl15. Штатный поток T-One, без аудиоустройства.",
        **evidence(folder, windows),
        **products(folder, seed),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--base", type=Path, default=Path(".local/models"))
    parser.add_argument("--windows", action="store_true")
    sub = parser.add_mutually_exclusive_group(required=True)
    sub.add_argument("--prepare", type=int)
    sub.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if args.prepare is not None:
        prepare(args.folder, args.prepare)
        source_check(args.folder)
        synthesize(args.folder, args.base)
    else:
        report = verify(args.folder, windows=args.windows)
        with (args.folder / "verified.json").open("x", encoding="utf8") as out:
            json.dump(report, out, indent=2, ensure_ascii=False)
        print(
            report["transport"],
            report["frames"],
            report["selected"],
            report["recipients"],
        )
