"""Данные и независимая приёмка Windows-маршрута с явным подтверждением."""

from __future__ import annotations

import base64
import hashlib
import json
import struct
from decimal import Decimal
from pathlib import Path

from integrations.office.statement import FIELDS, compose
from integrations.office.totals import inspect
from shira.deskwork.office import read_book, read_document, workbook

LEAF = "Склад.xlsx"
PROOF = "Проверить цифры в браузере"
GROUP = "Проверка"
BOOK = "Сверка.xlsx"
RESULT = "Сверка Shiro 01"
NAME = "Отчёт по сверке.docx"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def source(*, cents=0):
    before = Decimal("700.50") + Decimal(cents) / 100
    return workbook(
        {
            "Склад": [
                ["Группа", "Доход, ₽", "Расход, ₽", "Возврат, ₽"],
                ["Альфа", before, -222, 1000],
                ["Бета", Decimal(50), 50, -100],
                ["Итого", 750, -172, 901],
            ]
        }
    )


def artifacts(raw):
    answer = inspect(
        {
            "kind": "xlsx",
            "sheet": 0,
            "encoding": "auto",
            "separator": "auto",
            "data": base64.b64encode(raw).decode(),
            "selected": [1, 3],
            "audit": True,
        }
    )
    card = compose(
        {
            "book": answer["output"],
            "audit": answer["audit"],
            "count": answer["row_count"],
            "different": False,
        }
    )
    return base64.b64decode(answer["output"]), base64.b64decode(card["body"])


def prepare(folder: Path):
    folder.mkdir(parents=True, exist_ok=False)
    base = folder / GROUP
    base.mkdir()
    (base / LEAF).write_bytes(source())
    (base / "Апрель.csv").write_text("Счёт;Расход\nA;100\n", encoding="utf8")
    (base / "Март.csv").write_text("Счёт;Доход\nB;2500\n", encoding="utf8")
    (folder / "Замена.docx").write_bytes(artifacts(source(cents=1))[1])
    (folder / "fixture").write_bytes(b"shiro-proof-01")


def replay(folder):
    require((folder / "fixture").read_bytes() == b"shiro-proof-01", "Неизвестный стенд")
    route = json.loads((folder / "route.json").read_bytes())
    require((route["width"], route["height"]) == (892, 832), "Не компактная раскладка")
    events = route["events"]
    times = [e["ms"] for e in events]
    require(
        times and sorted(times) == times and 0 <= times[0] <= times[-1] < 300_000,
        "Метки не монотонны",
    )
    requests = [e["detail"]["label"] for e in events if e["kind"] == "driver"]
    approval = [
        LEAF,
        "Например, «Сверь выручку и возвраты»",
        "Открыть и сверить по окну",
        "Сохранить новый XLSX",
        "Проверить отчёт Word",
        "Сохранить отчёт DOCX",
        PROOF,
        "Закрыть просмотр",
        PROOF,
        "Открыть в браузере",
        PROOF,
        "К письму и книге",
        "Подготовить письмо",
    ]
    require(requests == approval, "Список внешних подтверждений не совпадает")
    frames = []
    names = []
    reads = 0
    measured = []
    for i, event in enumerate(events):
        part = event["detail"]
        if event["kind"] == "driver":
            require(0 < part["x"] < 892 and 0 < part["y"] < 832, "Щелчок вне окна")
            if part["label"] == PROOF:
                measured.append([event["ms"]])
        if event["kind"] != "frame":
            continue
        stage = part["stage"]
        require(
            stage.isalpha()
            and stage.isascii()
            and part["file"] == f"{i:02}-{stage}.png",
            "Некорректное имя кадра",
        )
        raw = (folder / part["file"]).read_bytes()
        require(
            raw.startswith(b"\x89PNG\r\n\x1a\n")
            and struct.unpack(">II", raw[16:24]) == (892, 832),
            "Неверный размер кадра",
        )
        require(part["capture"] == (stage == "scan"), "Неверный источник зрения")
        reads += int(part["capture"])
        frames.append(raw)
        names.append(stage)
        if stage in {"cancelled", "checked", "blocked"}:
            measured[-1].append(event["ms"])
    require(
        [s for s in names if s not in {"review", "scan"}]
        == [
            "start",
            "listing",
            "picked",
            "request",
            "selected",
            "book",
            "preview",
            "word",
            "cancelled",
            "checked",
            "visible",
            "blocked",
            "back",
            "refused",
        ],
        "Пропущен этап",
    )
    if route["transport"].startswith("Win32"):
        require(
            route["print_window"] + route["wm_printclient"] == len(frames),
            "Не хватает реальных снимков окна",
        )
    require(reads == route["captures"] and reads >= 2, "Нет повторного чтения полей")
    milestones = [
        (e["kind"], e["detail"])
        for e in events
        if e["kind"] not in {"drop", "frame", "driver", "scroll"}
    ]
    require(
        [k for k, v in milestones]
        == ["selection", "proof", "preview", "change", "complete"],
        "Нет контрольных отметок",
    )
    chosen, read, receipt, change, done = (v for k, v in milestones)
    require(chosen == {"matched": [1, 3], "pages": reads}, "Неверные столбцы")
    require(
        read == {"matched": 6, "unclear": 0, "different": 0, "takes": read["takes"]}
        and read["takes"] in (1, 2),
        "Часть ячеек не подтверждена",
    )
    require(
        change == {"by": "fixture", "cents": 1} and receipt["separate"] is True,
        "Нет подмены или отдельного снимка",
    )
    require(
        events[-1]["kind"] == "complete"
        and done == {"blocked": True, "draft": False, "original": True, "kept": True},
        "Нет подтверждения блокировки",
    )
    browser = (folder / "browser.png").read_bytes()
    require(
        browser.startswith(b"\x89PNG\r\n\x1a\n")
        and struct.unpack(">II", browser[16:24]) == (1024, 700),
        "Нет страницы просмотра",
    )
    return {
        "viewport": [892, 832],
        "transport": route["transport"],
        "elapsed_ms": times[-1],
        "frames": len(frames),
        "frame_sha256": hashlib.sha256(b"".join(frames)).hexdigest(),
        "field_captures": reads,
        "browser": receipt["version"],
        "proof": read,
        "browser_sha256": hashlib.sha256(browser).hexdigest(),
        "confirmations_and_fields": len(requests),
        "action_to_recorded_frame_ms": dict(
            zip(("cancel", "check", "block"), (b - a for a, b in measured), strict=True)
        ),
    }


def verify(folder):
    summary = replay(folder)
    originals = folder / GROUP
    result = originals / RESULT
    require(
        {p.name for p in result.iterdir()} == {BOOK, NAME},
        "Неожиданный результат в папке",
    )
    original = (originals / LEAF).read_bytes()
    require(source() == original, "Изменился исходный файл")
    saved = (result / BOOK).read_bytes()
    altered = (result / NAME).read_bytes()
    planned, initial = artifacts(original)
    require(saved == planned, "Книга изменена")
    require(
        altered
        == (folder / "Замена.docx").read_bytes()
        == artifacts(source(cents=1))[1]
        and altered != initial,
        "Изменение не воспроизводится",
    )
    # Контроль точности вычислений отдельным путём через Decimal.
    table = read_book(original)["Склад"]
    audit = read_book(saved)["Сверка"][1:]
    require(len(audit) == 2, "Неверное число строк")
    expected = []
    for j, trace in zip([1, 3], audit, strict=True):
        name = table[0][j]
        actual = sum(Decimal(v[j]) for v in table[1:-1])
        prior = Decimal(table[-1][j])
        delta = actual - prior
        require(
            trace[:5] == [name, "Расхождение", prior, actual, delta],
            "Не подтверждены суммы по книге",
        )
        expected.append(
            [
                name,
                *[
                    f"{v:.2f}".replace(".", ",").replace("-", "−")
                    for v in [prior, actual, delta]
                ],
            ]
        )
    require(
        read_document(initial)[1] == [[FIELDS, *expected]],
        "Исходный отчёт не воспроизведён",
    )
    changed = read_document(altered)[1][0][1:]
    require(
        changed == [["Доход, ₽", "750,00", "750,51", "0,51"], expected[1]],
        "Не та подмена",
    )
    summary["before"] = expected
    summary["changed"] = changed
    summary["original_untouched"] = True
    summary["replacement_kept"] = True
    summary["draft_count"] = 0
    summary["approved"] = True
    return summary
