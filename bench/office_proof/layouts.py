"""Испытание зрения на отдельных искусственных отчётах.

Работает только с генерируемыми документами и изолированным окном.
Второй проход не видит ожидаемых значений или аналогичного примера.
"""

from __future__ import annotations

import base64
import hashlib
import json
import random
import time
from statistics import median

from integrations.office import proof
from integrations.office.statement import CAPTIONS, FIELDS, TITLE, sentences
from integrations.office.statement_browser import image_for_review, view
from shira.deskwork.office import document

from .client import require

# Варианты единиц и ширины допускают переносы. Таблица с 39 показателями
# гарантированно выходит за границы окна.
LAYOUTS = (
    (1024, 100, 12),
    (750, 100, 10),
    (892, 125, 13),
    (892, 150, 12),
    (820, 200, 12),
    (1024, 100, 39),
)
STYLES = [
    (" ", ","),
    ("\u00a0", ","),
    ("\u202f", ","),
    (",", "."),
    (".", ","),
    ("", "."),
]
LABELS = [
    "Доставка",
    "Доход",
    "Остаток",
    "Расход",
    "Заявки",
    "Упаковка",
    "Хранение",
    "Комиссии",
    "Транспорт",
    "Начисления",
    "Обслуживание",
    "Питание",
    "Стоянка",
    "Распределение",
    "Производство",
]


def format_value(value, style):
    if value is None:
        return "—"
    group, mark = STYLES[style]
    sign = ("−" if style % 2 == 0 else "-") if value < 0 else ""
    whole = f"{abs(value) // 100:,}".replace(",", group)
    return f"{sign}{whole}{mark}{abs(value) % 100:02d}"


def sample(seed, index):
    count = LAYOUTS[index][2]
    rng = random.Random(f"office-proof-v1/{seed}/{index}")
    originals = []
    rows = []
    for j in range(count):
        value = rng.randint(100_000, 9_999_999) * rng.choice([1, 1, -1])
        mode = j % 7
        gap = {
            0: 0,
            1: 1,
            2: -1,
            3: rng.randint(-20000, -1),
            4: None,
            5: value,
            6: rng.randint(1, 30000),
        }[mode]
        before = value - gap if gap is not None else None
        triple = [before, value, gap]
        originals.append(triple)
        caption = f"{LABELS[(index + j) % len(LABELS)]} · отдел {j + 1}"
        if j % 9 == 2:
            caption += " по работе с региональными поставщиками"
        cells = [format_value(v, j % len(STYLES)) for v in triple]
        rows.append([caption, *cells])
    # Изменение одного числа в отображаемом файле должно быть замечено.
    changed = rng.randrange(count)
    posted = [list(row) for row in originals]
    posted[changed][1] += 1
    rows[changed][2] = format_value(posted[changed][1], changed % len(STYLES))
    report = document(
        TITLE, sentences(rows, 14), [(CAPTIONS[0], [FIELDS, *rows])], ledger=True
    )
    return report, originals, posted, changed


def analyse(rows, posted, originals, changed):
    if not rows:
        return {
            "read": 0,
            "unclear": len(posted) * 3,
            "wrong": 0,
            "wrong_accept": False,
            "change": "uncertain",
            "per_style": [[0, 0, 0] for _ in STYLES],
            "error": "grid",
        }
    require(len(rows) == len(posted), "Прочитано другое число строк")
    styles = [[0, 0, 0] for _ in STYLES]
    read, unclear, wrong = 0, 0, 0
    wrong_accept = True
    change = "uncertain"
    for j, (row, target, old) in enumerate(zip(rows, posted, originals, strict=True)):
        for col, (item, value, prior) in enumerate(zip(row, target, old, strict=True)):
            formatted = proof.cell("blank" if value is None else value)
            wrong_accept &= item == proof.cell("blank" if prior is None else prior)
            if item["kind"] == "uncertain":
                unclear += 1
                outcome = 1
            elif formatted == item:
                read += 1
                outcome = 0
                if j == changed and col == 1:
                    change = "noticed"
            else:
                wrong += 1
                outcome = 2
                if j == changed and col == 1:
                    change = "wrong"
            styles[j % len(STYLES)][outcome] += 1
    return {
        "read": read,
        "unclear": unclear,
        "wrong": wrong,
        "wrong_accept": wrong_accept,
        "change": change,
        "per_style": styles,
    }


def run(folder, seed):
    folder.mkdir(parents=True, exist_ok=False)
    results = []
    reader = proof.Reader()
    for i, (width, scale, count) in enumerate(LAYOUTS):
        report, originals, posted, edit = sample(seed, i)
        trial = folder / f"test-{i:02}"
        trial.mkdir()
        (trial / "report.docx").write_bytes(report)
        with view(report, capture=True, visible=True) as page:
            page.call("Page.bringToFront")
            page.check_window()
            page.call(
                "Emulation.setDeviceMetricsOverride",
                {
                    "width": width,
                    "height": 700,
                    "deviceScaleFactor": scale / 100,
                    "mobile": False,
                },
            )
            payload = image_for_review(page)
            page.check_window()
            (trial / "initial.png").write_bytes(base64.b64decode(payload))
            begin = time.perf_counter()
            try:
                first = reader.read(proof.decode(payload))
            except proof.Uncertain:
                first = []
            elapsed = round((time.perf_counter() - begin) * 1000, 2)

            def extra(page=page, trial=trial):
                result = image_for_review(page, zoom=True)
                if result:
                    (trial / "enlarged.png").write_bytes(base64.b64decode(result))
                return result

            begin = time.perf_counter()
            actual, attempts = proof.inspect(payload, retake=extra)
            combined = round((time.perf_counter() - begin) * 1000, 2)
            page.check_window()
            record = {
                "index": i,
                "width_css": width,
                "dpi_percent": scale,
                "rows": count,
                "edge": page.version,
                "changed_row": edit,
                "attempts": attempts,
                "initial": analyse(first, posted, originals, edit),
                "final": analyse(actual, posted, originals, edit),
                "initial_reader_ms": elapsed,
                "repeat_with_init_ms": combined,
            }
            print(
                i,
                "CSS",
                width,
                scale,
                "percent",
                attempts,
                record["initial"]["read"],
                "->",
                record["final"]["read"],
                "wrong",
                record["final"]["wrong"],
                "change",
                record["final"]["change"],
                flush=True,
            )
            results.append(record)
            (trial / "readings.json").write_text(
                json.dumps(
                    {"initial": first, "final": actual, "result": record},
                    ensure_ascii=False,
                    indent=2,
                ),
                "utf8",
            )
    (folder / "measurements.json").write_text(
        json.dumps({"seed": seed, "results": results}, ensure_ascii=False, indent=2),
        "utf8",
    )


def replay(folder, seed):
    """Заново получить вывод из PNG и перед сравнением проверить весь протокол."""
    data = json.loads((folder / "measurements.json").read_bytes())
    results = data["results"]
    require(
        data["seed"] == seed and len(results) == len(LAYOUTS),
        "Подменён набор испытаний",
    )
    reader = proof.Reader()
    images = []
    report_digest = []
    for i, (item, (w, scale, n)) in enumerate(zip(results, LAYOUTS, strict=True)):
        trial = folder / f"test-{i:02}"
        trace = json.loads((trial / "readings.json").read_bytes())
        require(
            trace["result"] == item
            and item["index"] == i
            and item["width_css"] == w
            and item["dpi_percent"] == scale
            and item["rows"] == n,
            "Идентификаторы испытаний изменены",
        )
        report, originals, posted, edit = sample(seed, i)
        require(
            (trial / "report.docx").read_bytes() == report
            and edit == item["changed_row"],
            "Исходная разметка подменена",
        )
        report_digest.append(hashlib.sha256(report).hexdigest())
        original = (trial / "initial.png").read_bytes()
        encoded = base64.b64encode(original).decode()
        gray = proof.decode(encoded)
        images.append(hashlib.sha256(original).hexdigest())
        require(
            round((w - 22) * scale / 100)
            <= gray.shape[1]
            <= round((w + 1) * scale / 100),
            "Не тот размер окна",
        )
        require(gray.shape[0] > 700 * scale / 100, "Нет продолжения таблицы")
        try:
            first = reader.read(gray)
        except proof.Uncertain:
            first = []

        def extra(trial=trial):
            image = (trial / "enlarged.png").read_bytes()
            images.append(hashlib.sha256(image).hexdigest())
            return base64.b64encode(image).decode()

        actual, k = proof.inspect(encoded, retake=extra)
        require(
            k == item["attempts"]
            and trace["initial"] == first
            and trace["final"] == actual,
            "Другой ответ OCR по тем же снимкам",
        )
        for key, rows in (("initial", first), ("final", actual)):
            stage = analyse(rows, posted, originals, edit)
            require(stage == item[key], "Готовые оценки не совпадают с пересчётом")
            require(
                not stage["wrong_accept"] and stage["wrong"] == 0,
                "Ошибочное подтверждение",
            )
    stages = {}
    for key in ("initial", "final"):
        stats = {
            field: sum(row[key][field] for row in results)
            for field in ("read", "unclear", "wrong")
        }
        stats["changed_noticed"] = sum(
            row[key]["change"] == "noticed" for row in results
        )
        stats["layouts_complete"] = sum(row[key]["unclear"] == 0 for row in results)
        stats["cells"] = sum(r["rows"] * 3 for r in results)
        require(
            stats["cells"] == sum(stats[k] for k in ("read", "unclear", "wrong")),
            "Пропущенные ячейки",
        )
        stages[key] = stats
    require(
        stages["final"]["read"] >= stages["final"]["cells"] * 0.90,
        "Ниже 90 процентов подтвержденных значений",
    )
    require(
        stages["final"]["changed_noticed"] >= 4, "Слишком много пропущенных изменений"
    )
    return {
        "seed": seed,
        "layouts": len(results),
        "screenshots": len(images),
        "image_sha256": images,
        "report_sha256": report_digest,
        "initial_reader_median_ms": round(
            median(row["initial_reader_ms"] for row in results), 2
        ),
        "repeat_with_init_median_ms": round(
            median(row["repeat_with_init_ms"] for row in results), 2
        ),
        **stages,
    }
