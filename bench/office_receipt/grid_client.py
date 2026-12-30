"""Рабочий маршрут от выгрузки в браузере к черновику без адресата."""

from __future__ import annotations

import argparse
import json
import struct
from email import policy
from email.parser import BytesParser
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

from bench.office_proof.client import BOOK, GROUP, RESULT, require
from bench.office_unseen.transport import digest
from integrations.office.receipt import verify as read_frame

from . import bundle, grid_browser
from .client import DRAFT, face
from .grid_scene import KINDS, payload

MARK = b"shiro-office-grid-01"
LEAF = "Выдача.csv"
CODE = "003291"
CAPTION = "Итого"


def card(kind="", caption="Сумма", *, code=CODE):
    doc = Image.new("RGB", (1160, 645), "#fafcff")
    d = ImageDraw.Draw(doc)
    ink = "#173054"
    d.text((46, 44), "Выдача заявок", font=face(31, True), fill=ink)
    body = face(25)
    titles = ["Заявка", caption, "Скидка", "Склад"]
    if kind == "header":
        titles[2] = caption
    if kind == "two":
        titles[2] = "Доход"
    if kind in ("%", "₽", "$", "1", "руб."):
        titles[1] += " " + kind
    d.rectangle((40, 111, 1110, 165), fill="#dcebea")
    for x, label in zip((75, 353, 616, 888), titles, strict=True):
        d.text((x, 119), label, font=body, fill=ink)
    cells = [
        ["003921", "750,49 ₽", "1,20 ₽", "Склад Б"],
        ["013921", "750,51 ₽", "1,25 ₽", "Ручей"],
        [code, "750,50 ₽", "2,03 ₽", "Склад В"],
        ["103291", "750,49 ₽", "2,60 ₽", "Склад А"],
        ["003299", "750,50 ₽", "1,28 ₽", "Склад В"],
        ["003092", "751,00 ₽", "2,10 ₽", "Поле"],
    ]
    if kind == "two":
        cells[2][2] = "750,50 ₽"
    elif kind == "dup":
        cells[-1][0] = cells[2][0]
    elif kind == "gap":
        cells[2][1] = ""
    elif kind == "missing":
        cells[2][0] = "003991"
    elif kind == "different":
        cells[2][1] = "750,51 ₽"
    elif kind == "unit":
        cells[2][1] = "750,50"
    elif kind == "odd":
        cells[2][1] = "-750,50 ₽"
    elif kind == "currency":
        cells[2][1] = "750,50 €"
    elif kind == "short":
        cells = cells[1:3]
    elif kind == "prefix":
        cells[2][0] += "0"
    elif kind == "code":
        cells[2][0] = "003291-A"
    elif kind == "change":
        cells[2][0] = "503291"
    elif kind == "missing_other":
        cells[2][2] = ""
    for i, row in enumerate(cells):
        top = 181 + i * 61
        for x, v in zip((80, 345, 654, 871), row, strict=True):
            d.text((x, top), v, font=body, fill=ink)
        d.line((54, top + 49, 1090, top + 49), width=1, fill="#dfe7ed")
    pixels = cv2.cvtColor(np.asarray(doc), cv2.COLOR_RGB2BGR)
    return cv2.imencode(".png", pixels)[1].tobytes()


# Отдельная служба проверяет, что адресные поля не скрыты в полученной сводке.
PHRASES = {
    "book": "Книга готова.",
    "duplicate": "Нужно проверить вручную.",
    "difference": "Есть разница.",
    "matched": "Сумма совпала.",
    "saved": "Черновик сохранён.",
}
IDENTITY = "44069a7bec1383d13f0e3549b41d104f5b9a0f48f3d1a4f0a5e70b922e5196a5"
SAMPLES = {"matched.png": "", "duplicate.png": "dup", "changed.png": "different"}
EXTRA = {"Выдача 2.csv": b"sku;n\nA;0\n", "Март.csv": b"group;cash\nA;0\n"}


def browser_source(folder, seed):
    child = folder / "browser" / "00"
    require(
        child.is_dir() and not child.is_symlink() and not child.parent.is_symlink(),
        "Неизвестная папка",
    )
    session = json.loads(bundle.read(child / "browser.json"))
    require(
        session["seed"] == seed
        and session["kind"] == "client"
        and session["request"] == {"label": CAPTION, "code": CODE}
        and grid_browser.grade(session) == "complete",
        "Выгрузка не подтверждена на экране",
    )
    packet = bundle.read(child / "table.csv", 4096)
    require(
        packet == payload(75050) and digest(packet) == session["download"],
        "Скачана не та таблица",
    )
    return packet


def prepare(folder, seed):
    raw = browser_source(folder, seed)
    root = folder / GROUP
    root.mkdir(exist_ok=False)
    for name, data in {LEAF: raw, **EXTRA}.items():
        with (root / name).open("xb") as out:
            out.write(data)
    samples = {}
    for name, variant in SAMPLES.items():
        data = card(variant, CAPTION)
        samples[name] = digest(data)
        with (folder / name).open("xb") as output:
            output.write(data)
    with (folder / "fixture").open("xb") as out:
        out.write(MARK)
    with (folder / "inputs.json").open("x", encoding="utf8") as out:
        json.dump(
            {"seed": seed, "source": digest(raw), "samples": samples}, out, indent=2
        )


def audit_files(folder, seed):
    import csv
    import io
    import zipfile
    from decimal import Decimal

    packet = browser_source(folder, seed)
    raw = json.loads(bundle.read(folder / "inputs.json"))
    require(
        raw["seed"] == seed
        and raw["source"] == digest(packet)
        and set(raw["samples"]) == set(SAMPLES),
        "Неверный набор снимков",
    )
    for file, sha in raw["samples"].items():
        require(digest(bundle.read(folder / file)) == sha, "Подмена снимка")
    parent = folder / GROUP
    dest = parent / RESULT
    for directory, list_ in ((parent, {LEAF, *EXTRA, RESULT}), (dest, {BOOK, DRAFT})):
        require(
            directory.is_dir()
            and not directory.is_symlink()
            and {p.name for p in directory.iterdir()} == list_,
            "Неожиданный состав папки",
        )
    for name, contents in {LEAF: packet, **EXTRA}.items():
        require(bundle.read(parent / name) == contents, "Изменён входной CSV")
    # Считаем из выгрузки через Decimal, без вызова процесса обработки таблиц.
    grid = list(
        csv.reader(io.StringIO(packet.decode("utf-8-sig")), delimiter=";", strict=True)
    )
    summaries = []
    for i in (1, 3):
        for row in grid[1:]:
            row[i] = Decimal(row[i].replace(",", "."))
        actual = sum(r[i] for r in grid[1:-1])
        old = grid[-1][i]
        summaries.append(
            [grid[0][i], "Расхождение", old, actual, actual - old, len(grid) - 2]
        )
        grid[-1][i] = actual
    require(
        [c[3] * 100 for c in summaries] == [75050, 90000],
        "Проверяемая сумма изменилась",
    )
    book = bundle.read(dest / BOOK)
    seen = bundle.read_book(book)
    require(
        list(seen) == ["Данные", "Сверка"]
        and seen["Данные"] == grid
        and seen["Сверка"][1:] == [row + [0, None] for row in summaries],
        "Данные из браузера не соответствуют книге",
    )
    wire = bundle.read(dest / DRAFT)
    reply = BytesParser(policy=policy.default).parsebytes(wire)
    require(
        sorted(reply) == ["Content-Type", "MIME-Version", "Subject", "X-Unsent"]
        and reply["X-Unsent"] == "1"
        and reply["Subject"] == "Сверка итогов таблицы"
        and len(list(reply.walk())) == 3
        and not reply.defects,
        "Адресаты, дополнительные поля или части",
    )
    (item,) = reply.iter_attachments()
    attachment = item.get_payload(decode=True)
    body = reply.get_body(preferencelist=("plain",)).get_content()
    require(
        item.get_filename() == BOOK
        and bundle.read_book(attachment)
        == {"Сверка": [seen["Сверка"][0][:6], *summaries]}
        and "750,50 (было 750,00, разница 0,50)" in body
        and "900,00 (было 901,00, разница −1,00)" in body,
        "Нет сводки или ошибка в сумме",
    )
    omitted = (
        CODE,
        LEAF,
        GROUP + "/",
        "Расход",
        "Центр",
        "Юг",
        "750,51",
        "Снимок",
        "Заявка",
    )
    require(not any(s in body for s in omitted), "Посторонние сведения в письме")
    with zipfile.ZipFile(io.BytesIO(attachment)) as z:
        require(
            not z.comment
            and len(z.infolist()) <= 8
            and sum(i.file_size for i in z.infolist()) < 200000,
            "Структура приложения",
        )
        for part in z.infolist():
            target = part.filename + z.read(part).decode("utf-8")
            require(
                not part.comment
                and not part.extra
                and not any(s in target for s in omitted),
                "Лишние данные вложения",
            )
    return {
        "source": digest(packet),
        "book": digest(book),
        "letter": digest(wire),
        "summary": digest(attachment),
        "recipients": 0,
    }


def verify_dictation(folder, route):
    from bench.office_request_stream import delivery

    ref = json.loads(Path("reports/office-grid-cl15.json").read_bytes())
    raw = bundle.read(Path("bench/fixtures/office/grid-08.wav"), 160000)
    header = struct.pack(
        "<4sI4s4sIHHIIHH4sI",
        b"RIFF",
        len(raw) - 8,
        b"WAVE",
        b"fmt ",
        16,
        1,
        1,
        16000,
        32000,
        2,
        16,
        b"data",
        len(raw) - 44,
    )
    require(
        raw[:44] == header
        and ref["identity"] == IDENTITY
        and ref["sha256"] == digest(raw)
        and ref["sha256_pcm"] == digest(raw[44:])
        and len(raw) % 2 == 0
        and ref["wav"] == "grid-08.wav"
        and ref["seed"] == 482224
        and ref["text"] == "Номер ноль ноль три два девять один, столбец итого.",
        "Изменилась контрольная запись",
    )
    packet = json.loads(bundle.read(folder / "address.json"))
    report = delivery(packet, ref)
    require(
        report["voiced_segments"] == 1
        and report["text"] == "номер ноль ноль три два девять один столбец итого"
        and packet["goal_matches"]
        and packet["proposal"]
        == ref["expected"]
        == {"code": CODE, "label": CAPTION, "confirmed": False}
        and packet["pcm_samples"] == (len(raw) - 44) // 2,
        "Нарушен путь голосового адреса",
    )
    events = route["events"]

    def when(kind, key, value):
        (time,) = [
            x["ms"] for x in events if x["kind"] == kind and x["detail"][key] == value
        ]
        return time

    start = packet["stream_start_ms"]
    require(
        when("driver", "label", "Продиктовать строку")
        <= when("frame", "stage", "armed")
        <= start
        <= start + packet["last_heard_ms"]
        <= start + packet["proposal_ms"]
        <= when("frame", "stage", "suggested")
        <= when("driver", "label", "Подставить поля")
        <= when("frame", "stage", "lookup")
        <= next(x["ms"] for x in events if x["kind"] == "provide"),
        "Ввод или снимок до отдельного подтверждения",
    )
    return report


def route_check(folder, route, files):
    win = route["transport"].startswith("Win32")
    events = route["events"]
    ms = [event["ms"] for event in events]
    require(
        [route["width"], route["height"]] == [892, 832]
        and 10 < len(events) < 130
        and sorted(ms) == ms
        and 0 <= ms[0] <= ms[-1] < 260000,
        "Размер или время сеанса",
    )

    def group(kind):
        return [e["detail"] for e in events if e["kind"] == kind]

    frames = []
    stages = []
    for i, event in enumerate(events):
        if event["kind"] != "frame":
            continue
        d = event["detail"]
        name = d["file"]
        require(
            d["stage"].isascii()
            and d["stage"].isalpha()
            and name == f"{i:02}-{d['stage']}.png",
            "Чужой кадр",
        )
        shot = bundle.read(folder / name, 2 << 20)
        require(
            shot.startswith(b"\x89PNG\r\n\x1a\n")
            and struct.unpack(">II", shot[16:24]) == (892, 832),
            "Неверное изображение",
        )
        frames.append(digest(shot))
        stages.append(d["stage"])
    dictated = (folder / "address.json").is_file()
    expected = [
        "book",
        "choice",
        *(["listed", "armed", "suggested"] if dictated else []),
        "lookup",
        "duplicate",
        "difference",
        "refused",
        "guard",
        "again",
        "edited",
        "reset",
        *(["attached", "window"] if win else ["file"]),
        "back",
        "letter",
        "saved",
    ]
    require([s for s in stages if s in expected] == expected, "Порядок проверок")
    require(group("drop") == [{"sha256": files["source"]}], "Другая таблица на входе")
    (select,) = group("selection")
    require(
        select["matched"] == [1, 3]
        and select["pages"] == route["captures"]
        and select["pages"] >= 2,
        "Неверная разметка выбора",
    )
    taps = group("driver")
    labels = [e["label"] for e in taps]
    require(
        all(0 <= e["x"] < 892 and 0 <= e["y"] < 832 for e in taps)
        and labels.count("необязательно") == int(not dictated)
        and labels.count("Продиктовать строку")
        == labels.count("Подставить поля")
        == int(dictated)
        and labels.count(CODE) == 1
        and labels.count("Подготовить письмо") == 2
        and labels.count("Сохранить черновик EML") == 1
        and labels.count("Получить кадр окна") == int(win),
        "Неверное число подтверждений",
    )
    checks = [
        ("duplicate", None, False),
        ("difference", 75051, False),
        ("window" if win else "file", 75050, True),
    ]
    require(
        group("check")
        == [
            {"stage": name, "amount": value, "confirmed": ok, "blocked": not ok}
            for name, value, ok in checks
        ],
        "Статус не соответствует результату",
    )
    require(
        [x["fixture"] for x in group("provide")]
        == ["duplicate.png", "changed.png"] + ([] if win else ["matched.png"]),
        "Обход проверки окна",
    )
    require(
        group("attach") == ([{"via": "F8 handler", "owned": True}] if win else [])
        and group("independent")
        == (
            [{"application": "Win32 GDI", "frame": "window.png", "unchanged": True}]
            if win
            else []
        ),
        "Изменилось окно",
    )
    if win:
        require(
            route["print_window"] + route["wm_printclient"] == len(frames),
            "Не все кадры из Windows",
        )
    require(
        events[-1]["kind"] == "complete"
        and group("complete")
        == [
            {
                "blocked": True,
                "original": True,
                "sent": False,
                "draft": True,
                "book": files["book"],
                "letter": files["letter"],
            }
        ],
        "Проверка не завершена",
    )
    return {
        "screen": route["transport"],
        **({"address": verify_dictation(folder, route)} if dictated else {}),
        "ms": ms[-1],
        "frames": len(frames),
        "driver_clicks": len(taps),
        "sha256": digest("".join(frames).encode()),
        "win32": win,
        "sent": False,
    }


def replay_browser(folder, seed, count, reader):
    from collections import Counter
    from dataclasses import asdict

    from .grid_actor import Operator

    root = folder / "browser"
    entries = json.loads(bundle.read(root / "series.json"))
    require(len(entries) == count and 1 <= count <= 64, "Иное число сценариев")
    decisions = Counter()
    clicks = Counter()
    blocked = Counter()
    versions = set()
    total = []
    capture = []
    compute = []
    replays = []
    for i, record in enumerate(entries):
        here = root / f"{i:02}"
        require(here.is_dir() and not here.is_symlink(), "Каталог кадров")
        data = json.loads(bundle.read(here / "browser.json"))
        require(
            data["seed"] == seed + i
            and data["kind"] == KINDS[i % len(KINDS)]
            and data["visible"],
            "Иной опыт",
        )
        require(
            1 <= len(data["steps"]) <= 7 and 1 < data["ms"] < 150000,
            "Пустая серия или зависание",
        )
        outcome = grid_browser.grade(data)
        require(
            record
            == {
                "kind": data["kind"],
                "outcome": outcome,
                "status": data["status"],
                "count": data["count"],
                "ms": data["ms"],
            },
            "Изменена запись в сводке",
        )
        scene = grid_browser.Till(seed + i, data["kind"])
        actor = Operator(scene.request, reader)
        require(data["size"] == list(scene.size), "Другая геометрия")
        versions.add(data["browser"])
        decisions[outcome] += 1
        if not data["download"]:
            blocked[data["status"]] += 1
            require(not (here / "table.csv").exists(), "Лишняя выгрузка")
        else:
            require(
                digest(bundle.read(here / "table.csv", 4096)) == data["download"],
                "Подмена CSV",
            )
        clicks.update(data["clicked"])
        total.append(data["ms"])
        last = 0.0
        for j, step in enumerate(data["steps"]):
            require(step["frame"] == f"edge-{j:02}.png", "Имя кадра")
            raw = bundle.read(here / step["frame"], 2 << 20)
            require(
                digest(raw) == step["sha256"]
                and raw.startswith(b"\x89PNG\r\n\x1a\n")
                and struct.unpack(">II", raw[16:24]) == scene.size,
                "Другая область браузера",
            )
            require(
                last < step["observe_ms"] <= step["decide_ms"] <= data["ms"]
                and 0
                < step["vision_ms"]
                <= step["decide_ms"] - step["observe_ms"] + 0.01
                and 0 < step["capture_ms"] <= step["observe_ms"] - last + 0.01,
                "Неверные часы",
            )
            last = step["decide_ms"]
            compute.append(step["vision_ms"])
            capture.append(step["capture_ms"])
            proposal = actor.decide(
                cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
            )
            # Данные разметки не выдаются исполнителю даже при повторной проверке.
            require(
                json.loads(json.dumps(asdict(proposal))) == step["proposal"],
                f"Решение не воспроизводится на кадре {i}.{j}",
            )
            if step["click_ms"] is not None:
                require(
                    last <= step["click_ms"] <= data["ms"] and proposal.point,
                    "Не было предложения",
                )
                last = step["click_ms"]
                actor.clicked(proposal)
            replays.append(step["sha256"])

    def times(values):
        return [round(float(v), 3) for v in np.quantile(values, [0.5, 0.95])]

    return {
        "browser": sorted(versions),
        "series": len(entries),
        "outcomes": dict(decisions),
        "observed": dict(clicks),
        "stops": dict(blocked),
        "frames_replayed": len(replays),
        "sha256": digest("".join(replays).encode()),
        "elapsed_ms": times(total),
        "vision_ms": times(compute),
        "capture_ms": times(capture),
    }


def verify(folder, seed, count):
    from integrations.office.receipt_scan import Reader

    require(bundle.read(folder / "fixture") == MARK, "Не тот стенд")
    route = json.loads(bundle.read(folder / "route.json"))
    files = audit_files(folder, seed)
    checks = route_check(folder, route, files)
    reader = Reader()
    screen = {}
    for file, want in [
        ("duplicate.png", None),
        ("changed.png", 75051),
        ("window.png" if checks["win32"] else "matched.png", 75050),
    ]:
        v = read_frame(
            bundle.read(folder / file), "image", CAPTION, reader=reader, code=CODE
        )
        require(
            v["cents"] == want
            and v["status"] == ("key_twice" if want is None else "read")
            and v["unit"] == ("" if want is None else "₽"),
            "Сумма на внешнем изображении",
        )
        screen[file] = v["cents"]
    return {
        "seed": seed,
        "browser": replay_browser(folder, seed, count, reader),
        "files": files,
        "screen": screen,
        "session": checks,
        "voice": bundle.check_pcm(folder, route, IDENTITY, PHRASES),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--count", type=int, default=len(KINDS))
    parser.add_argument("--require-dictation", action="store_true")
    cmd = parser.add_mutually_exclusive_group(required=True)
    cmd.add_argument("--prepare", action="store_true")
    cmd.add_argument("--verify", action="store_true")
    options = parser.parse_args()
    home = options.folder
    require(
        home.name == "office-grid" and not home.is_symlink(),
        "Только отдельная папка опыта",
    )
    if options.prepare:
        prepare(home, options.seed)
    else:
        result = verify(home, options.seed, options.count)
        require(
            not options.require_dictation or "address" in result["session"],
            "Нет диктовки",
        )
        summary = home / "verified.json"
        if summary.exists():
            require(
                json.loads(bundle.read(summary)) == result,
                "Результаты не воспроизведены",
            )
        else:
            with summary.open("x", encoding="utf8") as out:
                json.dump(result, out, indent=2, ensure_ascii=False)
                out.write("\n")
        print(result["browser"], result["session"])
