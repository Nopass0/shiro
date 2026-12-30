"""Проверяет диктовку в выбранном списке, OCR, файлы и обратимую отмену.

Принимает только заново созданный учебный каталог или артефакт испытания.
"""

import argparse
import hashlib
import json
import struct
from decimal import Decimal
from email import policy
from email.parser import BytesParser
from pathlib import Path

from bench.office_folder_audio import COMMANDS, ID, SEED
from bench.office_folder_verify import FIRST, PRIVATE, SECOND, THIRD, sources
from bench.office_mail_verify import check, ru, sha
from bench.office_request_stream import delivery
from shira.deskwork.office import read_book

TARGETS = (
    (4, None),
    (5, ["Смена.csv", "Сверь выручку"]),
    (12, ["Склад.xlsx", "Сверь доход"]),
    (15, ["Смена.eml", "Сверь возвраты"]),
)
SCENES = (
    ("Май", "Смена.csv", 3, FIRST),
    ("Июнь", "Склад.xlsx", 1, SECOND),
    ("Июль", "Смена.eml", 2, THIRD),
)
TAG = b"shiro-folder-voice-01"


def records():
    doc = json.loads(Path("reports/office-folder-cl15.json").read_bytes())
    check(doc["identity"] == ID, "Неверная модель голоса")
    for (n, expected), rec in zip(TARGETS, doc["samples"], strict=True):
        path = Path("bench/fixtures/office") / f"folder-{n:02}.wav"
        check(
            not path.is_symlink()
            and 44 < path.stat().st_size <= 140000
            and rec["wav"] == path.name
            and rec["expected"] == expected
            and rec["text"] == COMMANDS[n - 1]
            and rec["seed"] == SEED + n - 1
            and rec["mode"] == ("neutral", "focused", "calm", "playful")[(n - 1) % 4],
            "Другая реплика",
        )
        data = path.read_bytes()
        header = struct.pack(
            "<4sI4s4sIHHIIHH4sI",
            b"RIFF",
            len(data) - 8,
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
            len(data) - 44,
        )
        check(
            len(data) == 44 + rec["seconds"] * 32000
            and not len(data) % 2
            and data[:44] == header
            and sha(data) == rec["sha256"]
            and sha(data[44:]) == rec["sha256_pcm"],
            "Дополнительные данные или другой PCM",
        )
    return doc["samples"]


def examples():
    data = sources()
    data["Смена.eml"] = data.pop("Отчёт.eml")
    return data


def prepare(scene):
    records()
    root = examples()
    scene.mkdir(parents=True, exist_ok=False)
    for month, *_ in SCENES:
        for name, content in root.items():
            p = scene / month / name
            p.parent.mkdir(parents=True, exist_ok=True)
            with p.open("xb") as f:
                f.write(content)
    (scene / "fixture").write_bytes(TAG)


def products(path, stage, expected, column, rows):
    original = examples()
    for name, content in original.items():
        item = path / name
        check(
            not item.is_symlink() and item.read_bytes() == content,
            "Изменение источника",
        )
    root = path / ("Сверка Shiro 01" if stage == 2 else "Отменено Shiro 01")
    names = {v.partition("/")[0] for v in original}
    check(
        root.is_dir()
        and not root.is_symlink()
        and {s.name for s in path.iterdir()} == names | {root.name}
        and [v.name for v in (path / "Вложено").iterdir()] == ["Нельзя.csv"],
        "Лишние пути в каталоге или неверная отмена",
    )
    files = {"Сверка.xlsx"}
    if stage == 1:
        files.add("Черновик сверки 01.eml")
    check(
        {v.name for v in root.iterdir()} == files
        and all(
            v.is_file() and not v.is_symlink() and 0 < v.stat().st_size <= 1 << 20
            for v in root.iterdir()
        ),
        "Неверный состав папки результата",
    )
    payload = (root / "Сверка.xlsx").read_bytes()
    book = read_book(payload)
    current = sum(Decimal(row[column]) for row in rows[1:-1])
    before = Decimal(rows[-1][column])
    diff = current - before
    source = [row.copy() for row in rows]
    source[-1][column] = current
    for row in source[1:-1]:
        row[column] = Decimal(row[column])
    summary = [
        rows[0][column],
        "Расхождение" if diff else "Совпало",
        before,
        current,
        diff,
        len(rows) - 2,
        0,
        None,
    ]
    check(
        list(book) == ["Данные", "Сверка"]
        and book["Данные"] == source
        and book["Сверка"][1:] == [summary],
        "В результат попали другие поля или суммы",
    )
    result = {
        "name": expected,
        "label": summary[0],
        "input_sha256": sha(original[expected]),
        "book_sha256": sha(payload),
        "before": ru(before),
        "computed": ru(current),
        "difference": ru(diff),
        "archived": stage != 2,
        "input_unchanged": True,
    }
    if stage == 1:
        raw = (root / "Черновик сверки 01.eml").read_bytes()
        mail = BytesParser(policy=policy.default).parsebytes(raw)
        check(
            sorted(mail) == ["Content-Type", "MIME-Version", "Subject", "X-Unsent"]
            and mail["X-Unsent"] == "1",
            "У письма есть получатель или скрытые заголовки",
        )
        body = mail.get_body(preferencelist=("plain",)).get_content()
        check(
            "Выручка" in body
            and "1 550,00" in body
            and "−5,00" in body
            and not any(
                w in body for w in (PRIVATE, "Поставки", "Смена", "Берег", "Возвраты")
            ),
            "В черновике лишние или неверные данные",
        )
        (attachment,) = mail.iter_attachments()
        check(
            attachment.get_filename() == "Сверка.xlsx"
            and read_book(attachment.get_payload(decode=True))
            == {"Сверка": [row[:6] for row in book["Сверка"]]},
            "Лишние поля во вложении",
        )
        result["draft_sha256"] = sha(raw)
        result["recipients"] = 0
    return result


def inspect(scene):
    check((scene / "fixture").read_bytes() == TAG, "Только папки учебной пробы")
    files = records()
    rec = json.loads((scene / "route.json").read_bytes())
    events = rec["events"]
    check(
        (rec["width"], rec["height"]) == (892, 832)
        and len(events) < 140
        and events[-1]["kind"] == "complete",
        "Геометрия окна или незавершённая проба",
    )
    t = [r["ms"] for r in events]
    check(t == sorted(t), "Порядок кадров и действий")
    digest = hashlib.sha256()
    frames = reads = 0
    sequence = []
    active = -1
    clicks = []
    timings = []
    last = 0
    index_to_read = []
    scans = []
    for i, evt in enumerate(events):
        key, d = evt["kind"], evt["detail"]
        check(
            key
            in {
                "drop",
                "frame",
                "driver",
                "reviewed",
                "verified",
                "complete",
                "scroll",
            },
            "Постороннее событие",
        )
        if key == "scroll":
            check(1 <= d["pages"] <= 9, "Недопустимый размер прокрутки")
        elif key == "drop":
            sequence.append(("folder", d["fixture"]))
        elif key == "frame":
            s = d["stage"]
            check(
                s.isascii()
                and s.isalpha()
                and d["file"] == f"{i:02}-{s}.png"
                and d["capture"] == (s == "scan"),
                "Неизвестный кадр",
            )
            path = scene / d["file"]
            check(
                path.stat().st_size <= 3 << 20 and not path.is_symlink(),
                "Неверный источник кадра",
            )
            raw = path.read_bytes()
            check(
                raw.startswith(b"\x89PNG\r\n\x1a\n")
                and struct.unpack(">II", raw[16:24]) == (892, 832),
                "Неверный размер PNG",
            )
            digest.update(raw)
            frames += 1
            if s == "scan":
                check(
                    active > 0
                    and sequence[-1] == ("click", "Открыть и сверить по окну"),
                    "OCR до открытия",
                )
                reads += 1
                scans.append(evt["ms"])
            if s == "armed":
                timings.append([evt["ms"]])
            if s in ("unavailable", "review"):
                timings[-1].append(evt["ms"])
        elif key == "driver":
            check(0 < d["x"] < 892 and 0 < d["y"] < 832, "Клик вне окна")
            clicks.append(d["label"])
            sequence.append(("click", d["label"]))
        elif key == "reviewed":
            active += 1
            check(
                d
                == {
                    "index": active,
                    "opened": False,
                    "field_screens": 0,
                    "matched": active != 0,
                },
                "Файл прочитан до подтверждения",
            )
            sequence.append(("review", active))
        elif key == "verified":
            check(
                1 <= active <= 3
                and reads - last >= 2
                and d
                == {
                    "index": active,
                    "reads": reads - last,
                    "selected": SCENES[active - 1][2],
                },
                "Выбор или повторное чтение",
            )
            index_to_read.append(reads - last)
            last = reads
            sequence.append(("read", active))
        elif key == "complete":
            check(
                d == {"index": active, "archived": active != 2, "draft": active == 1},
                "Не все действия подтверждены",
            )
            sequence.append(("finished", active))
    expected = []
    for i in range(4):
        if i != 1:
            expected.append(("folder", SCENES[max(0, i - 1)][0]))
        expected.extend([("click", "Продиктовать"), ("review", i)])
        if i:
            expected.extend(
                [
                    ("click", "Открыть и сверить по окну"),
                    ("read", i),
                    ("click", "Сохранить новый XLSX"),
                ]
            )
            if i == 1:
                expected.extend(
                    [
                        ("click", "Подготовить письмо"),
                        ("click", "Сохранить черновик EML"),
                    ]
                )
            if i != 2:
                expected.extend(
                    [("click", "Отменить сохранение"), ("click", "Подтвердить перенос")]
                )
            expected.append(("finished", i))
    check(
        sequence == expected,
        "Стенд подменил ручной ввод названия или порядок подтверждений",
    )
    check(
        len(timings) == 4 and reads == rec["captures"] and len(scans) == reads,
        "Нет проверочных считываний",
    )
    if rec["transport"].startswith("Win32"):
        check(rec["wm_printclient"] + rec["print_window"] == frames, "Счётчик Win32")
    answers = []
    previous = 0
    for i, ref in enumerate(files):
        p = json.loads((scene / f"dictation-{i}.json").read_bytes())
        a = delivery(p, ref)
        since, until = timings[i]
        check(
            p["worker_reused"] == (i > 0)
            and p["events"][0]["id"] > previous
            and since <= p["stream_start_ms"]
            and p["stream_start_ms"] + p["proposal_ms"] <= until,
            "Событие другого процесса",
        )
        check(
            a["voiced_segments"] == 1
            and p["goal_matches"]
            and p["proposal"] == ref["expected"],
            "Выбран другой файл или показатель",
        )
        previous = p["events"][-1]["id"]
        answers.append(a | {"review": p["proposal"]})
    output = [
        products(scene / title, i, name, column, rows)
        for i, (title, name, column, rows) in enumerate(SCENES, 1)
    ]
    return {
        "transport": rec["transport"],
        "source": "Local cl15, synthetic directory and fixed requests. No microphone or user data.",
        "viewport": [892, 832],
        "elapsed_ms": events[-1]["ms"],
        "frames": frames,
        "frames_sha256": digest.hexdigest(),
        "driver_clicks": len(clicks),
        "ocr_reads": index_to_read,
        "commands": answers,
        "products": output,
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("scene", type=Path)
    ap.add_argument("--prepare", action="store_true")
    a = ap.parse_args()
    if a.prepare:
        prepare(a.scene)
    else:
        report = inspect(a.scene)
        with (a.scene / "verified.json").open("x", encoding="utf8") as f:
            print(json.dumps(report, ensure_ascii=False, indent=2), file=f)
        print(
            report["transport"],
            report["elapsed_ms"],
            report["frames"],
            report["ocr_reads"],
        )
