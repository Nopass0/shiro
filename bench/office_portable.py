"""Независимая проверка локальной учебной записи и совместимости с LibreOffice."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import platform
import shutil
import stat
import struct
import subprocess
import sys
import tempfile
import zipfile
from email import policy
from email.parser import BytesParser
from pathlib import Path

from bench.office_web.artifacts import document, workbook
from bench.office_web.isolated import viewport
from bench.office_web.loop import FINISH, parse_action
from bench.office_web.records import BOOK, DRAFT, MAX_FILE, REPORT
from bench.office_web.session import Session
from bench.office_web.verify import LABELS, truth
from integrations.office.__main__ import prepare
from integrations.office.pipe import connection

CSV_FILTER = (
    "csv:Text - txt - csv (StarCalc):44,34,76,1,,0,false,true,false,false,false,0"
)
TEXT_FILTER = "txt:Text (encoded):UTF8"
ECHO = r"""
import json, os, sys
if os.name == 'nt':
    import msvcrt
    flag = next(a.split('=', 1)[1] for a in sys.argv if a.startswith('--remote-debugging-io-pipes='))
    r, w = map(int, flag.split(','))
    r = msvcrt.open_osfhandle(r, os.O_RDONLY | os.O_BINARY)
    w = msvcrt.open_osfhandle(w, os.O_WRONLY | os.O_BINARY)
else:
    r, w = 3, 4
raw = bytearray()
while part := os.read(r, 1024):
    raw.extend(part)
    if raw.endswith(b'\0'):
        request = json.loads(raw[:-1])
        if request['method'] == 'Browser.close':
            break
        reply = {'id': request['id'], 'result': request['params']}
        os.write(w, json.dumps(reply, ensure_ascii=False).encode() + b'\0')
        raw.clear()
"""


def verify_pipe():
    """Ответ тестового процесса на том же канале, который получит браузер."""
    item = {"name": "Ши́ро", "задача": "Проверить загрузку черновика"}
    with connection([sys.executable, "-I", "-B", "-S", "-c", ECHO]) as channel:
        if channel.call("echo", item, timeout=30) != item:
            raise ValueError("Дочерний процесс не подтвердил получение данных.")
    return True


def read(path, limit=MAX_FILE):
    info = path.lstat()
    if (
        not stat.S_ISREG(info.st_mode)
        or getattr(info, "st_file_attributes", 0) & 0x400
        or info.st_size > limit
    ):
        raise ValueError(f"Нужен обычный файл учебного сеанса — {path.name}.")
    with path.open("rb") as stream:
        data = stream.read(limit + 1)
    if len(data) != info.st_size:
        raise ValueError("Размер учебного файла изменился.")
    return data


def matches_book(actual, expected):
    """Байты XML неизменны при переносе между ОС, заголовок ZIP зависит от ОС."""
    if actual == expected:
        return True
    try:
        with (
            zipfile.ZipFile(io.BytesIO(expected)) as first,
            zipfile.ZipFile(io.BytesIO(actual)) as second,
        ):
            return (
                first.namelist() == second.namelist()
                and not second.comment
                and all(
                    it.file_size == first.getinfo(it.filename).file_size
                    and it.compress_type == zipfile.ZIP_DEFLATED
                    and second.read(it) == first.read(it.filename)
                    for it in second.infolist()
                )
            )
    except (OSError, ValueError, zipfile.BadZipFile, RuntimeError):
        return False


def verify_files(folder, session, result):
    """В LibreOffice допускаем только материалы, созданные здесь заново."""
    case = session.case
    _, rows = truth(case, session.files)
    fields = (case.heading, rows[1][0], rows[-1][-1], True, True)
    expected = {
        BOOK: workbook(case.group, rows[1:-1]),
        REPORT: document(case.group, rows[1:-1], fields),
    }
    draft = read(folder / "Итоги" / DRAFT)
    digest = hashlib.sha256(draft).hexdigest()
    if (
        digest != result["download_sha256"]
        or read(folder / "Загруженный черновик.eml") != draft
    ):
        raise ValueError("Не совпадает учебный черновик.")
    message = BytesParser(policy=policy.default).parsebytes(draft)
    attached = list(message.iter_attachments())
    if (
        len(attached) != 2
        or {item.get_filename() for item in attached} != {BOOK, REPORT}
        or message["To"] != case.last_approved().address
        or message["In-Reply-To"] != case.last_approved().ref
    ):
        raise ValueError("Не совпадает адресат или список вложений учебного ответа.")
    artifacts = {
        item.get_filename(): item.get_payload(decode=True) for item in attached
    }
    source = folder / "Итоги"
    if (
        read(source / BOOK) != artifacts[BOOK]
        or not matches_book(artifacts[BOOK], expected[BOOK])
        or artifacts[REPORT] != expected[REPORT]
        or ((source / REPORT).exists() and read(source / REPORT) != expected[REPORT])
    ):
        raise ValueError("Файлы отличаются от проверенных учебных образцов.")
    return expected, rows, case.heading, artifacts


def convert(program, source, target, mode):
    """Меняем только содержимое своего временного каталога без чужого профиля."""
    profile = target / "profile"
    subprocess.run(
        [
            str(program),
            "-env:UserInstallation=" + profile.as_uri(),
            "--headless",
            "--nologo",
            "--norestore",
            "--nodefault",
            "--convert-to",
            mode,
            "--outdir",
            str(target),
            str(source),
        ],
        check=True,
        capture_output=True,
        timeout=180,
    )
    return read(target / source.with_suffix("." + mode.split(":", 1)[0]).name).decode(
        "utf-8-sig"
    )


def compare_outputs(csv_text, text, rows, title):
    table = [[str(v) for v in row] for row in rows]
    exported = list(csv.reader(io.StringIO(csv_text)))
    if exported != table:
        raise ValueError("Экспорт Calc отличается от эталонной таблицы.")
    lines = [line for line in text.splitlines() if line]
    expected = [title, f"Лидер по сумме — {rows[1][0]}.", f"Всего {rows[-1][-1]} ₽"]
    if lines[:3] != expected or [line.split("\t") for line in lines[3:]] != table:
        raise ValueError("Экспорт Writer отличается от эталонного отчёта.")
    return {
        "calc_cells": sum(map(len, exported)),
        "writer_lines": len(expected),
        "writer_cells": sum(map(len, table)),
    }


def libreoffice(root, files, rows, heading):
    program = shutil.which("soffice")
    if program is None:
        raise ValueError("Для проверки совместимости нужен soffice в PATH.")
    version = (
        subprocess.check_output(
            [
                program,
                "-env:UserInstallation=" + (root / "profile").as_uri(),
                "--version",
            ],
            timeout=60,
        )
        .decode("utf8")
        .strip()
    )
    for name, data in files.items():
        with (root / name).open("xb") as stream:
            stream.write(data)
    csv_text = convert(program, root / BOOK, root, CSV_FILTER)
    text = convert(program, root / REPORT, root, TEXT_FILTER)
    return {
        "version": version,
        **compare_outputs(csv_text, text, rows, heading),
        "calc_export_sha256": hashlib.sha256(csv_text.encode()).hexdigest(),
        "writer_export_sha256": hashlib.sha256(text.encode()).hexdigest(),
    }


def replay(folder, result, request, *, until_difference=False):
    width, height = result["width"], result["height"]
    viewport(width, height)
    log = read(folder / "Кадры" / "actions.jsonl")
    lines = [json.loads(row) for row in log.splitlines()]
    if (
        not 2 <= len(lines) <= 100
        or len(lines) != result["frames_saved"]
        or result["trace_truncated"]
    ):
        raise ValueError("Запись обрезана или её длина не соответствует отчёту.")
    actor = prepare()
    digest = hashlib.sha256()
    mismatches = []
    for n, row in enumerate(lines, 1):
        name = f"{n:04d}.png"
        if row.pop("image") != name:
            raise ValueError("Нарушен порядок кадров.")
        png = read(folder / "Кадры" / name, 12 * 1024**2)
        if png[:8] != b"\x89PNG\r\n\x1a\n" or png[16:24] != struct.pack(
            ">II", width, height
        ):
            raise ValueError("Размер изображения не совпал с параметрами задания.")
        digest.update(hashlib.sha256(png).digest())
        expected = parse_action(row, width, height)
        if expected != row or (row["action"] == "stop") != (n == len(lines)):
            raise ValueError("Журнал содержит недопустимые команды.")
        actual = actor(png, request if n == 1 else None)
        if actual != expected:
            if until_difference:
                # Не выдаём снимок результата чужого решения за продолжение
                # новой траектории. Отдельный сеанс потребуется для проверки.
                return {
                    "same_prefix": n - 1,
                    "first_different_observation": n,
                    "original": expected["action"],
                    "replay": {
                        k: v for k, v in actual.items() if k in {"action", "x", "y"}
                    },
                    "prefix_frames_sha256": digest.hexdigest(),
                }
            mismatches.append(n)
    if until_difference:
        return {
            "same_prefix": len(lines),
            "first_different_observation": None,
            "prefix_frames_sha256": digest.hexdigest(),
        }
    return {
        "same_actions": len(lines) - len(mismatches),
        "observations": len(lines),
        "different_steps": mismatches,
        "frames_sha256": digest.hexdigest(),
        "actions_sha256": hashlib.sha256(log).hexdigest(),
        "corrections": actor.observed["correction"],
    }


def diagnose(folder):
    """Первое расхождение с неудачной записью. Не приравнивать к успеху."""
    result = json.loads(read(folder / "Проверка.json"))
    if result["ok"]:
        raise ValueError("Для диагностики остановки нужна неудачная запись.")
    with tempfile.TemporaryDirectory(prefix="office-replay-") as tmp:
        session = Session(Path(tmp), result["seed"], defer_review=True)
        request = session.case.brief + FINISH
    return {
        "scope": "Повтор только до первого изменённого решения. Исходная запись была неудачной.",
        "recorded_os": result["system"],
        "recorded_browser": result["browser"],
        "seed": result["seed"],
        "width": result["width"],
        "height": result["height"],
        "policy_stop": result["policy_stop"],
        "original_checks_passed": sum(result["checks"].values()),
        **replay(folder, result, request, until_difference=True),
    }


def run(folder, *, check_office=False):
    result = json.loads(read(folder / "Проверка.json"))
    if (
        not result["ok"]
        or result["checks"] != dict.fromkeys(LABELS, True)
        or not result["download_verified"]
        or not result["reviewed"]
    ):
        raise ValueError("Требуется полная успешная учебная запись.")
    with tempfile.TemporaryDirectory(prefix="office-compat-") as tmp:
        root = Path(tmp).absolute()
        session = Session(root, result["seed"], defer_review=True)
        files, rows, heading, artifacts = verify_files(folder, session, result)
        follow = replay(folder, result, session.case.brief + FINISH)
        report = {
            "scope": "Учебное задание. Повтор сохранённых кадров без ввода в приложения. Отдельная проверка канала дочернего процесса. По выбору проверяется экспорт через LibreOffice без интерфейса.",
            "platform": platform.system(),
            "python": platform.python_version(),
            "pipe_echo": verify_pipe(),
            "recorded_os": result["system"],
            "recorded_browser": result["browser"],
            **{
                name: result[name]
                for name in (
                    "seed",
                    "width",
                    "height",
                    "theme",
                    "layout",
                    "visible",
                    "injected_typo",
                    "actions",
                    "download_sha256",
                )
            },
            "artifacts": {
                name: hashlib.sha256(blob).hexdigest()
                for name, blob in artifacts.items()
            },
            "same_container_bytes": files == artifacts,
            "report_on_disk": (folder / "Итоги" / REPORT).is_file(),
            "passed_checks": len(result["checks"]),
            **follow,
        }
        if check_office:
            report["libreoffice"] = libreoffice(root, files, rows, heading)
        report["ok"] = not follow["different_steps"] and follow[
            "corrections"
        ] == result["observed"].get("correction", 0)
        return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--libreoffice", action="store_true")
    modes.add_argument(
        "--diagnose",
        action="store_true",
        help="Проверить только префикс неудачной записи.",
    )
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = (
        diagnose(args.folder)
        if args.diagnose
        else run(args.folder, check_office=args.libreoffice)
    )
    text = json.dumps(report, ensure_ascii=False, indent=2)
    with args.out.open("x", encoding="utf8") as saved:
        saved.write(text + "\n")
    print(text)
    return 0 if args.diagnose else int(not report["ok"])


if __name__ == "__main__":
    raise SystemExit(main())
