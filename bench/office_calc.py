"""Изолированный Calc. Протокол видит только кадры, клики и набор цифр."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import random
import select
import shutil
import subprocess
import tempfile
import time
import zipfile
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from xml.etree import ElementTree as ET

import cv2
import numpy as np

from bench.office_web.artifacts import workbook
from bench.office_web.records import TEAMS, ZONES

SIZE = (480, 1200, 4)
SCALES = (10, 11, 12, 13, 14)
HEADERS = (
    "LibreOfficeKit.h",
    "LibreOfficeKitTypes.h",
    "LibreOfficeKitInit.h",
    "LibreOfficeKitEnums.h",
)
MAX_BYTES = 65536


def header_hashes(folder):
    return {
        name: hashlib.sha256((folder / name).read_bytes()).hexdigest()
        for name in HEADERS
    }


def build(directory, headers):
    windows = os.name == "nt"
    dest = directory / ("office-calc.exe" if windows else "office-calc")
    compiler = (
        shutil.which("x86_64-w64-mingw32-g++") if windows else None
    ) or shutil.which("g++")
    if not compiler:
        raise RuntimeError("Нужен g++ с поддержкой C++17.")
    source = Path(__file__).with_suffix(".cpp")
    subprocess.run(
        [
            compiler,
            "-std=c++17",
            "-Wall",
            "-Wextra",
            "-O2",
            "-I",
            str(headers),
            str(source),
            *(["-static", "-municode", "-luser32", "-lole32"] if windows else ["-ldl"]),
            "-o",
            str(dest),
        ],
        check=True,
        timeout=120,
    )
    return dest


def await_data(stream, stop):
    if os.name != "nt":
        return bool(select.select([stream], [], [], max(0, stop - time.monotonic()))[0])
    # В Windows select работает только с сокетами. Канал у этого процесса
    # анонимный, с одним читателем. В общий ввод Windows не обращаемся.
    import ctypes
    import msvcrt
    from ctypes import wintypes

    pipe = wintypes.HANDLE(msvcrt.get_osfhandle(stream))
    available = wintypes.DWORD()
    peek = ctypes.windll.kernel32.PeekNamedPipe
    while time.monotonic() < stop:
        if not peek(pipe, None, 0, None, ctypes.byref(available), None):
            raise RuntimeError("Закрылся канал процесса Calc.")
        if available.value:
            return True
        time.sleep(0.001)
    return False


@dataclass
class Calc:
    root: Path
    process: subprocess.Popen
    episode: int = -1

    def send(self, text):
        self.process.stdin.write((text + "\n").encode("ascii"))
        self.process.stdin.flush()

    def read(self, count):
        stop = time.monotonic() + (55 if os.name == "nt" else 180)
        buffer = bytearray()
        stream = self.process.stdout.fileno()
        while len(buffer) < count:
            if not await_data(stream, stop):
                raise RuntimeError("Истекло время ответа Calc.")
            chunk = os.read(stream, count - len(buffer))
            if not chunk:
                raise RuntimeError("Дочерний процесс Calc остановился.")
            buffer.extend(chunk)
        return buffer

    def line(self):
        output = bytearray()
        for _ in range(8192):
            c = self.read(1)
            if c == b"\n":
                return output.decode("utf8")
            output.extend(c)
        raise RuntimeError("Недопустимый ответ Calc.")

    def accept(self, command):
        self.send(command)
        if self.line() != "OK":
            raise RuntimeError("Calc не подтвердил команду.")

    def generated(self, document, scale):
        self.episode += 1
        path = self.root / f"input-{self.episode}.xlsx"
        with path.open("xb") as f:
            f.write(document)
        self.accept(f"open {self.episode} {scale}")

    def frame(self):
        self.send("frame")
        mode = self.line()
        if mode not in {"RGBA", "BGRA"}:
            raise RuntimeError("Неизвестный формат изображения Calc.")
        rgb = np.frombuffer(self.read(SIZE[0] * SIZE[1] * 4), np.uint8).reshape(SIZE)
        convert = cv2.COLOR_BGRA2BGR if mode == "BGRA" else cv2.COLOR_RGBA2BGR
        return cv2.cvtColor(rgb, convert)

    def settled(self, previous, *, timeout=0.45, interval=0.008):
        """При вводе paintTile иногда видит первые несколько цифр.

        Наблюдаем цельный кадр дважды, условия остановки зависят только
        от снимков. При тайм-ауте не подаём новый ввод.
        """
        started = time.monotonic()
        prior = None
        count = 0
        while True:
            frame = self.frame()
            count += 1
            if (
                prior is not None
                and np.array_equal(frame, prior)
                and not np.array_equal(frame, previous)
            ):
                return frame, count
            if time.monotonic() - started > timeout:
                raise TimeoutError("Кадр после ввода не стабилизировался.")
            prior = frame
            time.sleep(interval)

    def click(self, x, y):
        if (
            type(x) is not int
            or type(y) is not int
            or not 0 <= x < SIZE[1]
            or not 0 <= y < SIZE[0]
        ):
            raise ValueError("Недопустимая точка в окне Calc.")
        self.accept(f"click {x} {y}")

    def type(self, number):
        if type(number) is not int or not 0 <= number < 1_000_000_000:
            raise ValueError("Допустимы только целые положительные значения и ноль.")
        self.accept(f"type {number}")

    def save(self):
        self.accept("save")
        path = self.root / f"output-{self.episode}.xlsx"
        if not path.is_file() or path.is_symlink() or path.stat().st_size >= MAX_BYTES:
            raise ValueError("Проблема с сохранённой копией книги.")
        return path.read_bytes()


@contextmanager
def isolated(program, headers):
    """Рабочий каталог, профиль и источники созданы отдельно для прогона."""
    cv2.setNumThreads(1)
    program = program.resolve(strict=True)
    headers = headers.resolve(strict=True)
    names = (
        ("mergedlo.dll", "sofficeapp.dll")
        if os.name == "nt"
        else ("libsofficeapp.so", "libmergedlo.so")
    )
    if not any((program / name).is_file() for name in names):
        raise ValueError("Укажи каталог program установленной LibreOffice.")
    with tempfile.TemporaryDirectory(
        prefix="office-calc-", ignore_cleanup_errors=os.name == "nt"
    ) as directory:
        root = Path(directory).resolve()
        exe = build(root, headers)
        env = {
            "HOME": str(root),
            "PATH": os.defpath,
            "LANG": "C.UTF-8",
            "TMPDIR": str(root),
            "OMP_NUM_THREADS": "1",
            "SAL_USE_VCLPLUGIN": "svp",
            "LD_LIBRARY_PATH": str(program),
        }
        if os.name == "nt":
            system = Path(os.environ["SystemRoot"])
            local = root / "Local"
            roaming = root / "Roaming"
            local.mkdir()
            roaming.mkdir()
            env = {
                "SystemRoot": str(system),
                "WINDIR": str(system),
                "PATH": os.pathsep.join(
                    map(str, (program, system / "System32", system))
                ),
                "TEMP": str(root),
                "TMP": str(root),
                "USERPROFILE": str(root),
                "APPDATA": str(roaming),
                "LOCALAPPDATA": str(local),
                "OMP_NUM_THREADS": "1",
                "SAL_DISABLESKIA": "1",
            }
            mode = os.environ.get("SHIRO_CALC_LOOP", "standard")
            if mode in ("direct", "poll"):
                env["SAL_LOK_OPTIONS"] = "unipoll"
            env["SHIRO_CALC_LOOP"] = mode
            if os.environ.get("SHIRO_CALC_TRACE") == "1":
                env["SHIRO_CALC_TRACE"] = "1"
        with subprocess.Popen(
            [str(exe), str(program)],
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
            cwd=root,
            env=env,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            bufsize=0,
        ) as process:
            app = Calc(root, process)
            try:
                line = app.line()
                if not line.startswith("READY "):
                    raise RuntimeError("Calc не загрузился.")
                version = json.loads(line[6:])
                yield app, version
            finally:
                if process.poll() is None:
                    try:
                        app.send("quit")
                        process.wait(timeout=4)
                    except (OSError, subprocess.TimeoutExpired):
                        process.kill()
                        process.wait(timeout=10)
                if os.name == "nt":
                    print(
                        f"Код выхода процесса Calc {process.wait(timeout=5)}.",
                        flush=True,
                    )
                    # Небольшая задержка после освобождения образа Win32 или
                    # проверки антивирусом. Ошибка удаления не скроет причину.
                    for _ in range(20):
                        try:
                            exe.unlink(missing_ok=True)
                            break
                        except PermissionError:
                            time.sleep(0.1)


def patch(book, addresses, order=(0, 1, 2, 3), bold_from=None):
    """Помехи только для синтетической книги до её открытия."""
    page = "xl/worksheets/sheet1.xml"
    raw = io.BytesIO()
    with zipfile.ZipFile(io.BytesIO(book)) as src, zipfile.ZipFile(raw, "w") as dest:
        for name in src.namelist():
            data = src.read(name)
            if name == page:
                xml = ET.fromstring(data)
                for address, value in addresses.items():
                    cell = xml.find(f".//{{*}}c[@r='{address}']")
                    if cell is None:
                        raise ValueError("В исходной книге нет ячейки.")
                    target = cell.find("{*}v")
                    if value is None:
                        cell.remove(target)
                    else:
                        target.text = str(value)
                if sorted(order) != [0, 1, 2, 3]:
                    raise ValueError("Столбцы должны быть перестановкой A:D.")
                for i, row in enumerate(xml.findall("./{*}sheetData/{*}row"), 1):
                    cells = list(row)
                    row[:] = [cells[j] for j in order]
                    for col, cell in zip("ABCD", row, strict=True):
                        cell.set("r", f"{col}{i}")
                        if (
                            bold_from
                            and i >= bold_from
                            and cell.find("{*}v") is not None
                        ):
                            cell.set("s", "3")
                data = ET.tostring(xml, encoding="utf-8", xml_declaration=True)
            dest.writestr(
                zipfile.ZipInfo(name, (2028, 1, 1, 0, 0, 0)),
                data,
                compress_type=zipfile.ZIP_DEFLATED,
            )
    return raw.getvalue()


def imported(data):
    """После сохранения независимо сверяем лист, включая текст и числовые типы."""
    if len(data) > MAX_BYTES:
        raise ValueError("Недопустимый объём тестовой книги.")
    with zipfile.ZipFile(io.BytesIO(data)) as book:
        if sum(i.file_size for i in book.infolist()) > 750000:
            raise ValueError("Слишком много распакованных данных.")

        def xml(part):
            content = book.read(part)
            if b"<!DOCTYPE" in content or b"<!ENTITY" in content:
                raise ValueError("Неожиданный XML.")
            return ET.fromstring(content)

        strings = (
            [item.findtext("{*}t") for item in xml("xl/sharedStrings.xml")]
            if "xl/sharedStrings.xml" in book.namelist()
            else []
        )
        sheet = xml("xl/worksheets/sheet1.xml")
        out, seen = {}, set()
        for c in sheet.findall("./{*}sheetData/{*}row/{*}c"):
            tag = c.get("r")
            if not tag or tag in seen or c.find("{*}f") is not None:
                raise ValueError("Повторная ячейка или незаявленная формула.")
            seen.add(tag)
            if c.get("t") == "inlineStr":
                text = c.findtext("./{*}is/{*}t")
                if text is None or c.find("{*}v") is not None:
                    raise ValueError("Повреждённая текстовая ячейка.")
                out[tag] = text
                continue
            value = c.findtext("{*}v")
            if not value:
                continue
            if c.get("t") == "s":
                if not value.isdecimal() or int(value) >= len(strings):
                    raise ValueError("Неверный индекс текста.")
                out[tag] = strings[int(value)]
            elif c.get("t", "n") == "n" and value.isdecimal():
                out[tag] = int(value)
            else:
                raise ValueError("Недопустимый тип ячейки.")
        return out


def snapshot(folder, name, image):
    if folder is not None:
        folder.mkdir(exist_ok=True, parents=True)
        with (folder / name).open("xb") as out:
            out.write(cv2.imencode(".png", image)[1].tobytes())


def collect(app, destination, seed, count):
    """Разметка только в тренировочном наборе, отдельно от испытаний."""
    destination.mkdir(parents=True, exist_ok=False)
    rng = random.Random(seed)
    for n in range(count):
        scale = SCALES[n % len(SCALES)]
        lines = []
        for k in range(11):
            digits = []
            for _ in range(3):
                d = rng.randint(1, 6)
                digits.append(rng.randrange(0 if d == 1 else 10 ** (d - 1), 10**d))
            lines.append((rng.choice(TEAMS + ZONES), *digits))
        # Изучаем оба начертания для чисел произвольной длины.
        book = patch(workbook("team", lines), {}, bold_from=8)
        app.generated(book, scale)
        image = app.frame()
        snapshot(destination, f"{n:03d}.png", image)
        totals = tuple(sum(row[j] for row in lines) for j in range(1, 4))
        labels = [row[1:] for row in lines] + [totals]
        (destination / f"{n:03d}.json").write_text(
            json.dumps({"seed": seed, "scale": scale, "values": labels}),
            encoding="utf8",
        )
        if (n + 1) % 10 == 0:
            print(f"Сформировано {n + 1} учебных листов.", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--program", type=Path, required=True)
    p.add_argument("--headers", type=Path, required=True)
    p.add_argument("--collect", type=Path, required=True)
    p.add_argument("--count", type=int, default=40, choices=range(1, 201))
    p.add_argument("--seed", type=int, default=471443)
    args = p.parse_args()
    with isolated(args.program, args.headers) as (app, version):
        print(version, flush=True)
        collect(app, args.collect, args.seed, args.count)


if __name__ == "__main__":
    main()
