"""Учебная книга в настоящем окне Calc на одноразовом Windows runner."""

from __future__ import annotations

import io
import json
import os
import secrets
import shutil
import subprocess
import tempfile
import threading
import time
import zipfile
from contextlib import contextmanager
from pathlib import Path
from xml.etree import ElementTree as ET

import cv2
import numpy as np

from bench.office_calc import Calc, collect, imported, patch, snapshot
from bench.office_web.artifacts import workbook
from shira.calc_view import Unreadable, View, indices

# Модифицируется только новый профиль Calc внутри рабочего каталога прогона.
# Одиночная F3 не требует системных клавиш-модификаторов и не используется
# таблицей. Обрабатывает её сам Calc, как и набор цифр.
PROFILE = """<?xml version="1.0" encoding="UTF-8"?>
<oor:items xmlns:oor="http://openoffice.org/2001/registry">
<item oor:path="/org.openoffice.Setup/Product"><prop oor:name="ooSetupLastVersion" oor:op="fuse"><value>26.8</value></prop></item>
<item oor:path="/org.openoffice.Office.Common/Misc">
<prop oor:name="ShowTipOfTheDay" oor:op="fuse"><value>false</value></prop>
<prop oor:name="CrashReport" oor:op="fuse"><value>false</value></prop>
</item>
<item oor:path="/org.openoffice.Office.Common/VCL"><prop oor:name="UseSkia" oor:op="fuse"><value>false</value></prop></item>
<item oor:path="/org.openoffice.Office.Common/Save/Document"><prop oor:name="WarnAlienFormat" oor:op="fuse"><value>false</value></prop></item>
<item oor:path="/org.openoffice.Office.Accelerators/PrimaryKeys/Global">
<node oor:name="F3" oor:op="replace"><prop oor:name="Command" oor:op="fuse"><value xml:lang="en-US">.uno:Save</value></prop></node>
</item>
</oor:items>
"""


def layout(book, zoom):
    """Изменяем только отображение нашей синтетической книги."""
    if type(zoom) is not int or not 100 <= zoom <= 140:
        raise ValueError("Неожиданный масштаб.")
    raw = io.BytesIO()
    with zipfile.ZipFile(io.BytesIO(book)) as src, zipfile.ZipFile(raw, "w") as dest:
        for name in src.namelist():
            data = src.read(name)
            if name == "xl/worksheets/sheet1.xml":
                xml = ET.fromstring(data)
                view = xml.find("./{*}sheetViews/{*}sheetView")
                for pane in list(view):
                    view.remove(pane)
                view.set("zoomScale", str(zoom))
                view.set("zoomScaleNormal", str(zoom))
                data = ET.tostring(xml, encoding="utf-8", xml_declaration=True)
            dest.writestr(
                zipfile.ZipInfo(name, (2028, 1, 1, 0, 0, 0)),
                data,
                compress_type=zipfile.ZIP_DEFLATED,
            )
    return raw.getvalue()


def find_probe(frame):
    """Только для теста транспорта на трёхстрочном листе с пустым B3."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    h, _w = gray.shape
    mid = (gray < 247) & (gray > 130)
    xlines = indices(mid[int(h * 0.44) : h - 88].mean(0) > 0.72)
    trails = []
    for j in range(len(xlines) - 3):
        lines = xlines[j : j + 4]
        width = round(np.diff(lines).mean())
        start = lines[0] - width
        if 110 <= width <= 245 and np.ptp(np.diff(lines)) < 4 and 20 <= start <= 110:
            trails.append((start, width, lines))
    if len(trails) != 1:
        raise ValueError(f"Неуверенные границы столбцов {xlines[:12]}.")
    left, dx, lines = trails[0]
    ylines = indices(mid[:, left + 8 : lines[3] - 4].mean(1) > 0.85)
    answers = []
    for j in range(len(ylines) - 5):
        ys = ylines[j : j + 6]
        dy = round(np.diff(ys).mean())
        if ys[0] < 100 or not 14 <= dy <= 38 or np.ptp(np.diff(ys)) > 2:
            continue
        # Ищем снизу последнюю заполненную строку. B3 пустая, A3, C3 и D3
        # содержат видимые знаки. Следующие две строки целиком пустые.
        ink = gray[ys[0] + 2 : ys[1] - 1] < 140
        flags = tuple(
            bool(ink[:, left + i * dx + 4 : left + (i + 1) * dx - 2].sum() > 9)
            for i in range(4)
        )
        if flags != (True, False, True, True):
            continue
        if (gray[ys[1] + 1 : ys[3] - 1, left + 4 : lines[3] - 2] < 120).any():
            continue
        answers.append(((lines[0] + lines[1]) // 2, (ys[0] + ys[1]) // 2))
    if len(answers) != 1:
        raise ValueError(f"Неуверенные строки {ylines[:20]}, столбцы {lines}.")
    return answers[0]


def spread(image):
    # Общая дисперсия по BGR через дисперсии каналов. Не строим
    # временный массив float64 размером со снимок.
    means, sigmas = cv2.meanStdDev(image)
    return float(np.sqrt(np.mean(sigmas**2) + np.var(means)))


def painted(image):
    """Лист с сеткой и видимыми заголовками, без распознавания заданных значений."""
    try:
        view = View.locate(image)
    except Unreadable:
        return None
    for i in range(4):
        l, t, r, b = view.grid.rect(0, i)
        if (image[t + 2 : b - 2, l + 3 : r - (b - t) - 2, 2] < 160).sum() < 12:
            return None
    return view.page(image, stabilize=True)


class Deadline:
    """Общий срок и срок отдельного вызова на случай блокировки ReadFile."""

    def __init__(self, process, *, lifetime=900.0, grace=60.0):
        self.process = process
        self.start = time.monotonic()
        self.total = self.start + lifetime
        self.grace = grace
        self.stopped = threading.Event()
        self.thread = threading.Thread(target=self.watch, daemon=True)
        self.step("запуск транспорта")

    def step(self, label):
        now = time.monotonic()
        self.current = (label, min(self.total, now + self.grace))
        print(f"[{now - self.start:6.2f} с] {label}", flush=True)

    def watch(self):
        while not self.stopped.wait(min(0.4, self.grace / 8)):
            stage, end = self.current
            if time.monotonic() >= end:
                print(f"Превышен срок ожидания на этапе «{stage}».", flush=True)
                if self.process.poll() is None:
                    self.process.kill()
                return

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *error):
        self.stopped.set()
        self.thread.join(timeout=2)


class Window(Calc):
    deadline: Deadline
    token: str
    method: int = 0
    zoom: int = 125
    dirty: bool = False
    opening: bool = False
    opening_extra: int = 0
    reopen: bytes | None = None
    source: bytes
    path: Path

    def send(self, text):
        if text != "quit":
            self.deadline.step(f"окно {self.episode} · {text.split()[0]}")
        super().send(text)

    def read(self, count):
        # Отдельный двоичный канал с одним читателем. При зависании
        # Deadline завершит рабочий процесс и тем самым прервёт os.read.
        chunks = bytearray()
        while len(chunks) < count:
            part = os.read(self.process.stdout.fileno(), count - len(chunks))
            if not part:
                raise RuntimeError("Прервался двоичный канал окна Calc.")
            chunks.extend(part)
        return chunks

    def generated(self, document, scale):
        self.episode += 1
        self.path = self.root / f"Shiro-{self.token}-{self.episode}.xlsx"
        self.dirty = False
        self.source = (
            document
            if self.reopen is not None and self.reopen == document
            else layout(document, self.zoom)
        )
        self.reopen = None
        with self.path.open("xb") as f:
            f.write(self.source)
        folder = self.root / f"p{self.episode}" / "user"
        folder.mkdir(parents=True, exist_ok=False)
        (folder / "registrymodifications.xcu").write_text(PROFILE, encoding="utf8")
        self.accept(f"open {self.episode}")
        self.opening = True
        self.opening_extra = 0

    def capture(self, method):
        self.send(f"frame {method}")
        kind, w, h, valid = self.line().split()
        w, h = int(w), int(h)
        if kind != "FRAME" or not 640 <= w <= 4096 or not 390 <= h <= 2160:
            raise RuntimeError("Размер окна вне ожидаемых границ.")
        raw = np.frombuffer(self.read(w * h * 4), np.uint8).reshape(h, w, 4)
        return cv2.cvtColor(raw, cv2.COLOR_BGRA2BGR), int(valid)

    def first_frame(self, *, timeout=4.0, interval=0.06):
        """Не допускаем событий ввода, пока таблица не отрисована дважды."""
        stop = time.monotonic() + timeout
        last = None
        while True:
            image, ok = self.capture(self.method)
            page = painted(image) if ok and spread(image) >= 3 else None
            if page is not None and last is not None and np.array_equal(page, last):
                self.opening = False
                return image
            if time.monotonic() >= stop:
                raise TimeoutError("Calc не отрисовал устойчивый лист после открытия.")
            self.opening_extra += 1
            last = page
            time.sleep(interval)

    def frame(self):
        if self.opening:
            return self.first_frame()
        image, ok = self.capture(self.method)
        if not ok or spread(image) < 3:
            raise RuntimeError("Не удалось получить пиксели Calc.")
        return image

    def click(self, x, y):
        if type(x) is not int or type(y) is not int or x < 12 or y < 100:
            raise ValueError("Нужна точка на листе.")
        self.accept(f"click {x} {y}")

    def type(self, number):
        super().type(number)
        self.dirty = True

    def cancel(self):
        if not self.dirty:
            raise ValueError("Нет предыдущего ввода.")
        self.accept("cancel")

    def settled(self, previous, *, timeout=2.0, interval=0.012):
        return super().settled(previous, timeout=timeout, interval=interval)

    def unchanged(self):
        if self.path.is_symlink() or self.path.read_bytes() != self.source:
            raise ValueError("Файл изменился без команды сохранения.")
        return self.source

    def save(self):
        if not self.dirty:
            return self.unchanged()
        self.accept("save")
        expiry = time.monotonic() + 3.5
        while time.monotonic() < expiry:
            try:
                if self.path.is_symlink() or self.path.stat().st_size > 65536:
                    raise ValueError("Недопустимый выходной файл.")
                raw = self.path.read_bytes()
                if raw != self.source:
                    imported(raw)
                    self.reopen = raw
                    return raw
            except (OSError, zipfile.BadZipFile, ET.ParseError):
                pass
            time.sleep(0.1)
        raise TimeoutError("На диске нет новой книги после F3.")


@contextmanager
def isolated():
    if os.name != "nt" or os.environ.get("GITHUB_ACTIONS") != "true":
        raise RuntimeError("Только ручное испытание на одноразовой Windows.")
    root_ci = Path(os.environ["RUNNER_TEMP"]).resolve(strict=True)
    program = Path(os.environ["CALC_PROGRAM"]).resolve(strict=True)
    if program != root_ci / "shiro-libreoffice/unpacked/office/program":
        raise ValueError("Нужен проверенный временный пакет LibreOffice.")
    compiler = shutil.which("x86_64-w64-mingw32-g++") or shutil.which("g++")
    if not compiler:
        raise RuntimeError("Требуется MinGW.")
    print("Собираю мост окна Calc.", flush=True)
    with tempfile.TemporaryDirectory(
        prefix="calc-window-", dir=root_ci, ignore_cleanup_errors=True
    ) as directory:
        root = Path(directory)
        exe = root / "bridge.exe"
        subprocess.run(
            [
                compiler,
                "-std=c++17",
                "-Wall",
                "-Wextra",
                "-O2",
                "-static",
                "-municode",
                "-o",
                str(exe),
                str(Path(__file__).with_suffix(".cpp")),
                "-luser32",
                "-lgdi32",
                "-lshlwapi",
            ],
            check=True,
            timeout=90,
        )
        print("Мост готов. Запускаю процесс.", flush=True)
        token = secrets.token_hex(6)
        for place in ("Roaming", "Local"):
            (root / place).mkdir()
        system = Path(os.environ["SystemRoot"])
        env = {
            "GITHUB_ACTIONS": "true",
            "SystemRoot": str(system),
            "WINDIR": str(system),
            "PATH": os.pathsep.join(map(str, (program, system / "System32", system))),
            "TEMP": str(root),
            "TMP": str(root),
            "USERPROFILE": str(root),
            "APPDATA": str(root / "Roaming"),
            "LOCALAPPDATA": str(root / "Local"),
            "OMP_NUM_THREADS": "1",
            "SAL_DISABLESKIA": "1",
        }
        with (
            subprocess.Popen(
                [str(exe), str(program), token],
                creationflags=subprocess.CREATE_NO_WINDOW,
                cwd=root,
                env=env,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                bufsize=0,
            ) as process,
            Deadline(process) as deadline,
        ):
            app = Window(root, process)
            app.deadline = deadline
            app.token = token
            try:
                if app.line() != "READY":
                    raise RuntimeError("Ошибка запуска.")
                yield app
            finally:
                if process.poll() is None:
                    try:
                        app.send("quit")
                        process.wait(timeout=5)
                    except (OSError, subprocess.TimeoutExpired):
                        process.kill()
                        process.wait(timeout=10)


def probe(app, folder, log):
    source = workbook("team", [("Линия", 14, 376, 17221)])
    app.generated(patch(source, {"B3": None}), 12)
    log["opened"] = True
    log["captures"] = []
    candidates = []
    for method in (0, 1):
        image, flag = app.capture(method)
        snapshot(folder, f"method-{method}.png", image)
        std = spread(image)
        log["captures"].append(
            {"flag": flag, "std": round(std, 3), "shape": image.shape}
        )
        if flag and std >= 3:
            candidates.append(method)
    if not candidates:
        raise RuntimeError("Клиентская область пуста в обоих режимах PrintWindow.")
    app.method = candidates[0]
    log["method"] = app.method
    time.sleep(0.35)
    image = app.frame()
    snapshot(folder, "before.png", image)
    x, y = find_probe(image)
    log["click"] = [x, y]
    app.click(x, y)
    snapshot(folder, "click.png", app.frame())
    app.type(14)
    snapshot(folder, "typed.png", app.frame())
    try:
        actual = app.save()
    finally:
        snapshot(folder, "after.png", app.frame())
    (folder / "output.xlsx").write_bytes(actual)
    expected = {
        "A1": "Бригада",
        "B1": "Заказов",
        "C1": "Объём",
        "D1": "Сумма, ₽",
        "A2": "Линия",
        "B2": 14,
        "C2": 376,
        "D2": 17221,
        "A3": "Итого",
        "B3": 14,
        "C3": 376,
        "D3": 17221,
    }
    log["saved"] = True
    log["ok"] = imported(actual) == expected


def main():
    cv2.setNumThreads(1)
    print("Проверяю отдельное окно и собираю 52 независимые книги.", flush=True)
    folder = Path("staging/calc/window")
    folder.mkdir(parents=True, exist_ok=False)
    log = {"opened": False, "saved": False, "ok": False}

    def report():
        data = json.dumps(log, ensure_ascii=False, indent=2)
        print(data, flush=True)
        (folder / "probe.json").write_text(data + "\n", encoding="utf8")

    try:
        with isolated() as app:
            try:
                probe(app, folder, log)
            except (ValueError, RuntimeError, OSError) as e:
                log["error"] = str(e)
            report()
            if "method" in log and app.process.poll() is None:
                collect(app, folder / "train", 5039187, 40)
                collect(app, folder / "dev", 1295493, 12)
                log["calibration"] = 52
    finally:
        report()
    raise SystemExit(int(not log["ok"]))


if __name__ == "__main__":
    main()
