"""Повтор действий Edge и клиента по экранным кадрам, времени и реальному PCM."""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
from PIL import Image, ImageDraw

from bench.office_clarify_movie import line_block
from bench.office_request_movie import (
    BG,
    FPS,
    GREEN,
    GREY,
    LINE,
    PEACH,
    RATE,
    VIOLET,
    WHITE,
    H,
    W,
    place,
    save_video,
    sec,
    write,
)

from . import bundle, feedback, grid_client
from .client import BOOK, DRAFT, GROUP, RESULT


@dataclass(frozen=True)
class Shot:
    key: str
    title: str
    explanation: str
    length: float
    audio: str = ""
    button: str = ""
    warning: bool = False


CHAIN = [
    Shot(
        "edge0",
        "Найди заявку 003291",
        "В реестре несколько одинаковых сумм. Ши́ро ищет пересечение номера и столбца «Итого».",
        3.5,
    ),
    Shot(
        "edge1",
        "Лишняя копейка",
        "В карточке 750,51 ₽. В реестре было 750,50 ₽. Ши́ро выбирает «Назад» и читает реестр заново.",
        3.5,
        warning=True,
    ),
    Shot(
        "edge2",
        "Строки поменялись",
        "Прежняя точка больше не подходит. Номер и заголовок найдены на новом кадре.",
        2.8,
    ),
    Shot(
        "edge3",
        "Теперь совпало",
        "И номер, и сумма совпали. Ши́ро нажимает «Скачать». Содержимое файла проверяется отдельно.",
        2.8,
    ),
    Shot(
        "request",
        "Два столбца из CSV",
        "В клиенте открыта выгрузка из Edge. Нужно найти столбцы, где пересчитанная сумма не меньше 750,50 ₽.",
        2.9,
        button="Открыть и сверить по окну",
    ),
    Shot(
        "selected",
        "Выбор по экрану",
        "Клиент прочитал форму и отметил два поля. Оператор подтверждает сохранение новой книги.",
        2.6,
        button="Сохранить новый XLSX",
    ),
    Shot(
        "book",
        "Книга сохранена",
        "Исходная таблица осталась без изменений. Номер заявки теперь поступит голосом.",
        2.1,
        "book",
    ),
    Shot(
        "armed",
        "Запрос голосом",
        "Номер и заголовок вводятся одной фразой. В этом тесте звук подаётся порциями по 32 мс.",
        4.7,
        "input",
    ),
    Shot(
        "suggested",
        "Нули на месте",
        "Пока оператор не проверит предложение, Ши́ро не подставляет поля и не принимает снимок.",
        3.4,
        button="Подставить поля",
    ),
    Shot(
        "duplicate",
        "Два одинаковых номера",
        "На снимке две строки с номером 003291. Ши́ро не выбирает сумму наугад.",
        2.8,
        "duplicate",
        warning=True,
    ),
    Shot(
        "difference",
        "750,51 ₽ вместо 750,50 ₽",
        "Следующий снимок однозначный, но на копейку расходится с книгой. Увидеть разницу можно под суммой.",
        3.0,
        "difference",
        warning=True,
    ),
    Shot(
        "guard",
        "Черновик заблокирован",
        "Попытка подготовить письмо не прошла. Ши́ро ждёт повторной проверки.",
        2.6,
        warning=True,
    ),
    Shot(
        "edited",
        "Изменилась одна цифра",
        "В поле 003297. Старый результат исчез. При возврате исходного номера потребуется новый кадр.",
        2.6,
        warning=True,
    ),
    Shot(
        "external",
        "Окно другой программы",
        "Отдельный процесс Win32 с учебным журналом. Клиенту доступны пиксели одного окна. Ввод в нём запрещён.",
        3.2,
    ),
    Shot(
        "window",
        "Проверка по трём фрагментам",
        "Найдены номер 003291, «Итого» и 750,50 рубля. Валюта совпала. Содержимое окна не изменилось.",
        3.2,
        "matched",
    ),
    Shot(
        "letter",
        "В письме только сводка",
        "Вложение проверено независимо. В нём нет исходной таблицы, кода заявки и данных снимка.",
        2.8,
        button="Сохранить черновик EML",
    ),
    Shot(
        "saved",
        "Без отправки",
        "Сохранены новая книга и черновик EML без адресатов. Исходная выгрузка сверена побайтно.",
        2.8,
        "saved",
    ),
]


class Recording:
    def __init__(self, folder, *, local=False):
        self.folder = folder
        self.base = folder / "browser" / "00"
        self.web = json.loads(bundle.read(self.base / "browser.json"))
        saved = json.loads(bundle.read(folder / "verified.json"))
        live = grid_client.verify(folder, saved["seed"], saved["browser"]["series"])
        if live != saved or local == live["session"]["win32"]:
            raise ValueError("Не та проверка")
        self.local = local
        self.report = live
        self.trace = json.loads(bundle.read(folder / "route.json"))
        self.address = live["session"]["address"]
        self.commands = []
        self.sounds = {}
        self.frames = {}
        for entry in self.trace["events"]:
            k, detail = entry["kind"], entry["detail"]
            if k == "frame":
                self.frames[detail["stage"]] = (entry["ms"], folder / detail["file"])
            elif k == "spoken":
                self.sounds[detail["stage"]] = detail
            elif k == "driver":
                self.commands.append(
                    (detail["label"], entry["ms"], (detail["x"], detail["y"]))
                )
        if not local:
            self.frames["external"] = (
                self.frames["attached"][0],
                folder / "window.png",
            )
        self.slides = [
            shot for shot in CHAIN if not (local and shot.key in ("external", "window"))
        ]
        steps = self.web["steps"]
        if any(e["click_ms"] is None for e in steps) or len(steps) != 4:
            raise ValueError("Для этого монтажа нужно четыре решения без смены кадра")
        for i, step in enumerate(steps):
            self.frames["edge" + str(i)] = (step["click_ms"], self.base / step["frame"])
        self.count = []
        self.parts = []
        self.delays = []
        for shot in self.slides:
            part = np.empty(0, "<i2")
            delay = 0
            if shot.audio == "input":
                part = feedback.packet(self.address)
                delay = int(0.256 * RATE)
            elif shot.audio:
                raw = bundle.read(folder / "voice" / (shot.audio + ".pcm"))
                part = np.frombuffer(raw, "<i2")
                delay = round(self.sounds[shot.audio]["callback_ms"] * RATE / 1000)
            self.parts.append(part)
            self.delays.append(delay)
            self.count.append(
                math.ceil(FPS * max(shot.length, (delay + len(part)) / RATE + 0.45))
            )

    def mix(self, dest):
        signal = np.zeros(sum(self.count) * RATE // FPS, "<i2")
        for i, part in enumerate(self.parts):
            t = sum(self.count[:i]) * RATE // FPS + self.delays[i]
            signal[t : t + len(part)] = part
        feedback.pack(signal, dest)

    def draw(self, i, pct):
        shot = self.slides[i]
        ms, file = self.frames[shot.key]
        browser = shot.key.startswith("edge")
        ink = PEACH if shot.warning else VIOLET if shot.audio == "input" else GREEN
        im = Image.new("RGB", (W, H), BG)
        d = ImageDraw.Draw(im)
        write(d, 44, 34, "ШИ́РО     /     РЕЕСТР", 25, GREEN)
        write(d, 468, 39, f"{i + 1:02}   /   {len(self.slides):02}", 21, GREY)
        right = 575
        d.line((44, 89, right, 89), LINE, 5)
        d.line(
            (
                44,
                89,
                44
                + round(
                    (right - 44)
                    * (sum(self.count[:i]) + pct * self.count[i])
                    / sum(self.count)
                ),
                89,
            ),
            ink,
            5,
        )
        write(
            d,
            44,
            122,
            ("Edge" if browser else "Клиент Rust") + "      + " + sec(ms),
            21,
            GREY,
        )
        end = line_block(d, 44, 179, shot.title, 605, 36, ink, True)
        end = line_block(d, 44, end + 18, shot.explanation, 590, 26, WHITE)
        if end > 508:
            raise ValueError(shot.title)
        now = round(self.count[i] * pct * RATE / FPS)
        if browser:
            step = self.web["steps"][int(shot.key[-1])]
            pred = step["proposal"]
            point = pred["point"] if 0.48 < pct < 0.95 else None
            x1, y1, x2, y2 = map(round, pred["bounds"])
            write(d, 44, 526, "Фрагмент того же кадра", 22, GREY)
            d.rounded_rectangle((43, 566, 451, 701), 12, fill=LINE)
            place(im, 50, 574, file, (x1 - 5, y1 - 5, x2 + 5, y2 + 5), area=(394, 118))
            d.line((270, 694, 327, 694), ink, 4)
            write(
                d, 44, 728, f"Решение по кадру за {step['vision_ms']:.0f} мс", 22, WHITE
            )
            w, h = self.web["size"]
            d.rounded_rectangle((618, 62, 1571, 838), 12, fill=LINE)
            place(im, 626, 72, file, (0, 0, w, h), point, ink, (936, 720))
            call = (
                "Открыть строку",
                "Вернуться к списку",
                "Открыть строку",
                "Скачать CSV",
            )[int(shot.key[-1])]
            write(d, 658, 779, call, 27, ink)
            write(
                d,
                1222,
                780,
                f"Точка   {pred['point'][0]} × {pred['point'][1]}",
                23,
                WHITE,
            )
        else:
            point = None
            if shot.button:
                _, _, pos = min(
                    (abs(t - ms), t, p)
                    for label, t, p in self.commands
                    if label == shot.button
                )
                if 0.48 < pct < 0.95:
                    point = pos
            d.rounded_rectangle((643, 25, 1551, 873), 10, fill=LINE)
            with Image.open(file) as picture:
                crop = (0, 0, *picture.size)
            place(im, 651, 33, file, crop, point, ink, (892, 832))
            if shot.audio:
                if shot.audio == "input":
                    label = "Учебная запись cl15"
                    phrase = "Номер ноль ноль три два девять один, столбец итого"
                    footer = "T-One   ·   16 кГц   ·   потоковый ввод"
                else:
                    v = self.sounds[shot.audio]
                    label = "Ответ Ши́ро по событию"
                    phrase = v["text"].rstrip(".")
                    footer = f"Первый блок звука через {v['callback_ms']:.0f} мс"
                write(d, 44, 504, label, 22, ink)
                y = line_block(d, 44, 550, "«" + phrase + "»", 595, 24, WHITE, True)
                if y > 634:
                    raise ValueError("Слишком длинная фраза")
                feedback.Movie.bars(d, self.parts[i], now - self.delays[i], ink)
                write(d, 44, 726, footer, 21, GREY)
            elif shot.button:
                write(d, 44, 545, "Подтверждение в тесте", 22, GREY)
                line_block(d, 44, 588, "«" + shot.button + "»", 594, 30, WHITE, True)
                if shot.key == "suggested":
                    wait = self.address["after_pcm_ms"]
                    write(d, 44, 717, f"После конца записи    {wait} мс", 23, VIOLET)
            else:
                note = {
                    "external": "Один снимок через F8",
                    "guard": "Отправка не запускалась",
                    "edited": "Старая сверка аннулирована",
                }[shot.key]
                line_block(d, 44, 595, note, 575, 27, ink, True)
        write(
            d,
            44,
            790,
            "Локальная проба Linux"
            if self.local
            else "Windows Server 2025   ·   учебная задача",
            21,
            WHITE,
            False,
        )
        write(
            d,
            44,
            824,
            "Монтаж из кадров двух этапов. Время указано отдельно.",
            18,
            GREY,
            False,
        )
        write(
            d,
            44,
            858,
            "Кольцо показывает щелчок Ши́ро."
            if browser
            else "Подтверждения выполняет тестовый драйвер.",
            18,
            GREY,
            False,
        )
        return im

    def render(self, path, dry):
        keep = {
            "edge1": "cent",
            "edge2": "return",
            "suggested": "number",
            "difference": "difference",
            "window": "win32",
            "saved": "draft",
        }
        for i, shot in enumerate(self.slides):
            frame = self.draw(i, 0.68)
            if shot.key in keep or dry:
                label = keep.get(shot.key, shot.key)
                dest = path.with_name(path.name + "-" + label + ".png")
                if dest.exists():
                    raise FileExistsError(dest)
                frame.save(dest)
        if dry:
            return
        if self.local:
            raise ValueError("Нужен проверенный запуск Windows")
        with ZipFile(path.with_suffix(".zip"), "x", compression=ZIP_DEFLATED) as z:
            group = self.folder / GROUP
            z.write(self.base / "table.csv", "Выдача.csv")
            for name in (BOOK, DRAFT):
                z.write(group / RESULT / name, name)
            z.writestr(
                "Описание.txt",
                (
                    "Учебные материалы. Суммы и номера вымышлены.\\n"
                    "Выдача.csv — результат кликов в закрытом Edge.\\n"
                    "Сверка.xlsx — сохранённая клиентом книга с пересчётом.\\n"
                    "EML — черновик без адресатов. Вложена только сводка.\\n"
                    "Снимки, команды и номер заявки во вложение не входят.\\n"
                )
                .replace("\\n", "\r\n")
                .encode("utf-8-sig"),
            )
            z.write(self.folder / "verified.json", "Проверка.json")
        save_video(
            self,
            self,
            path,
            audio=lambda m, d: m.mix(d),
            sizes=self.count,
            render=lambda m, i, p: m.draw(i, p),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("path", type=Path)
    p.add_argument("--dry", action="store_true")
    p.add_argument("--local", action="store_true")
    a = p.parse_args()
    Recording(a.folder, local=a.local).render(a.path, a.dry)
