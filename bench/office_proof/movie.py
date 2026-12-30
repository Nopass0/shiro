"""Повтор синтетического сеанса по проверенным снимкам. Комментарий добавлен отдельно."""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import math
import wave
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
from PIL import Image, ImageDraw

from bench.office_clarify_movie import clock, line_block, read_audio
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
    write,
)
from bench.office_spoken_eval import ID
from integrations.office.proof import decode, grid

from . import ambiguous, client, layouts
from .client import require

# Независимый монтаж без ускорения голоса. Каждый WAV получается после опыта.
SPEECH = [
    ("picked", 1, 0),
    ("request", 1, 1),
    ("selected", 2, 7),
    ("preview", 1, 2),
    ("cancelled", 2, 0),
    ("checked", 2, 1),
    ("opened", 1, 15),
    ("changed", 2, 2),
    ("blocked", 2, 3),
    ("refused", 2, 4),
    ("extra", 2, 15),
    ("detail", 2, 9),
    ("summary", 0, 0),
]
DETAILS = {
    "picked": (
        "01   /   КНИГА",
        "Склад.xlsx",
        "Вымышленная таблица из выбранной папки. Тест выбирает файл и подтверждает действия.",
    ),
    "request": (
        "02   /   УСЛОВИЕ",
        "От 750,50 ₽",
        "Ши́ро ищет на снимке рублёвые столбцы. Граница включается.",
    ),
    "selected": (
        "03   /   ВЫБОР",
        "Два показателя",
        "По суммам строк выбраны доход и возврат. Расход ниже порога.",
    ),
    "preview": (
        "04   /   РЕЗУЛЬТАТ",
        "Книга и отчёт",
        "Итоги пересчитаны по книге. Для сохранения нового документа нужно отдельное нажатие.",
    ),
    "cancelled": (
        "05   /   ОТМЕНА",
        "Остановлено",
        "Первую попытку прервал тест. Файлы на месте. Сверка не засчитана.",
    ),
    "checked": (
        "06   /   ПОВТОР",
        "6 из 6",
        "Две модели прочитали числа в браузере. Ши́ро сравнила их с итогами по книге.",
    ),
    "opened": (
        "07   /   ПРОСМОТР",
        "750,50 ₽",
        "Дополнительный снимок сводки в браузере. При обычном открытии страницы клиент не делает снимков.",
    ),
    "blocked": (
        "08   /   ПОДМЕНА",
        "Стоп до открытия",
        "Клиент обнаружил изменённый документ при проверке файлов. Старый результат больше не действует.",
    ),
    "refused": (
        "09   /   ПОЧТА",
        "Письмо не создано",
        "Тест попытался перейти к черновику. Исходник и обе копии остались без изменений со стороны Ши́ро.",
    ),
}


def read(path):
    return json.loads(path.read_bytes())


def accent(stage):
    return (
        PEACH
        if stage in {"cancelled", "blocked", "refused", "changed", "detail"}
        else GREEN
    )


class Movie:
    def __init__(self, folder, voices):
        verified = read(folder / "verified.json")
        self.s = client.verify(folder)
        self.extra = layouts.replay(folder / "layouts", verified["layouts"]["seed"])
        require(
            verified == {"client": self.s, "layouts": self.extra},
            "Отчёт не подтверждён",
        )
        self.folder = folder
        record = read(folder / "route.json")
        self.os = (
            "Windows Server 2025"
            if record["transport"].startswith("Win32")
            else "Linux"
        )
        self.web = "Edge" if self.s["browser"].startswith("Edg") else "Chromium"
        self.events = record["events"]
        self.frames = {
            e["detail"]["stage"]: (e["ms"], folder / e["detail"]["file"], k)
            for k, e in enumerate(self.events)
            if e["kind"] == "frame"
        }
        self.frames["opened"] = (
            self.frames["visible"][0],
            folder / "browser.png",
            None,
        )
        self.clips = []
        self.notes = []
        self.sizes = []
        for key, series, n in SPEECH:
            if not series:
                self.clips.append(None)
                self.sizes.append(6 * FPS)
                continue
            root = voices[series - 1]
            manifest = read(root / "manifest.json")
            require(
                manifest["model"] == ID and manifest["purpose"] == "narration",
                "Только комментарий Ши́ро cl15",
            )
            audio = manifest["clips"][n]
            file = root / f"{n:02}.wav"
            require(
                hashlib.sha256(file.read_bytes()).hexdigest() == audio["sha256"],
                "Запись изменилась",
            )
            with wave.open(str(file), "rb") as f:
                require(f.getparams()[:3] == (1, 2, RATE), "Не тот голосовой тракт")
            self.notes.append({"stage": key, **audio})
            samples = read_audio(file)
            self.clips.append(samples)
            self.sizes.append(math.ceil((len(samples) / RATE + 1.1) * FPS))
        self.study = self.choose_layout()
        self.damaged = None
        if (folder / "errors").is_dir():
            self.damaged = ambiguous.run(
                folder, verified["layouts"]["seed"], replay=True
            )
            self.clips.append(None)
            self.sizes.append(9 * FPS)
        self.cached = None

    def choose_layout(self):
        stats = read(self.folder / "layouts" / "measurements.json")
        for priority in (4, 2, 3, 0, 1, 5):
            event = stats["results"][priority]
            if event["initial"]["change"] != "noticed":
                continue
            path = self.folder / "layouts" / f"test-{priority:02}" / "initial.png"
            raw = decode(base64.b64encode(path.read_bytes()).decode())
            xs, ys = grid(raw)
            row = event["changed_row"]
            _, original, target, _ = layouts.sample(stats["seed"], priority)
            values = [
                layouts.format_value(data[row][1], row % len(layouts.STYLES))
                for data in (original, target)
            ]
            if values[0][:-1] != values[1][:-1]:
                continue
            return {
                "path": path,
                "crop": (xs[0], ys[row + 1], xs[-1] + 1, ys[row + 2] + 1),
                "number": (xs[2], ys[row + 1], xs[3] + 1, ys[row + 2] + 1),
                "source": (xs[0], ys[0], xs[-1] + 1, ys[-1] + 1),
                "dpi": event["dpi_percent"],
                "row": row + 1,
                "trial": priority,
                "money": values,
            }
        raise ValueError("Нет подходящего кадра для детального показа")

    def sound(self, output):
        track = np.zeros(sum(self.sizes) * RATE // FPS, dtype="<i2")
        for i, samples in enumerate(self.clips):
            if samples is None:
                continue
            start = sum(self.sizes[:i]) * RATE // FPS + RATE // 4
            track[start : start + len(samples)] = samples.astype("<i2")
        with wave.open(str(output), "wb") as f:
            f.setparams((1, 2, RATE, 0, "NONE", "not compressed"))
            f.writeframes(track.tobytes())

    def base(self, k, name):
        img = Image.new("RGB", (W, H), BG)
        d = ImageDraw.Draw(img)
        write(d, 46, 34, "Ши́ро    /    Одна копейка", 32)
        write(d, 837, 40, "Учебные документы", 21, GREY, False)
        write(d, 1130, 40, self.os, 21, GREY, False)
        write(d, 1450, 40, self.web, 21, VIOLET)
        d.line((46, 91, 1554, 91), LINE, 2)
        d.line((46, 813, 1554, 813), LINE, 2)
        write(
            d,
            46,
            844,
            "Монтаж по кадрам и журналу    /    Нажатия теста отмечены кольцом    /    Голос cl15 добавлен после прогона",
            20,
            GREY,
            False,
            1420,
        )
        write(d, 1453, 842, f"{k + 1:02} / {len(self.sizes)}", 21, accent(name))
        return img

    def page(self, img, name, marked):
        d = ImageDraw.Draw(img)
        tag, title, text = DETAILS[name]
        ms, file, j = self.frames[name]
        write(d, 46, 148, tag, 22, accent(name))
        bottom = line_block(d, 46, 225, title, 528, 42, WHITE, True)
        bottom = line_block(d, 46, bottom + 32, text, 514, 25)
        require(bottom < 612, "Подпись слишком длинная")
        point = None
        if j is not None and marked:
            following = self.events[j + 1 :]
            for ev in following:
                if ev["kind"] in {"frame", "change"}:
                    break
                if ev["kind"] == "driver":
                    point = tuple(ev["detail"][v] for v in ("x", "y"))
                    break
        if name == "opened":
            crop = (17, 8, 1009, 510)
        else:
            crop = (202, 66, 884, 772)
            if point and not (
                crop[0] < point[0] < crop[2] and crop[1] < point[1] < crop[3]
            ):
                crop = (0, 0, 892, 832)
        place(img, 544, 111, file, crop, point, VIOLET, (1005, 679))
        call = {"checked": "check", "cancelled": "cancel", "blocked": "block"}.get(name)
        if call:
            value = clock(self.s["action_to_recorded_frame_ms"][call])
            write(d, 46, 618, "От нажатия до кадра", 23, GREY, False)
            write(d, 46, 662, value, 38, accent(name))
        elif name == "selected":
            write(d, 46, 613, "Доход         750,50 ₽", 29, GREEN)
            write(d, 46, 662, "Возврат     900,00 ₽", 29, GREEN)
        write(d, 47, 751, "Метка записи    " + clock(ms), 23, VIOLET, False)

    def amounts(self, img, old, new, labels):
        d = ImageDraw.Draw(img)
        for x, value, ink, label in zip(
            (61, 820), (old, new), (GREEN, PEACH), labels, strict=True
        ):
            write(d, x, 245, label, 25, GREY, False, x + 701)
            d.rounded_rectangle(
                (x, 295, x + 710, 477), radius=18, fill="#162336", outline=LINE, width=2
            )
            from bench.office_request_movie import font

            size = 85
            while d.textlength(value, font=font(size, True)) > 590:
                size -= 1
            before = value[:-1]
            write(d, x + 43, 352, before, size, WHITE)
            tip = x + 43 + round(d.textlength(before, font=font(size, True)))
            write(d, tip, 352, value[-1], size, ink)
            length = d.textlength(value[-1], font=font(size, True))
            d.line((tip, 441, tip + length, 441), ink, 6)

    def substituted(self, img):
        d = ImageDraw.Draw(img)
        write(d, 58, 136, "В папку положили другой отчёт", 44)
        self.amounts(
            img,
            self.s["before"][0][2],
            self.s["changed"][0][2],
            ("Первый DOCX   /   Доход, ₽", "Второй DOCX   /   Доход, ₽"),
        )
        write(d, 60, 536, "Изменённая сумма больше на одну копейку", 35, PEACH)
        line_block(
            d,
            60,
            619,
            "Суммы взяты из содержимого двух документов. Файл заменяет тест. Ши́ро ещё не открывала новую копию.",
            1492,
            28,
            WHITE,
        )
        write(d, 60, 746, "Контроль файла до повторного запуска браузера", 23, VIOLET)

    def additional(self, img):
        d = ImageDraw.Draw(img)
        q = self.study
        write(d, 46, 150, "НЕЗАВИСИМЫЙ ТЕСТ ЗРЕНИЯ", 22, GREEN)
        bottom = line_block(d, 46, 222, "Одна правка в таблице", 540, 40, WHITE, True)
        bottom = line_block(
            d,
            46,
            bottom + 18,
            "В каждом документе тест меняет одно число на копейку. Модель получает только снимок.",
            540,
            25,
        )
        write(d, 46, bottom + 55, f"Масштаб    {q['dpi']} %", 26, VIOLET)
        write(d, 46, bottom + 102, f"Строка данных    {q['row']}", 26, GREEN)
        write(d, 46, 753, "Фрагмент страницы", 22, GREY, False)
        x, y, r, b = q["source"]
        factor = q["dpi"] / 100
        y0 = q["crop"][1]
        height = min(b - y, round(589 * factor))
        top = min(max(y0 - height // 2, y), b - height)
        place(
            img, 550, 134, q["path"], (x, top, r, top + height), None, GREEN, (992, 655)
        )
        scale = min(992 / (r - x), 655 / height)
        left = 550 + (992 - round((r - x) * scale)) // 2
        y = 134 + (655 - round(height * scale)) // 2
        x0, y0, x1, y1 = q["number"]
        d.rounded_rectangle(
            (
                left + round((x0 - x) * scale) + 2,
                y + round((y0 - top) * scale) + 2,
                left + round((x1 - x) * scale) - 2,
                y + round((y1 - top) * scale) - 2,
            ),
            radius=7,
            outline="#bb4a14",
            width=4,
        )

    def distinction(self, img):
        q = self.study
        d = ImageDraw.Draw(img)
        write(d, 58, 137, "Ши́ро заметила замену последней цифры", 43)
        self.amounts(
            img, *q["money"], ("Число в исходном задании", "Прочитано на странице")
        )
        write(d, 60, 530, "Та же ячейка в увеличении", 31, VIOLET)
        x, y, r, b = q["number"]
        place(img, 60, 598, q["path"], (x, y, r, b), None, GREEN, (670, 178))
        label = f"Строка {q['row']}, столбец «По строкам». Обе модели читали со снимка, без подсказки с правильным числом."
        end = line_block(d, 793, 601, label, 1510, 26)
        require(end < 806, "Подпись вышла за область")

    def summary(self, img):
        d = ImageDraw.Draw(img)
        a, b = self.extra["initial"], self.extra["final"]
        n = self.extra["layouts"]
        write(d, 58, 142, "Что удалось подтвердить", 48)
        write(
            d,
            58,
            232,
            f"{n} учебных документов    /    6 форматов чисел    /    Масштаб страницы от 100 до 200 %",
            25,
            GREY,
            False,
        )
        items = [
            (60, f"{a['read']} из {a['cells']}", "С первого снимка", VIOLET),
            (553, f"{b['read']} из {b['cells']}", "С повторным чтением", GREEN),
            (1065, f"{b['changed_noticed']} из {n}", "Замечено изменений", GREEN),
        ]
        for x, v, label, c in items:
            write(d, x, 350, v, 52, c)
            write(d, x, 444, label, 26, WHITE, False, x + 465)
        d.line((60, 526, 1540, 526), LINE, 2)
        write(
            d,
            60,
            572,
            f"Ошибочных значений    {b['wrong']}          Осталось без подтверждения    {b['unclear']}",
            28,
            PEACH if b["unclear"] else GREEN,
        )
        line_block(
            d,
            60,
            678,
            "Неясная ячейка останавливает автоматическую проверку всей таблицы. В этом опыте использованы только отчёты Ши́ро.",
            1530,
            25,
            GREY,
        )

    def control(self, img):
        d = ImageDraw.Draw(img)
        area = self.folder / "errors"
        index = ambiguous.PATTERNS.index("a,b..cd")
        stats = self.damaged["screens"]
        count = sum(x["damaged"] for x in stats)
        proper = sum(x["controls"] for x in stats)
        uncertain = sum(x["unclear_controls"] for x in stats)
        source = area / "scale-150.png"
        xs, ys = grid(decode(base64.b64encode(source.read_bytes()).decode()))
        cells = read(source.with_suffix(".json"))[index]
        require(
            cells[0]["kind"] == "uncertain" and cells[1]["kind"] == "amount",
            "Для иллюстрации нужна отклонённая сумма и проверенная соседняя",
        )
        write(d, 60, 138, "Две точки вместо одной", 43)
        write(d, 60, 224, "Вид со страницы  /  масштаб 150 %  /  строка 33", 24, VIOLET)
        for k, label in enumerate(("Не принято", "Принято"), start=1):
            x = 63 if k == 1 else 822
            crop = (xs[k], ys[index + 1], xs[k + 1] + 1, ys[index + 2] + 1)
            place(img, x, 290, source, crop, None, VIOLET, (699, 210))
            write(d, x, 527, label, 33, PEACH if k == 1 else GREEN)
        write(
            d, 62, 634, f"Испорченные записи    {count} из {count} отклонены", 31, PEACH
        )
        write(
            d,
            62,
            692,
            f"Соседние суммы    {proper - uncertain} из {proper} прочитаны. Без подтверждения    {uncertain}.",
            31,
            GREEN,
        )
        write(
            d,
            62,
            757,
            "Отдельное задание    /    40 строк при трёх масштабах    /    Ни одной неверной суммы не принято",
            23,
            GREY,
            False,
        )

    def frame(self, k, marked):
        if self.cached is not None and self.cached[:2] == (k, marked):
            return self.cached[2]
        name = SPEECH[k][0] if k < len(SPEECH) else "control"
        img = self.base(k, name)
        if name in DETAILS:
            self.page(img, name, marked)
        elif name == "changed":
            self.substituted(img)
        elif name == "extra":
            self.additional(img)
        elif name == "detail":
            self.distinction(img)
        elif name == "summary":
            self.summary(img)
        elif name == "control":
            self.control(img)
        else:
            raise ValueError(name)
        self.cached = k, marked, img
        return img

    def share(self, prefix):
        selected = self.study["trial"]
        with ZipFile(
            prefix.with_suffix(".zip"), "x", compression=ZIP_DEFLATED
        ) as archive:
            archive.writestr(
                "Что внутри.txt",
                (
                    "Учебная проверка Windows. Все документы вымышлены.\r\n"
                    "01 Рабочая копия — в ней исходная книга Склад.xlsx и её пересчёт Сверка.xlsx.\r\n"
                    "После замены файла в каталоге остался другой DOCX, записанный тестом. Это не результат Ши́ро.\r\n"
                    "Правильный первый DOCX не сохранился в тесте. Его подтверждают снимок и независимый пересчёт.\r\n"
                    "02 Зрение — отдельная задача с изменением на одну копейку в отображаемой строке.\r\n"
                    "Все изображения относятся к этим же испытаниям. Они не сохраняются в рабочем клиенте.\r\n"
                    "Голос синтезирован отдельно после прогона. В тесте управление по тексту.\r\n"
                ).encode("utf-8-sig"),
            )
            for src, dst in [
                ("verified.json", "Итоговая проверка.json"),
                ("route.json", "Журнал подтверждений.json"),
                ("browser.png", "01 Рабочая копия/Исходный вид сводки.png"),
                ("Проверка/Склад.xlsx", "01 Рабочая копия/Склад.xlsx"),
                (
                    "Проверка/Сверка Shiro 01/Сверка.xlsx",
                    "01 Рабочая копия/Сверка.xlsx",
                ),
                (
                    "Проверка/Сверка Shiro 01/Отчёт по сверке.docx",
                    "01 Рабочая копия/Подмена тестом.docx",
                ),
                (
                    f"layouts/test-{selected:02}/report.docx",
                    "02 Зрение/Задание с правкой.docx",
                ),
                (f"layouts/test-{selected:02}/initial.png", "02 Зрение/Снимок.png"),
                (f"layouts/test-{selected:02}/readings.json", "02 Зрение/Ответы.json"),
            ]:
                archive.write(self.folder / src, dst)
            for e in self.events:
                if e["kind"] == "frame":
                    file = e["detail"]["file"]
                    archive.write(self.folder / file, "01 Рабочая копия/Окно/" + file)
            if self.damaged:
                for name in (
                    "scale-150.png",
                    "scale-150.json",
                    "result.json",
                    "challenge.docx",
                ):
                    archive.write(
                        self.folder / "errors" / name, f"03 Контроль ошибок/{name}"
                    )
            archive.writestr(
                "Озвучка.json",
                json.dumps(
                    {"model": ID, "purpose": "narration", "clips": self.notes},
                    ensure_ascii=False,
                    indent=2,
                ),
            )
        for k, (key, _, _) in enumerate(SPEECH):
            if key in {"checked", "changed", "blocked", "detail", "summary"}:
                self.frame(k, False).save(prefix.with_name(prefix.name + f"-{key}.png"))
        if self.damaged:
            self.frame(len(SPEECH), False).save(
                prefix.with_name(prefix.name + "-control.png")
            )
        save_video(
            self,
            None,
            prefix,
            audio=lambda _, path: self.sound(path),
            sizes=self.sizes,
            render=lambda _, k, p: self.frame(k, p >= 0.58),
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("voices", nargs=2, type=Path)
    parser.add_argument("prefix", type=Path)
    parser.add_argument("--preview", action="store_true")
    args = parser.parse_args()
    reel = Movie(args.folder, args.voices)
    for k in range(len(reel.sizes)):
        key = SPEECH[k][0] if k < len(SPEECH) else "control"
        image = reel.frame(k, True)
        reel.frame(k, False)
        if args.preview:
            image.resize((800, 450), Image.Resampling.LANCZOS).save(
                args.prefix.with_name(args.prefix.name + f"-{key}.png")
            )
    print("trial", reel.study["trial"], "duration", sum(reel.sizes) / FPS)
    if not args.preview:
        require(
            reel.os == "Windows Server 2025",
            "Показываем только фактический прогон Windows",
        )
        reel.share(args.prefix)


if __name__ == "__main__":
    main()
