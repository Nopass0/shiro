"""Показать пользовательское подтверждение и перенос выбора в двух парах."""

import argparse
import csv
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from PIL import Image, ImageDraw

from shira.deskwork.office import read_book

from .office_clarify_movie import line_block
from .office_outbox_movie import (
    BASE,
    MINT,
    PALE,
    PANEL,
    SAND,
    SOFT,
    commentary,
    place,
    require,
)
from .office_preference import FILES, verify
from .office_request_movie import FPS, H, W, font, save_video, sec, wav, write

LINES = (
    ("neutral", "Что сравнить? Цены или выручку?"),
    ("focused", "Поняла. Выручка за день. Запомню ваш выбор."),
    ("calm", "Здесь рубли, а здесь евро. Давайте проверим вторую таблицу."),
    ("neutral", "Теперь обе суммы в рублях. Проверьте новые названия столбцов."),
    ("focused", "В двух строках суммы разные. Запишу их в отдельную книгу."),
    ("calm", "Книга сохранена. Пример я забыла."),
)


def say(folder, base):
    commentary(folder, base, 153236, LINES, retakes={0: 95132, 1: 95133, 2: 95135})


def rub(n):
    return f"{n:,}".replace(",", " ") + " ₽"


class Session:
    verifier = staticmethod(verify)
    lines = LINES
    sources = FILES
    snapshots = (
        "declined",
        "learning",
        "currency",
        "proposed",
        "compared",
        "forgotten",
    )
    scene_names = ("initial", "learn", "currency", "apply", "rows", "forget")
    notice = (
        "Учебные данные. Первый день — Учёт и Подтверждение. Второй — Второй день и Зачисления.\r\n"
        "Файл «В другой валюте» нужен для проверки отказа. Книга сверки относится только ко второму дню.\r\n"
        "Все документы синтетические. Письмо не создавалось и не отправлялось.\r\n"
    )

    def __init__(self, folder, windows):
        self.folder = folder
        self.windows = windows
        result = self.verifier(folder, windows)
        require(
            result == json.loads((folder / "verified.json").read_bytes()),
            "Сверка не воспроизводится",
        )
        events = json.loads((folder / "route.json").read_bytes())["events"]
        self.marks = {}
        self.shots = {}
        current = None
        for e in events:
            if e["kind"] == "frame":
                current = e["detail"]["stage"]
                self.shots[current] = e
            elif e["kind"] == "driver":
                self.marks[current] = e["detail"]
        self.plan(folder, result)

    def plan(self, folder, result):
        a, b = result["first"], result["second"]
        with (folder / FILES[2]).open(encoding="utf-8", newline="") as source:
            rub_header = next(csv.reader(source, delimiter=";"))[0]
        euro_header = read_book((folder / FILES[4]).read_bytes())["Копия"][0][2]
        output = folder / "Сверка Shiro" / "Сопоставление 01.xlsx"
        values = read_book(output.read_bytes())["Сверка"][1:]
        rows = [r for r in values if r[1] == "Разные значения"]
        require(len(rows) == 2, "Нужны две строки с расхождениями")
        gaps = "\n".join(
            f"{r[0]}    " + f"{int(r[-1]):+d} ₽".replace("-", "−") for r in rows
        )
        self.notes = [
            (
                "Что сравнить?",
                "В каждой выгрузке есть цены и выручка. По ценам всё сходится, по выручке есть разница.",
                "Два варианта",
                "Подбор по строкам попросил уточнить, какие числа сейчас важны. Книга ещё не создана.",
            ),
            (
                "Один пример",
                "В обоих файлах выбираем выручку и проверяем 13 строк.",
                f"Разница   +{rub(a['delta'])}",
                "После нажатия кнопки модель учится по заголовкам. В память примера не попадают суммы и коды заказов.",
            ),
            (
                "Валюты разные",
                f"Заголовки в новых копиях\nCSV    «{rub_header}»\nXLSX   «{euro_header}»",
                "Подсказки нет",
                "Перед сравнением Ши́ро просит уточнить поля. Для продолжения тест подставляет другую учебную копию в рублях.",
            ),
            (
                "Вторая пара",
                "Изменились слова и порядок. Ши́ро переносит выбор «Поступило» на «Получено».",
                f"Загрузка   {result['reload_to_frame_ms']} мс",
                "Время от получения файлов до кадра с предложением. Перед расчётом можно изменить любое поле.",
            ),
            (
                "Два расхождения",
                f"В сохранённой книге\n{gaps}\nЕщё 11 строк совпали.",
                f"Разница   +{rub(b['delta'])}",
                f"Проверены все 13 строк и обе суммы. Первая выгрузка — {rub(b['sum_a'])}. Вторая — {rub(b['sum_b'])}.",
            ),
            (
                "Выбор забыт",
                "На диске одна новая книга. Все пять исходных копий остались без изменений.",
                "Письма не отправлены",
                "Пример действовал только в текущей форме. Сброс не удаляет уже сохранённую книгу.",
            ),
        ]
        table = (204, 132, 885, 684)
        details = (204, 374, 885, 812)
        self.cues = [
            [
                (0, "overview", (204, 30, 889, 801)),
                (0.16, "pair", table),
                (0.29, "left", table),
                (0.47, "right", table),
                (0.71, "declined", table),
            ],
            [
                (0, "menu-receipt", table),
                (0.15, "receipt", table),
                (0.30, "menu-revenue", table),
                (0.43, "revenue", table),
                (0.53, "first", details),
                (0.71, "learning", details),
            ],
            [
                (0, "learned", (204, 28, 885, 527)),
                (0.28, "currency", (204, 154, 885, 686)),
            ],
            [
                (0, "proposed", (204, 208, 885, 703)),
                (0.69, "applied", (204, 234, 885, 729)),
            ],
            [(0, "compared", (204, 350, 885, 812))],
            [
                (0, "saved", (204, 37, 885, 470)),
                (0.43, "forgotten", (204, 37, 885, 512)),
                (0.72, "again", table),
            ],
        ]
        self.sizes = [round(t * FPS) for t in (7.0, 8.0, 8.0, 7.3, 7.3, 6.7)]

    def render(self, i, f):
        canvas = Image.new("RGB", (W, H), BASE)
        d = ImageDraw.Draw(canvas)
        write(d, 40, 37, "ШИРО     /     ПАМЯТЬ ВЫБОРА", 23, MINT)
        surface = "Windows Server 2025" if self.windows else "Linux   ·   egui CPU"
        write(d, 565, 37, surface + "    /    Учебные копии", 22, SOFT, False)
        title, description, value, note = self.notes[i]
        write(d, 40, 132, title, 34, PALE, True, 472)
        y = 215
        for block in description.splitlines():
            y = line_block(d, 40, y, block, 465, 25, PALE) + 10
        require(y < 482, "Заголовок не уместился")
        write(d, 40, 505, value, 29, SAND if i == 2 else MINT, True, 472)
        require(
            line_block(d, 40, 585, note, 465, 22, SOFT) < 807, "Подпись не уместилась"
        )
        cues = self.cues[i]
        k = max(j for j, (t, _, _) in enumerate(cues) if t <= f)
        t, stage, clip = cues[k]
        event = self.shots[stage]
        name = event["detail"]["file"]
        d.rounded_rectangle((525, 100, 1558, 781), 18, fill=PANEL)
        point = place(canvas, self.folder / name, clip, 536, 112, 1010, 658)
        if mark := self.marks.get(stage):
            end = cues[k + 1][0] if k + 1 < len(cues) else 1.0
            if (f - t) / (end - t) > 0.55:
                x, y = point(mark["x"], mark["y"])
                require(526 < x < 1558 and 100 < y < 781, f"Щелчок вне кадра {stage}")
                for radius, color in [(27, "#152432"), (23, SAND)]:
                    d.ellipse(
                        (x - radius, y - radius, x + radius, y + radius),
                        outline=color,
                        width=4,
                    )
                d.ellipse((x - 4, y - 4, x + 4, y + 4), fill=SAND)
        d.text(
            (1555, 37),
            f"Кадр на {sec(event['ms'])}",
            font=font(22),
            anchor="rt",
            fill=PALE,
        )
        d.line((42, 810, 1555, 810), fill=PANEL, width=4)
        d.line(
            (42, 810, 42 + 1513 * (i + f) / len(self.sizes), 810), fill=MINT, width=4
        )
        write(
            d,
            40,
            844,
            "Снимки с паузами  ·  Кругами отмечены действия теста  ·  Ши́ро озвучила пояснения после прогона",
            20,
            SOFT,
            False,
        )
        d.text(
            (1555, 842),
            f"{i + 1:02} / {len(self.sizes):02}",
            font=font(22),
            anchor="rt",
            fill=PALE,
        )
        return canvas

    def sound(self, folder, path):
        wav(
            folder, path, self.lines, [(i,) for i in range(len(self.lines))], self.sizes
        )

    def publish(self, voice, out):
        for i, scene in enumerate(self.scene_names):
            for k, (t, stage, clip) in enumerate(self.cues[i]):
                end = self.cues[i][k + 1][0] if k + 1 < len(self.cues[i]) else 1.0
                frame = self.render(i, t + (end - t) * 0.9)
                if stage == self.snapshots[i]:
                    frame.save(out.with_name(out.name + "-" + scene + ".png"))
        if not self.windows:
            return
        save_video(
            self, voice, out, audio=self.sound, sizes=self.sizes, render=Session.render
        )
        with ZipFile(out.with_suffix(".zip"), "x", compression=ZIP_DEFLATED) as z:
            for filename in [
                *self.sources,
                "Сверка Shiro/Сопоставление 01.xlsx",
                "route.json",
                "source.json",
                "verified.json",
            ]:
                z.write(self.folder / filename, filename)
            z.writestr(
                "Прочти меня.txt",
                self.notice.encode("utf-8-sig"),
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("voice", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--base", type=Path)
    p.add_argument("--linux-preview", action="store_true")
    args = p.parse_args()
    if args.base:
        say(args.voice, args.base)
    Session(args.folder, not args.linux_preview).publish(args.voice, args.out)
