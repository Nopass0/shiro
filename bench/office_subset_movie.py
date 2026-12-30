"""Показать два настоящих потока T-One и подтверждения в учебном окне Windows."""

from __future__ import annotations

import argparse
import json
import wave
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
from PIL import Image, ImageDraw

from .office_clarify_movie import line_block
from .office_columns_movie import Columns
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
from .office_request_movie import FPS, H, W, font, save_video, sec, write
from .office_subset_workflow import BOOK, INPUTS, MESSAGE, OUT, SPEC, verify

LINES = (
    ("neutral", "Сравню две таблицы. Строки в них идут в разном порядке."),
    ("calm", "Повторных ключей нет. Черновик не нужен."),
    ("focused", "Итоги совпали. Но в двух строках разница больше ста рублей."),
    ("neutral", "В письме указано, сколько строк проверить. Отправки не было."),
)


def narrate(voice, base):
    commentary(voice, base, 497661, lines=LINES)


class PairConditions(Columns):
    lines = LINES
    narration = (0, None, 1, None, 2, 3)
    title = "ШИРО     /     УСЛОВИЯ СВЕРКИ"
    specs = SPEC
    tags = ("fields", "voice", "absent", "threshold", "rows", "mail")
    reader = staticmethod(verify)
    first = "chosen"

    def __init__(self, folder, *, windows):
        self.folder = folder
        values = self.reader(folder, windows=windows)
        self.values = values
        require(
            values == json.loads((folder / "verified.json").read_bytes()),
            "Автоматическая проверка не воспроизводится",
        )
        route = json.loads((folder / "route.json").read_bytes())
        self.events = route["events"]
        self.marks = {}
        prior = None
        for event in self.events:
            if event["kind"] == "frame":
                prior = event["detail"]["file"]
            if event["kind"] == "driver":
                self.marks[prior] = event["detail"]
        frames = [e for e in self.events if e["kind"] == "frame"]
        self.frames = {e["detail"]["stage"]: e for e in frames}
        self.scenes = [
            (
                "Две выгрузки",
                "Сначала CSV с начислениями, затем XLSX с проверкой. Заголовки и порядок строк отличаются.",
                f"Подбор за {values['selection_ms']} мс",
                "Модель предложила сравнить «Талон» с «Меткой» и «Начислено» с «После сверки». Тест подтвердил выбор.",
            ),
            (
                "Проверить дубли",
                "Фраза заполнила редактируемое поле. Тест нажимает «Сравнить строки».",
            ),
            (
                "Дублей нет",
                "Каждый из 16 ключей встречается ровно один раз в обеих таблицах. Другие расхождения остались доступны для проверки.",
                "Ни одного файла",
                "Черновик запрошен только для дублей. После очистки условия можно проверить эти же таблицы по-другому.",
            ),
            (
                "Порог — 100 ₽",
                "Проверяется каждое расхождение по модулю. Знак изменения сохраняется в книге.",
            ),
            (
                "Итоги совпадают",
                "Шесть расхождений компенсируют друг друга. Из них больше ста рублей по модулю ровно два.",
                "-100,01 ₽   и   +100,01 ₽",
                "Изменения на сто рублей ровно и на одну копейку исключены. В локальной книге остаются все позиции.",
            ),
            (
                "Черновик готов",
                "В письмо попали условие и число записей. Вложение содержит только причину и количество. Адресата нет.",
                f"Сеанс за {sec(values['total_ms'])}",
                "Книга и файл EML сохранены отдельно. Оба исходника проверены по содержимому и контрольным суммам.",
            ),
        ]
        detail = (201, 313, 887, 810)
        begin = (204, 62, 890, 598)
        result = (204, 438, 890, 815)
        book = (204, 59, 890, 624)
        names = lambda c: self.frames[c]
        self.cues = [
            [
                (0, names("overview"), (201, 38, 891, 795)),
                (0.18, names("open"), begin),
                (0.32, names("first"), begin),
                (0.50, names("second"), (201, 142, 890, 695)),
                (0.73, names(self.first), (201, 142, 890, 695)),
            ],
            [],
            [(0, names("none"), detail), (0.84, names("cleared"), detail)],
            [],
            [
                (0, names("compared"), detail),
                (
                    0.25,
                    names("review") if "review" in self.frames else names("compared"),
                    result,
                ),
            ],
            [(0, names("book"), book), (0.75, names("draft"), book)],
        ]
        durations = [6.7, 8.0, 5.9, 8.0, 7.8, 8.25]
        self.audio = {}
        for i, spec in zip((1, 3), self.specs, strict=True):
            index, *_, name = spec
            order = 0 if i == 1 else 1
            listed, arm = (
                [r for r in frames if r["detail"]["stage"] == mode][order]
                for mode in ("listed", "armed")
            )
            heard = names(name)
            record = values["spoken"][name]
            packet = json.loads((folder / f"{name}.json").read_bytes())
            spoken = " ".join(record["source"].lower().replace(".", "").split())
            require(
                spoken == record["text"], "Здесь возможна только точная расшифровка"
            )
            start = packet["stream_start_ms"] - arm["ms"] + 850
            last = start + packet["last_heard_ms"]
            final = heard["ms"] - arm["ms"] + 850
            require(850 <= start < last <= final, "Порядок фрагментов аудио")
            with wave.open(str(folder / f"spoken-{index}.wav"), "rb") as wav:
                pcm = np.frombuffer(wav.readframes(wav.getnframes()), "<i2").astype(
                    np.float32
                )
            self.audio[i] = record, start + 256, last, final, pcm
            end = final + 2500
            durations[i] = end / 1000
            self.cues[i] = [
                (0, listed, detail),
                (850 / end, arm, detail),
                (final / end, heard, detail),
            ]
        self.sizes = [round(t * FPS) for t in durations]
        self.windows = windows

    def render(self, i, f):
        canvas = Image.new("RGB", (W, H), BASE)
        d = ImageDraw.Draw(canvas)
        write(d, 40, 37, self.title, 23, MINT)
        caption = "Windows Server 2025" if self.windows else "Linux   ·   egui CPU"
        write(d, 565, 37, caption + "    /    Учебные копии", 22, SOFT, False)
        if i in self.audio:
            self.spoken(d, i, f)
        else:
            title, description, value, note = self.scenes[i]
            write(d, 40, 132, title, 34, PALE, True, 508)
            y = line_block(d, 40, 215, description, 494, 25, PALE)
            require(y < 488, "Описание не уместилось")
            write(d, 40, 505, value, 29, SAND if i == 2 else MINT, True, 507)
            y = line_block(d, 40, 585, note, 498, 22, SOFT)
            require(y < 807, "Сноска не уместилась")
        cues = self.cues[i]
        k = max(j for j, (t, _, _) in enumerate(cues) if t <= f)
        t, event, clip = cues[k]
        filename = event["detail"]["file"]
        d.rounded_rectangle((525, 100, 1558, 781), 18, fill=PANEL)
        point = place(canvas, self.folder / filename, clip, 536, 112, 1010, 658)
        if mark := self.marks.get(filename):
            end = cues[k + 1][0] if k + 1 < len(cues) else 1
            phase = (f - t) / (end - t)
            if phase > 0.48:
                x, y = point(mark["x"], mark["y"])
                require(
                    526 < x < 1558 and 100 < y < 781,
                    f"Невидимый щелчок {filename} в {x},{y}",
                )
                for radius, color in ((27, "#152432"), (23, SAND)):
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
            "Снимки с паузами  ·  Круги отмечают действия теста  ·  Ввод cl15 вместо микрофона  ·  Пояснения озвучены после запуска",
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

    def publish(self, out, voice, *, images=False):
        for i, tag in enumerate(self.tags):
            for k, (t, _, _) in enumerate(self.cues[i]):
                end = self.cues[i][k + 1][0] if k + 1 < len(self.cues[i]) else 1.0
                frame = self.render(i, t + (end - t) * 0.88)
                if (
                    k == len(self.cues[i]) - 1
                    and i not in (2, 5)
                    or i in (2, 5)
                    and not k
                ):
                    frame.save(out.with_name(out.name + "-" + tag + ".png"))
        if images:
            return
        require(self.windows, "Финальный показ только по проверенным файлам Windows")
        save_video(
            self,
            voice,
            out,
            audio=self.sound,
            sizes=self.sizes,
            render=PairConditions.render,
        )
        with ZipFile(out.with_suffix(".zip"), "x", compression=ZIP_DEFLATED) as dst:
            for filename in [
                *INPUTS,
                OUT + "/" + BOOK,
                OUT + "/" + MESSAGE,
                "verified.json",
                "route.json",
                *(f"spoken-{spec[0]}.wav" for spec in self.specs),
            ]:
                dst.write(self.folder / filename, filename)
            dst.writestr(
                "Прочти меня.txt",
                (
                    "Учебные данные, созданные программно на проверенном стенде Windows.\r\n"
                    "Вложение письма содержит только причину и количество. Получателей нет. Отправка не выполнялась.\r\n"
                    "Полная сверка и выбранные строки сохранены на отдельных листах книги.\r\n"
                    "Оба WAV — местный синтез cl15 для проверки потока T-One. Ни одного личного документа.\r\n"
                ).encode("utf-8-sig"),
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("voice", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--narrate", type=Path)
    p.add_argument("--linux-preview", action="store_true")
    args = p.parse_args()
    if args.narrate:
        narrate(args.voice, args.narrate)
    PairConditions(args.folder, windows=not args.linux_preview).publish(
        args.out, args.voice, images=args.linux_preview
    )
