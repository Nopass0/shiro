"""Повтор Windows с фактическими кадрами приложения и двумя вложениями письма."""

from __future__ import annotations

import argparse
import json
from functools import lru_cache
from pathlib import Path
from typing import ClassVar
from zipfile import ZIP_DEFLATED, ZipFile

from PIL import Image, ImageDraw

from .office_clarify_movie import line_block
from .office_outbox import BOOK_IN, DRAFT, FILE, GROUP, RESULT, digest, read, require
from .office_outbox_check import attachments, printable
from .office_request_movie import FPS, H, W, font, save_video, sec, wav, write
from .office_request_voice import commentary

# Закадровые реплики относятся к конкретному проверенному испытанию.
SEED = 2088955
UTTERANCES = (
    ("neutral", "Мне дали новую таблицу. Нужно выбрать две самые большие суммы."),
    ("focused", "Смотрю на цифры в окне. Выделяю аренду и услуги."),
    (
        "focused",
        "Аренда дороже на пятьдесят одну копейку. Услуги дешевле на тридцать две копейки.",
    ),
    ("focused", "Вижу отчёт в браузере. Все шесть чисел на месте."),
    ("calm", "В письме будут сводка и отчёт. Исходные строки останутся в папке."),
    ("focused", "Сравни два вложения. В таблице скобки означают минус."),
    ("neutral", "Сохранение можно отменить. А если передумаешь, вернуть всё на место."),
    ("focused", "Снова открываю черновик. Цифры в документах по-прежнему сходятся."),
    ("neutral", "Здесь суммы разные. Документ подменили. Письмо никуда не отправлено."),
)

BASE, PALE, SOFT, MINT, SAND, LILAC = (
    "#0c1522",
    "#fbfbfc",
    "#b7c8da",
    "#6ee2c1",
    "#ffc088",
    "#c9b4ff",
)
PANEL = "#18283a"
SCENES = [
    (
        "Новая таблица",
        "Три файла с похожими именами. В тесте выбран декабрь и два самых больших итога в рублях.",
        "Окно 892 × 832",
        "Подтверждения воспроизводит тест. Жёлтый круг отмечает каждый щелчок по журналу.",
        5.6,
        0,
    ),
    (
        "Выбор по цифрам",
        "Ши́ро читает показатели с экрана и отмечает два наибольших. Доставка остаётся без отметки.",
        "Два снимка",
        "Копия пока не записана. Программа ждёт подтверждения перед записью.",
        4.9,
        1,
    ),
    (
        "Две разницы",
        "В файле девять строк. Расчёт сравнивается с прежними итогами с точностью до копейки.",
        "Новая папка",
        "В ней отдельная книга с данными и отчёт Word со сводкой. Оба файла прочитаны повторно.",
        6.5,
        2,
    ),
    (
        "Чтение в Edge",
        "Снимок локальной страницы. Для проверки чисел распознаватель получает пиксели без правильного ответа.",
        "6 из 6 совпали",
        "Первый просмотр с проверкой занял 4,28 с. Повторное открытие для показа заняло 2,99 с.",
        5.6,
        3,
    ),
    (
        "Письмо без адреса",
        "Отчёт добавляется отдельно. В письме видны только выбранные названия и суммы.",
        "Два вложения",
        "Вложение со строками исходной книги отключено. Нажатие сохраняет файл EML на компьютере.",
        6.2,
        4,
    ),
    ("Два вложения из одного черновика", "", "", "", 6.5, 5),
    (
        "Отмена и возврат",
        "По подтверждению папка с результатом перемещена в архив, а затем возвращена.",
        "Та же копия",
        "Хеши книги, отчёта и письма совпали. Исходные файлы остались прежними.",
        5.8,
        6,
    ),
    (
        "Открыть заново",
        "Проверка закрыта. Теперь в окно переносят сохранённый файл EML. Исходной таблицы в нём нет.",
        "Только чтение",
        "Ши́ро повторно проверила сводки и разницы. Подлинность отправителя и текста письма не проверяется.",
        5.5,
        7,
    ),
    (
        "Отчёт подменён",
        "В другом письме правильная разметка и прежняя сводка. В отчёте изменилась одна копейка.",
        "Проверка остановлена",
        "Файлы не перезаписаны. Отправки нет. От запуска до завершения прошло 18,32 с.",
        6.2,
        8,
    ),
]

# Номера кадров и поля вырезки сверяются с исходной серией.
FULL = (200, 63, 892, 809)
TOP = (200, 63, 892, 562)
LOW = (200, 253, 892, 795)
CUES = [
    [
        (0, 0, FULL),
        (0.14, 2, FULL),
        (0.29, 4, FULL),
        (0.46, 6, FULL),
        (0.68, 8, TOP),
        (0.83, 10, TOP),
    ],
    [
        (0, 12, (210, 248, 872, 562)),
        (0.22, 13, (210, 248, 872, 562)),
        (0.43, 14, (210, 281, 871, 737)),
    ],
    [(0, 17, TOP), (0.26, 19, TOP), (0.74, 21, FULL)],
    [(0, 23, FULL), (0.36, 26, FULL), (0.55, -1, None)],
    [(0, 29, TOP), (0.15, 31, FULL), (0.33, 33, LOW), (0.72, 35, TOP), (0.88, 37, TOP)],
    [],
    [(0, 37, TOP), (0.16, 39, TOP), (0.38, 41, TOP), (0.56, 43, TOP), (0.73, 45, TOP)],
    [(0, 46, FULL), (0.17, 48, (200, 63, 892, 682))],
    [(0, 50, TOP)],
]


@lru_cache(maxsize=4)
def picture(path, crop, width, height):
    with Image.open(path) as p:
        view = p.convert("RGB").crop(crop)
    return view.resize((width, height), Image.Resampling.LANCZOS)


def place(view, path, crop, x, y, w, h):
    left, top, right, bottom = crop
    scale = min(w / (right - left), h / (bottom - top))
    width, height = round((right - left) * scale), round((bottom - top) * scale)
    start = (x + (w - width) // 2, y + (h - height) // 2)
    view.paste(picture(path, crop, width, height), start)
    return lambda a, b: (
        round(start[0] + (a - left) * scale),
        round(start[1] + (b - top) * scale),
    )


def horizontal(d, x, y, v, size, ink):
    write(d, x, y, v, size, ink, True, 495)


def delta(d, x, y, color, main, note):
    d.rounded_rectangle((x, y, x + 704, y + 135), 20, fill=PANEL)
    write(d, x + 22, y + 26, main, 35, color)
    write(d, x + 22, y + 88, note, 22, PALE, False)


def pair(view, external, rows):
    d = ImageDraw.Draw(view)
    write(d, 42, 110, SCENES[5][0], 43)
    write(
        d,
        42,
        182,
        "Дополнительная проверка в Linux после прогона Windows. Ниже увеличена разница в таблице.",
        23,
        SOFT,
        False,
    )
    left = external / "Writer.png"
    right = external / "Calc.png"
    for x, title in [
        (43, "Отчёт Word   /   Writer"),
        (819, "Таблица Excel   /   Calc"),
    ]:
        write(d, x, 248, title, 28, MINT)
        d.rounded_rectangle((x, 298, x + 733, 607), 14, fill="white")
    place(view, left, (108, 114, 1090, 490), 49, 302, 720, 303)
    place(view, right, (0, 0, 927, 154), 827, 302, 716, 143)
    place(view, right, (606, 0, 897, 125), 835, 439, 690, 156)
    for x, (name, before, after, diff) in zip((55, 832), rows, strict=True):
        negative = diff.startswith("−")
        value = diff.replace("−", "–") if negative else "+" + diff
        delta(
            d,
            x,
            639,
            SAND if negative else MINT,
            f"{value} ₽ · {name.removesuffix(', ₽').lower()}",
            f"Было {before} ₽    /    Стало {after} ₽",
        )


def timeline(view, index, frac, ms):
    d = ImageDraw.Draw(view)
    write(d, 42, 33, "SHIRO   /   СВЕРКА", 24, MINT)
    write(d, 367, 34, "Учебная запись  ·  Windows Server 2025", 22, PALE, False)
    where = f"Кадр на {sec(ms)}" if ms else "Проверка файлов"
    d.text((1555, 34), where, font=font(23), anchor="rt", fill=LILAC)
    y = H - 87
    d.line((43, y, 1557, y), fill="#344760", width=4)
    d.line(
        (43, y, 43 + round(1514 * (index + frac) / len(SCENES)), y), fill=MINT, width=4
    )
    write(
        d,
        42,
        y + 29,
        "Фактические кадры с паузами для чтения. Озвучено после прогона локальным голосом cl15.",
        20,
        SOFT,
        False,
    )
    d.text(
        (1555, y + 29),
        f"{index + 1:02d}    /    09",
        font=font(20),
        fill=PALE,
        anchor="rt",
    )


class Playback:
    seed, rows, clicks, browser = SEED, 9, 19, 26
    transport = "Win32 WM_PRINTCLIENT"
    scenes, cues = SCENES, CUES
    delays = (18324, 4283, 2989)
    totals: ClassVar = [
        ["Аренда, ₽", "875,84", "876,35", "0,51"],
        ["Услуги, ₽", "691,26", "690,94", "−0,32"],
    ]

    def __init__(self, folder, external):
        self.folder = folder
        self.external = external
        _, (want, n), self.checked = attachments(folder)
        require(
            self.checked["seed"] == self.seed
            and self.checked["transport"] == self.transport,
            "Ожидалась контрольная серия Windows",
        )
        self.events = json.loads(read(folder / "route.json"))["events"]
        self.check_apps(external, n, want)
        self.marks = {}
        for k, event in enumerate(self.events):
            if event["kind"] == "frame":
                last = k
            elif event["kind"] == "driver":
                self.marks[last] = event["detail"]
        require(
            len(self.marks) == self.clicks
            and self.marks.keys() <= {cue[1] for scene in self.cues for cue in scene},
            "Пропущен щелчок",
        )
        require(
            (
                self.checked["ms"],
                self.events[self.browser - 3]["ms"]
                - self.events[self.browser - 4]["ms"],
                self.events[self.browser]["ms"] - self.events[self.browser - 1]["ms"],
            )
            == self.delays,
            "Неверные времена",
        )
        require(self.checked["files"]["totals"] == self.totals, "Иные значения")

    def check_apps(self, external, n, want):
        saved = json.loads(read(external / "external.json"))
        require(
            saved["n"] == n == self.rows
            and saved["values"] == [[a, *map(printable, nums)] for a, *nums in want]
            and self.checked["files"]["message"] == saved["input"],
            "Внешняя проверка из другой серии",
        )
        for k in ["writer", "calc"]:
            require(
                saved[k + "_frame"]
                == digest(read(external / (k.capitalize() + ".png"), 4 << 20)),
                "Заменён снимок",
            )
        for key, e in [
            ("summary", "summary"),
            ("document", "report"),
            ("message", "input"),
        ]:
            require(saved[e] == self.checked["files"][key], "Изменён файл")

    def render(self, i, frac):
        view = Image.new("RGB", (W, H), BASE)
        d = ImageDraw.Draw(view)
        if i == 5:
            pair(view, self.external, self.totals)
            timeline(view, i, frac, None)
            return view
        title, explain, number, footnote, *_ = self.scenes[i]
        ink = SAND if i == 8 else MINT
        width = 450
        horizontal(d, 42, 133, title, 35, PALE)
        y = line_block(d, 42, 210, explain, 42 + width, 25, PALE)
        require(y < 500, "Описание не уместилось")
        horizontal(d, 42, 501, number, 30, ink)
        y = line_block(d, 42, 564, footnote, 42 + width, 22, SOFT)
        require(y < 801, "Заметка не уместилась")
        cues = self.cues[i]
        j = max(q for q, (start, _, _) in enumerate(cues) if start <= frac)
        start, idx, crop = cues[j]
        end = cues[j + 1][0] if j + 1 < len(cues) else 1.0
        d.rounded_rectangle((520, 97, 1564, 783), 24, fill=PANEL)
        if idx == -1:
            ms = self.events[self.browser]["ms"]
            place(
                view,
                self.folder / "browser.png",
                (27, 35, 998, 510),
                533,
                103,
                1018,
                675,
            )
        else:
            event = self.events[idx]
            ms = event["ms"]
            mapping = place(
                view, self.folder / event["detail"]["file"], crop, 533, 109, 1018, 660
            )
            if idx in self.marks:
                mark = self.marks[idx]
                x, y = mapping(mark["x"], mark["y"])
                require(520 <= x <= 1565 and 98 <= y <= 783, "Щелчок вне кадра")
                t = (frac - start) / (end - start)
                if t >= 0.38:
                    r = round(14 + 16 * (t - 0.38))
                    d.ellipse((x - r, y - r, x + r, y + r), outline=SAND, width=4)
                    d.ellipse((x - 4, y - 4, x + 4, y + 4), fill=SAND)
        timeline(view, i, frac, ms)
        return view


def narration(path, base):
    # Повторное чтение реплики о просмотре в браузере после проверки дикции.
    import shutil
    import tempfile

    with tempfile.TemporaryDirectory() as folder:
        temp = Path(folder) / "retake"
        commentary(path, base, 457831, UTTERANCES)
        commentary(temp, base, 570526, [UTTERANCES[3]])
        doc = json.loads(read(path / "manifest.json"))
        second = json.loads(read(temp / "manifest.json"))
        require(doc["model"] == second["model"], "Другая модель речи")
        take = second["clips"][0]
        take["file"] = "03.wav"
        doc["clips"][3] = take
        shutil.copyfile(temp / "00.wav", path / "03.wav")
        (path / "manifest.json").write_text(
            json.dumps(doc, ensure_ascii=False, indent=2) + "\n", encoding="utf8"
        )


def pictures(play, out):
    for i, tag, at in [
        (1, "select", 0.68),
        (3, "edge", 0.85),
        (4, "draft", 0.51),
        (5, "documents", 0.63),
        (7, "reopen", 0.85),
        (8, "stop", 0.86),
    ]:
        img = play.render(i, at)
        dest = out.with_name(out.name + "-" + tag + ".png")
        with dest.open("xb") as file:
            img.save(file, "PNG")


def archive(play, voice, out):
    folder, external = play.folder, play.external
    columns = play.checked.get("direct") == "columns"
    native = bool(play.checked.get("native"))
    location = (
        "в том же сеансе Windows" if native else "на Linux после испытания Windows"
    )
    sound = (
        "Три команды поданы в тест через виртуальный вход. Слова синтезированы локально голосом cl15. "
        "Маркеры и закадровые комментарии добавлены после прогона."
        if columns
        else "Жёлтые маркеры и голос в ролике добавлены после испытания."
    )
    with ZipFile(out.with_suffix(".zip"), "x", compression=ZIP_DEFLATED) as z:
        z.writestr(
            "О проверке.txt",
            (
                "Все файлы созданы для учебного испытания на Windows Server 2025. Имена и суммы вымышлены.\r\n"
                "Письмо не отправлялось. Чтобы проверить два вложения, откройте раздел «Задачи → Сверка таблицы» в Ши́ро и перетащите в него EML из каталога «Письмо».\r\n"
                "В «Для сравнения» лежит версия с изменением одной копейки в документе Word. Она должна вызвать отказ.\r\n"
                "В «Вложения» находятся точные копии документов из исходного EML. Там только сводки.\r\n"
                "В «До отправки» находятся запрос теста, источник и локальная полная книга. Она содержит строки исходника.\r\n"
                f"В «Проверка на Windows» находятся снимки окна и сводка прогона. {sound}\r\n"
                f"В «Другие программы» находятся те же вложения, открытые в Writer и Calc {location}.\r\n"
            ).encode("utf-8-sig"),
        )
        (book, word), _, _ = attachments(folder)
        z.writestr(
            "Письмо/Черновик сверки 01.eml", read(folder / GROUP / RESULT / DRAFT)
        )
        z.writestr("Для сравнения/Подмена отчёта.eml", read(folder / "Изменено.eml"))
        z.writestr("Вложения/Sverka.xlsx", book)
        z.writestr("Вложения/Otchet.docx", word)
        z.writestr(
            "До отправки/Сверка.xlsx", read(folder / GROUP / RESULT / "Сверка.xlsx")
        )
        source = BOOK_IN if play.checked.get("direct") in ("xlsx", "columns") else FILE
        z.writestr("До отправки/" + source, read(folder / GROUP / source))
        query = "Итоги ₽ наибольшие 2"
        if columns:
            from .office_columns import SPEC

            lines = []
            for index, _, _, words, _, task in SPEC:
                reply = play.checked["speech"][task]["result"]
                outcome = reply["query"] if reply else "Столбцы не выбраны"
                lines.append(f"«{words}» → {outcome}")
                for name in (
                    f"spoken-{index}.wav",
                    f"spoken-{index}.json",
                    task + ".json",
                ):
                    z.writestr("Команды/" + name, read(folder / name, 160000))
            query = "\r\n".join(lines)
        z.writestr("До отправки/Запрос.txt", query.encode("utf-8-sig"))
        files = [e["detail"]["file"] for e in play.events if e["kind"] == "frame"]
        for f in [*files, "browser.png", "route.json", "verified.json"]:
            z.writestr("Проверка на Windows/" + f, read(folder / f, 2 << 20))
        for f in (
            "captured.json" if native else "external.json",
            "Writer.png",
            "Calc.png",
        ):
            z.writestr("Другие программы/" + f, read(external / f, 4 << 20))
        z.writestr("Закадровый голос.json", read(voice / "manifest.json"))


def main(episode=Playback, lines=UTTERANCES, narrator=narration):
    c = argparse.ArgumentParser(description=__doc__)
    c.add_argument("folder", type=Path)
    c.add_argument("--external", type=Path, required=True)
    c.add_argument("--voice", type=Path, required=True)
    c.add_argument("--base", type=Path, help="Локальные модели для нового комментария")
    c.add_argument("--out", type=Path, required=True)
    a = c.parse_args()
    play = episode(a.folder, a.external)
    if a.base:
        narrator(a.voice, a.base)
    a.out.parent.mkdir(exist_ok=True, parents=True)
    pictures(play, a.out)
    archive(play, a.voice, a.out)
    sizes = tuple(round(s[4] * FPS) for s in play.scenes)
    save_video(
        play,
        a.voice,
        a.out,
        audio=lambda voice, target: wav(voice, target, lines, play.scenes, sizes),
        sizes=sizes,
        render=episode.render,
    )


if __name__ == "__main__":
    main()
