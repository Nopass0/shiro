"""Отмеченные нажатия, реальные снимки и файлы после отмены и восстановления."""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from functools import lru_cache
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
from PIL import Image, ImageDraw

from bench.office_catalog_movie import Story
from bench.office_clarify_movie import clock, line_block, read_audio
from bench.office_conditional import FOLDERS, REPORT_FOLDERS, inspect
from bench.office_request_movie import (
    BG,
    FPS,
    GREEN,
    GREY,
    LINE,
    PEACH,
    VIOLET,
    WHITE,
    H,
    W,
    place,
    save_video,
    write,
)

# Время этих сцен предназначено для чтения. Время опыта написано на экране.
SCRIPT = {
    "listed": (
        "Диктовка в папке",
        "Восток.eml и Восток.xlsx лежат рядом. Одного имени недостаточно.",
        2.6,
    ),
    "armed": ("Голосовая команда", "", 0),
    "review": (
        "Выбрано письмо",
        "По голосу Ши́ро предлагает файл и показатель. Само письмо открывается по кнопке.",
        3.0,
    ),
    "scan": (
        "Выбор по снимку",
        "Ши́ро читает подпись флажка, проверяет окно повторно и отмечает доход.",
        1.1,
    ),
    "decision": (
        "Итог отличается",
        "По строкам получилось 945,00 ₽. В письме было 950,00 ₽. Условие для черновика выполнено.",
        3.8,
    ),
    "saved": (
        "Проверенная книга",
        "Черновик уже виден, файл письма ещё не записан. Отдельной кнопкой проверим отчёт для Word.",
        3.1,
    ),
    "word": (
        "Перед записью",
        "Ши́ро открыла сохранённую книгу и пересчитала доход. В отчёт попадут только итоги.",
        3.2,
    ),
    "docx": (
        "Документ готов",
        "Просмотр по кнопке покажет содержание сохранённого DOCX. Без передачи исходной книги браузеру.",
        3.1,
    ),
    "browser": ("Содержимое DOCX", "", 4.6),
    "viewed": (
        "Возврат в Ши́ро",
        "Просмотр закрыт. Книга и документ на диске проверены ещё раз.",
        2.0,
    ),
    "back": (
        "Письмо без адресата",
        "Только сводный XLSX во вложении. Файл Word остаётся отдельно.",
        3.1,
    ),
    "draft": (
        "Три файла на диске",
        "Внешней отправки нет. Проверим, как отменить сохранение и вернуть результат.",
        2.8,
    ),
    "ask": (
        "Проверка папки",
        "Тест разрешает смену имени. Удаления данных не будет.",
        2.3,
    ),
    "archived": (
        "Папка переименована",
        "Содержимое каждого файла сверено с сохранённой копией. Вернём прежнее имя.",
        2.6,
    ),
    "again": (
        "Второе подтверждение",
        "Если изменился хотя бы один из трёх файлов, Ши́ро остановит перенос.",
        2.1,
    ),
    "restored": (
        "Всё на месте",
        "Книга, документ и черновик восстановлены без изменения данных. Исходное письмо не тронуто.",
        2.6,
    ),
}
SECOND = {
    "listed": (
        "Контрольный повтор",
        "В другом письме изменён один итог. Запись и команда те же.",
        2.2,
    ),
    "review": (
        "Та же просьба",
        "Черновик нужен, только если различаются итоги дохода.",
        2.5,
    ),
    "decision": (
        "Доход совпал",
        "945,00 ₽ в обоих расчётах. Расхождение по возвратам не относится к запросу.",
        3.4,
    ),
    "saved": (
        "Только книга",
        "Исходное письмо не изменено. Отчёт Word и черновик не предложены.",
        3.5,
    ),
}
FILES = ("Сверка.xlsx", "Отчёт по сверке.docx", "Черновик сверки 01.eml")

REPORT = {
    "listed": (
        "Март   /   Три файла",
        "В папке две версии письма и таблица. Имя и тип файла в этой команде произнесены вслух.",
        2.6,
    ),
    "armed": SCRIPT["armed"],
    "review": (
        "Имя и показатель",
        "Весна.eml и расходы. Проверь предложение перед тем, как открыть письмо.",
        3.0,
    ),
    "scan": (
        "Чтение флажков",
        "Ши́ро проверяет подпись и отметку на снимке своего окна.",
        1.2,
    ),
    "decision": (
        "Есть расхождение",
        "Сумма четырёх строк меньше итога на 26,15 ₽. После записи книги откроется отчёт.",
        3.6,
    ),
    "word": (
        "Отчёт до записи",
        "Ши́ро показала отчёт. Перед записью DOCX тест добавляет в папку посторонний файл.",
        3.6,
    ),
    "blocked": (
        "Изменение в папке",
        "Запись остановлена. Ши́ро оставила книгу и посторонний файл на месте.",
        4.0,
    ),
    "confirm": (
        "Повторное согласие",
        "Тест убрал только свой временный файл. Чтобы продолжить, нужно снова нажать кнопку.",
        3.8,
    ),
    "docx": (
        "Отчёт сохранён",
        "Следующая кнопка открывает отдельное окно браузера. Туда попадут только итоги.",
        3.1,
    ),
    "browser": SCRIPT["browser"],
    "viewed": (
        "Результат проверен",
        "После просмотра книга и отчёт совпадают с сохранёнными копиями.",
        2.8,
    ),
    "back": (
        "Два новых файла",
        "Исходное письмо не изменено. Черновик не запрашивали и не создавали.",
        2.6,
    ),
    "saved": SECOND["saved"],
}
REPEAT = {
    "listed": (
        "Апрель   /   Повтор",
        "В учебной таблице заменили один итог. Голосовую команду повторяем без изменений.",
        3.3,
    ),
    "review": (
        "Тот же запрос",
        "Снова проверяем расходы. На этот раз есть ошибка только в соседнем столбце.",
        2.7,
    ),
    "decision": (
        "Суммы совпадают",
        "Расходы по строкам и в итоге равны 10 323,85 ₽. Ошибка в доходах на 1 ₽ не запускает отчёт.",
        3.6,
    ),
    "saved": (
        "Только книга",
        "В апреле потребовался один файл. Оба исходных письма и соседние таблицы проверены побайтно.",
        3.8,
    ),
}


class Work:
    def __init__(self, root, report=False):
        self.root = root
        self.report = report
        self.proof = inspect(root, statement=not report, report=report)
        script, second = (REPORT, REPEAT) if report else (SCRIPT, SECOND)
        if self.proof != json.loads((root / "verified.json").read_bytes()):
            raise ValueError("Файлы отличаются от проверенных")
        self.system = (
            "Windows Server 2025"
            if self.proof["transport"].startswith("Win32")
            else "Локальный тест в Linux"
        )
        self.edge = self.proof["cases"][0]["proof"]["browser"]["version"]
        self.packets = [
            json.loads((root / f"voice-{n}.json").read_bytes()) for n in range(2)
        ]
        self.clips = [
            read_audio(Path("bench/fixtures/office") / entry["audio"]["wav"])
            for entry in self.proof["cases"]
        ]
        if not np.array_equal(*self.clips):
            raise ValueError("Диктовка изменилась")
        waves = np.array([abs(x).max() for x in np.array_split(self.clips[0], 89)])
        self.pulses = (waves / waves.max()) ** 0.64
        route = json.loads((root / "route.json").read_bytes())
        n = -1
        count = Counter()
        self.scenes = []
        for e in route["events"]:
            kind, d = e["kind"], e["detail"]
            if kind == "drop":
                n += 1
            elif kind == "frame":
                tag = d["stage"]
                if tag == "listing":
                    continue
                if tag == "ask" and count["ask"]:
                    tag = "again"
                count[tag] += 1
                title, note, seconds = (
                    second.get(tag, script[tag]) if n else script[tag]
                )
                self.scenes.append(
                    {
                        "n": n,
                        "tag": tag,
                        "ms": e["ms"],
                        "title": title,
                        "note": note,
                        "seconds": seconds,
                        "path": root / d["file"],
                    }
                )
            elif kind == "driver":
                self.scenes[-1]["click"] = d
        i = next(i for i, s in enumerate(self.scenes) if s["tag"] == "viewed")
        title, note, seconds = script["browser"]
        self.scenes.insert(
            i,
            {
                "n": 0,
                "tag": "browser",
                "ms": self.scenes[i]["ms"],
                "title": title,
                "note": note,
                "seconds": seconds,
                "path": root / "browser.png",
            },
        )
        if sum("click" in s for s in self.scenes) != self.proof["clicks"]:
            raise ValueError("Не все нажатия вошли в монтаж")
        self.speech = [i for i, s in enumerate(self.scenes) if s["tag"] == "armed"]
        self.sizes = [
            round(FPS * s["seconds"] * 0.79)
            if s["seconds"]
            else math.ceil(FPS * self.packets[s["n"]]["proposal_ms"] / 1000)
            for s in self.scenes
        ]
        self.cached = lru_cache(maxsize=2)(self.card)

    def base(self, k):
        v = self.scenes[k]
        img = Image.new("RGB", (W, H), BG)
        d = ImageDraw.Draw(img)
        write(
            d,
            47,
            31,
            "Ши́ро    /    Проверка перед сохранением"
            if self.report
            else "Ши́ро    /    От письма до отчёта",
            32,
        )
        write(d, 946, 40, self.system, 22, GREY, False, 1260)
        write(d, 1270, 40, "Сеанс   " + clock(v["ms"]), 22, VIOLET)
        d.line((47, 91, 1555, 91), LINE, 2)
        d.line((47, 811, 1555, 811), LINE, 2)
        if v["tag"] == "armed":
            caption = "Ввод cl15 в исходном темпе    /    Время распознавания по журналу T-One    /    Без микрофона"
        elif v["tag"] == "browser":
            caption = "Кадр самой страницы    /    Собственный профиль браузера    /    Доступ страницы к сети отключён"
        else:
            caption = "Снимки с паузами для чтения    /    Тест нажимает отмеченные кнопки    /    Учебные данные"
        write(d, 47, 839, caption, 21, GREY, False, 1435)
        write(d, 1451, 839, f"{k + 1:02} / {len(self.scenes)}", 21, VIOLET)
        return img

    def speech_frame(self, k, pct):
        row = self.scenes[k]
        n = row["n"]
        clip = self.proof["cases"][n]["audio"]
        ms = round(pct * self.sizes[k] * 1000 / FPS)
        heard = [
            e["text"]
            for e in self.packets[n]["events"]
            if e["event"] in ("partial", "heard") and e["ms"] <= ms
        ]
        img = self.base(k)
        d = ImageDraw.Draw(img)
        write(d, 47, 197, ("Ввод по голосу", "Повтор одной записи")[n], 42)
        write(d, 1193, 207, clock(ms) + "    /    " + clock(clip["plan_ms"]), 25, GREY)
        progress = (ms - 256) / clip["pcm_duration_ms"]
        for i, val in enumerate(self.pulses):
            x = 53 + i * 17
            d.line(
                (x, 420 - val * 114, x, 420 + val * 114),
                GREEN if i < progress * 89 else LINE,
                8,
            )
        line_block(d, 49, 607, heard[-1] if heard else "Слушаю…", 1542, 43, WHITE, True)
        return img

    def card(self, k, mark):
        img = self.base(k)
        d = ImageDraw.Draw(img)
        s = self.scenes[k]
        tag = s["tag"]
        n = s["n"]
        target = s.get("click")
        accent = GREEN if not n else PEACH
        if tag == "browser":
            title = (
                "Edge" if self.edge.startswith("Edg/") else "Chromium"
            ) + "    /    Просмотр сохранённой сводки"
            write(d, 47, 136, title, 32)
            write(d, 1180, 144, self.edge, 19, GREY, False)
            place(img, 48, 208, s["path"], (21, 21, 1003, 474), area=(1504, 571))
            return img
        write(d, 48, 131, ("ПРОВЕРКА   01", "ПОВТОР   02")[n], 22, accent)
        bottom = line_block(d, 48, 206, s["title"], 698, 39, WHITE, True)
        bottom = line_block(d, 48, bottom + 18, s["note"], 694, 28)
        if bottom > 492:
            raise ValueError(s["note"])
        total = 0
        if tag in ("saved", "word", "blocked", "confirm"):
            total = 1
        elif tag in ("docx", "viewed", "back"):
            total = 2
        elif tag in ("draft", "ask", "archived", "again", "restored"):
            total = 3
        if total:
            name = (
                "Отменено Shiro 01"
                if tag in ("archived", "again")
                else "Сверка Shiro 01"
            )
            write(d, 48, 496, name, 25, GREY, False)
            for i, file in enumerate(FILES[:total]):
                y = 550 + i * 48
                d.rounded_rectangle((51, y + 6, 69, y + 24), 5, accent)
                write(d, 94, y, file, 25)
            if tag == "blocked":
                write(d, 94, 598, "Только тест.txt    /    посторонний", 24, PEACH)
                elapsed = self.proof["cases"][n]["proof"]["refuse_ms"]
                write(
                    d, 94, 653, f"До отказа на экране   {elapsed} мс", 23, GREY, False
                )
        else:
            proof = self.proof["cases"][n]["proof"]
            write(
                d,
                48,
                513,
                ("Выбраны расходы" if self.report else "Выбран доход")
                if tag != "listed"
                else "Два похожих имени",
                24,
                GREY,
                False,
            )
            value = (
                f"{proof['former']} ₽     /     {proof['computed']} ₽"
                if tag != "listed"
                else (
                    "Весна.eml     Весна.xlsx"
                    if self.report
                    else "Восток.eml     Восток.xlsx"
                )
            )
            if tag == "review":
                value = f"После звука   {self.proof['cases'][n]['audio']['after_pcm_ms']} мс"
            if tag == "scan":
                value = "Распознавание подписи и флажка"
            write(d, 48, 573, value, 29, accent)
        point = None
        if target:
            write(d, 48, 740, "Нажатие", 23, GREY, False)
            write(d, 183, 738, target["label"], 25, accent, True, 708)
            if mark:
                point = (target["x"], target["y"])
        else:
            write(d, 48, 740, "Без внешней отправки", 23, GREY, False)
        high = (
            747
            if tag in ("review", "scan", "decision", "saved", "back", "listed")
            else 622
        )
        if target:
            high = max(high, int(target["y"]) + 38)
        place(img, 740, 108, s["path"], (203, 67, 884, high), point, accent, (811, 686))
        return img

    def draw(self, k, pct):
        s = self.scenes[k]
        img = (
            self.speech_frame(k, pct)
            if s["tag"] == "armed"
            else self.cached(k, pct > 0.60).copy()
        )
        prog = (sum(self.sizes[:k]) + self.sizes[k] * pct) / sum(self.sizes)
        ImageDraw.Draw(img).rectangle((0, H - 8, round(prog * W), H), GREEN)
        return img

    def save(self, prefix, preview):
        selected = [
            ("word", "word"),
            ("browser", "browser"),
            ("back", "email"),
            ("archived", "undo"),
            ("restored", "restore"),
            ("saved", "equal"),
        ]
        if self.report:
            selected = [
                ("review", "review"),
                ("decision", "selection"),
                ("word", "word"),
                ("blocked", "blocked"),
                ("browser", "browser"),
                ("saved", "equal"),
            ]
        if preview:
            sheet = Image.new("RGB", (1392, 522), BG)
            for i in range(len(self.scenes)):
                self.draw(i, 0.71)
        for i, (tag, key) in enumerate(selected):
            k = next(
                i
                for i, r in enumerate(self.scenes)
                if r["tag"] == tag and r["n"] == int(key == "equal")
            )
            img = self.draw(k, 0.83)
            if preview:
                sheet.paste(img.resize((464, 261)), ((i % 3) * 464, (i // 3) * 261))
            else:
                img.save(prefix.with_name(prefix.name + "-" + key + ".png"))
        if preview:
            sheet.save(prefix.with_suffix(".png"))
            return
        with ZipFile(prefix.with_suffix(".zip"), "x", compression=ZIP_DEFLATED) as out:
            details = (
                "В марте разница −26,15 ₽. После подтверждения сохранены книга и отчёт Word.\r\n"
                "В апреле расходы совпали, хотя доход расходился на 1 ₽. Сохранена только книга.\r\n"
                "Учебные строки есть в обеих книгах. Письма в архив не входят. Внешней отправки не было.\r\n"
                if self.report
                else "В первой папке есть расхождение. Книга, отчёт Word и черновик проверены после восстановления.\r\n"
                "Во второй папке доход совпал. В ней только сверенная книга.\r\n"
                "Внешней отправки не было. Открытие EML может запустить почтовое приложение.\r\n"
            )
            out.writestr(
                "Прочти.txt",
                (
                    "Учебная проверка Ши́ро. Все файлы и названия вымышлены.\r\n"
                    + details
                ).encode("utf-8-sig"),
            )
            for name in REPORT_FOLDERS if self.report else FOLDERS:
                root = self.root / name / "Сверка Shiro 01"
                for path in sorted(root.iterdir()):
                    out.write(path, path.relative_to(self.root))
            out.write(self.root / "verified.json", "verified.json")
            out.write(self.root / "browser.png", "Браузер.png")
        save_video(
            self, self, prefix, audio=Story.audio, sizes=self.sizes, render=Work.draw
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("prefix", type=Path)
    p.add_argument("--preview", action="store_true")
    p.add_argument("--report", action="store_true")
    args = p.parse_args()
    Work(args.root, report=args.report).save(args.prefix, args.preview)
