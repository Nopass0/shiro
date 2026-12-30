"""Покадровая сверка одного WAV при отказе и при подтверждении поправки."""

from __future__ import annotations

import argparse
import json
import math
from functools import lru_cache
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
from PIL import Image, ImageDraw

from bench.office_catalog_movie import Story
from bench.office_clarify_movie import clock, line_block, read_audio
from bench.office_repair_runtime import VOICE, inspect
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
from bench.office_statement_movie import Work

SCRIPT = {
    "listed": (
        "Письмо или таблица?",
        "У письма и таблицы одно имя. Просьбу нужно понять по голосу.",
        2.4,
    ),
    "armed": ("Диктовка", "", 0),
    "offer": (
        "Ошибка в слове",
        "В записи звучит «сверь». Распознаватель выдал «свель». Ши́ро предлагает заменить одно слово.",
        3.1,
    ),
    "refused": (
        "Отказ принят",
        "Подсказка исчезла. Ничего не выбрано и не открыто.",
        1.8,
    ),
    "repeat": (
        "Вторая попытка",
        "Воспроизводим тот же WAV, на этот раз подтвердим поправку.",
        1.8,
    ),
    "again": (
        "Тот же вопрос",
        "Даже повтор ошибки не разрешает работу с файлом. Сначала примем исправление.",
        2.6,
    ),
    "review": (
        "Проверка имени",
        "База.eml и два показателя. Содержимое письма будет прочитано только после нажатия.",
        2.7,
    ),
    "scan": (
        "Чтение формы",
        "Ши́ро находит подписи и флажки на снимках своего окна.",
        0.9,
    ),
    "selection": (
        "Два показателя",
        "Оплата совпала. Сумма меньше на 110 ₽. В заявках тоже ошибка, но их не просили сверять.",
        3.3,
    ),
    "saved": (
        "Проверка XLSX",
        "Оба итога в книге проверены. Пять исходных файлов остались без изменений.",
        3.2,
    ),
}


class Repair(Work):
    def __init__(self, root):
        self.root = root
        proof = inspect(root)
        if proof != json.loads((root / "verified.json").read_bytes()):
            raise ValueError("Содержимое изменилось после проверки")
        self.proof = proof | {"cases": [{"audio": q} for q in proof["audio"]]}
        self.system = (
            "Windows Server 2025"
            if proof["transport"].startswith("Win32")
            else "Linux   /   egui CPU"
        )
        self.packets = [
            json.loads((root / f"voice-{n}.json").read_bytes()) for n in range(2)
        ]
        self.wav = Path("bench/fixtures/office") / VOICE
        self.clips = [read_audio(self.wav)] * 2
        waves = np.array([abs(x).max() for x in np.array_split(self.clips[0], 89)])
        self.pulses = (waves / waves.max()) ** 0.64
        self.scenes = []
        n = 0
        events = json.loads((root / "route.json").read_bytes())["events"]
        for e in events:
            d = e["detail"]
            if e["kind"] == "driver":
                self.scenes[-1]["click"] = d
            elif e["kind"] == "frame":
                tag = d["stage"]
                if tag == "listing":
                    continue
                if n:
                    tag = {"offer": "again", "listed": "repeat"}.get(tag, tag)
                title, note, seconds = SCRIPT[tag]
                self.scenes.append(
                    {
                        "n": n,
                        "tag": tag,
                        "title": title,
                        "note": note,
                        "seconds": seconds,
                        "path": root / d["file"],
                        "ms": e["ms"],
                    }
                )
                if tag == "refused":
                    n += 1
        if sum("click" in s for s in self.scenes) != proof["clicks"]:
            raise ValueError("Пропущено нажатие")
        self.speech = [i for i, s in enumerate(self.scenes) if s["tag"] == "armed"]
        self.sizes = [
            round(FPS * s["seconds"])
            if s["seconds"]
            else math.ceil(FPS * self.packets[s["n"]]["proposal_ms"] / 1000)
            for s in self.scenes
        ]
        self.cached = lru_cache(maxsize=2)(self.card)

    def base(self, k):
        img = Image.new("RGB", (W, H), BG)
        d = ImageDraw.Draw(img)
        s = self.scenes[k]
        write(d, 47, 31, "Ши́ро    /    Поправка с подтверждением", 32)
        write(d, 946, 40, self.system, 22, GREY, False, 1260)
        write(d, 1270, 40, "Сеанс   " + clock(s["ms"]), 22, VIOLET)
        d.line((47, 91, 1555, 91), LINE, 2)
        d.line((47, 811, 1555, 811), LINE, 2)
        note = (
            "Синтез Ши́ро cl15    /    Входной WAV без ускорения    /    Распознавание T-One по журналу"
            if s["tag"] == "armed"
            else "Монтаж снимков с паузами    /    Отмеченные кнопки нажимает тест    /    Учебные данные"
        )
        write(d, 47, 839, note, 21, GREY, False, 1435)
        write(d, 1451, 839, f"{k + 1:02} / {len(self.scenes)}", 21, VIOLET)
        return img

    def card(self, k, mark):
        img = self.base(k)
        d = ImageDraw.Draw(img)
        s = self.scenes[k]
        tag, n = s["tag"], s["n"]
        accent = GREEN if n else PEACH
        write(d, 48, 131, ("ОТКАЗ   /   01", "ПОДТВЕРЖДЕНИЕ   /   02")[n], 22, accent)
        last = line_block(d, 48, 197, s["title"], 695, 40, WHITE, True)
        last = line_block(d, 48, last + 24, s["note"], 701, 28)
        if last > 507:
            raise ValueError("Надпись слишком длинная")
        d.line((48, 504, 691, 504), LINE, 2)
        if tag in ("offer", "again"):
            audio = self.proof["audio"][n]
            a, b = "От конца WAV до подсказки", f"{audio['after_pcm_ms']} мс"
        elif tag in ("selection", "saved"):
            _, before, after, _ = self.proof["product"]["columns"][1]
            a, b = "Сумма в письме и после пересчёта", f"{before} ₽     /     {after} ₽"
        elif tag == "scan":
            a, b = "Форма в приложении", "Оплата    ·    Сумма"
        elif tag == "review":
            a, b = "Задание", "Сверь оплату и сумму"
        elif tag == "refused":
            a, b = "Разрешение на открытие", "Не получено"
        else:
            a, b = "Два похожих имени", "База.eml      База.xlsx"
        write(d, 48, 535, a, 24, GREY, False, 703)
        write(d, 48, 584, b, 31, accent, True, 700)
        point = None
        if target := s.get("click"):
            write(d, 48, 740, "Нажатие", 23, GREY, False)
            write(d, 184, 738, target["label"], 25, accent, True, 720)
            if mark:
                point = target["x"], target["y"]
        else:
            write(d, 48, 740, "Локально    /    Без отправки", 23, GREY, False)
        high = 640 if tag in ("offer", "again") else 770
        if target:
            high = min(832, max(high, int(target["y"]) + 38))
        place(img, 740, 108, s["path"], (203, 67, 884, high), point, accent, (811, 686))
        return img

    def save(self, prefix, preview):
        selected = ["offer", "refused", "again", "review", "selection", "saved"]
        if preview:
            sheet = Image.new("RGB", (1536, 576), BG)
            for i in range(len(self.scenes)):
                self.draw(i, 0.82)
        for j, tag in enumerate(selected):
            k = next(i for i, r in enumerate(self.scenes) if r["tag"] == tag)
            img = self.draw(k, 0.81)
            if preview:
                sheet.paste(img.resize((512, 288)), ((j % 3) * 512, (j // 3) * 288))
            else:
                img.save(prefix.with_name(prefix.name + "-" + tag + ".png"))
        if preview:
            sheet.save(prefix.with_suffix(".png"))
            return
        with ZipFile(prefix.with_suffix(".zip"), "x", compression=ZIP_DEFLATED) as out:
            out.writestr(
                "Прочти.txt",
                (
                    "Вымышленное задание для Ши́ро. Звук получен локальным синтезом cl15.\r\n"
                    "Фраза «Письмо База, сверь оплату и сумму» воспроизводилась дважды.\r\n"
                    "Первая подсказка отклонена. Вторая принята. Открытие разрешено отдельно.\r\n"
                    "Сверка.xlsx содержит лист учебных данных и отдельный лист сверки.\r\n"
                    "Заявки в этот раз не сверялись. Ожидаемая разница по сумме −110 ₽.\r\n"
                    "Письмо не отправлялось. Журнал проверок находится в verified.json.\r\n"
                ).encode("utf-8-sig"),
            )
            out.write(
                self.root / "Материалы" / "Сверка Shiro 01" / "Сверка.xlsx",
                "Сверка.xlsx",
            )
            out.write(self.root / "verified.json", "verified.json")
            out.write(self.wav, "Диктовка cl15.wav")
        save_video(
            self, self, prefix, audio=Story.audio, sizes=self.sizes, render=Work.draw
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("prefix", type=Path)
    p.add_argument("--preview", action="store_true")
    a = p.parse_args()
    Repair(a.root).save(a.prefix, a.preview)
