"""Демонстрация подтверждённых учебных кадров, звука и отметок стенда."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import wave
from functools import lru_cache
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

from . import client
from .client import BOOK, DRAFT, GROUP, LEAF, MAP, RESULT, require
from .narrate import SEED, SPOKEN

# Псевдокадры — только показ входных документов и итоговое сравнение.
# Для каждого исходного кадра берётся его собственная отметка времени.
DETAIL = {
    "selected": (
        0,
        "Склад.xlsx",
        "Из трёх столбцов Ши́ро выбрала доход и возврат. Оба итога по строкам не ниже 750,50 ₽.",
    ),
    "book": (
        1,
        "Вторая сверка",
        "Книга сохранена. Проверим один показатель по документу за смену.",
    ),
    "monitor": (
        2,
        "Снимок под углом",
        "Вход для зрения. Наклон экрана и помехи созданы программно. Физическая камера не подключена.",
    ),
    "photo": (
        3,
        "750,50 ₽",
        "На исправленном по перспективе кадре совпали подпись, сумма и валюта. Зрение не получало сумму из книги.",
    ),
    "duplicate": (
        None,
        "Два итога",
        "На листе две строки с одинаковой подписью. Подходящую нельзя угадывать по сумме из книги.",
    ),
    "ambiguous": (
        15,
        "Нужно уточнение",
        "Ши́ро остановила сверку. В клиенте предложено оставить в кадре одну строку.",
    ),
    "till": (
        None,
        "Печать кассы",
        "Ещё один учебный документ. Ши́ро ищет «Итог» или «Итого» и читает число справа. На самом чеке валюта не напечатана.",
    ),
    "paper": (
        None,
        "750,50 без ₽",
        "Число совпало. Без подтверждения валюты одного совпадения недостаточно для перехода к письму.",
    ),
    "qr_mode": (
        16,
        "Чек с QR",
        "Тест выбирает чтение одного кода. Вымышленные реквизиты не передаются по сети.",
    ),
    "qr_a": (
        None,
        "Сумма в коде изменена",
        "На бумаге 750,50. В учебном коде 750,51. Ши́ро закроет QR перед распознаванием текста.",
    ),
    "code_shift": (
        17,
        "Проверка остановлена",
        "У кода и строки итога разные суммы. Изменённый код сам по себе не разрешает ни одного действия.",
    ),
    "qr_b": (
        18,
        "Ложное совпадение",
        "Итог отсутствует. В коде 23,03. Две цены по 23,03 и сдача в той же сумме не доказывают итог.",
    ),
    "code_prices": (
        None,
        "Требуется другой снимок",
        "Строки с нужной подписью нет. Значение из кода в результат не попало.",
    ),
    "qr_c": (
        None,
        "Видна строка оплаты",
        "Безналичная оплата — 750,50. Подпись итога скрыта. Код и строку оплаты модель читает отдельно.",
    ),
    "code_transfer": (
        19,
        "Подсказка для проверки",
        "Сумма из кода встречается в печати. На экране показано только число. Проверку строки итога оставили человеку.",
    ),
    "qr_d": (
        20,
        "Чек повёрнут",
        "Угол поворота можно оценить по углам и ориентации кода. Содержимое QR не помогает распознавать цифры.",
    ),
    "code_matched": (
        21,
        "Итог и код совпали",
        "750,50 подтверждено дважды. Знака рубля на чеке нет. Переход к письму по-прежнему требует ручной проверки.",
    ),
    "changed": (
        5,
        "Новый снимок",
        "У строки «Итого» изменена последняя цифра. На листе осталась похожая сумма.",
    ),
    "difference": (
        6,
        "+0,01 ₽",
        "На снимке 750,51 ₽. По строкам книги 750,50 ₽. Клиент показывает фрагменты исходного кадра.",
    ),
    "refused": (
        7,
        "Письмо на паузе",
        "Тест нажимает «Подготовить письмо» без ручного подтверждения. Черновик не создаётся.",
    ),
    "guard": (
        None,
        "Остановка проверена",
        "После нажатия окно осталось на странице сверки. Прежний успешный ответ не разрешает действие.",
    ),
    "file": (
        8,
        "Новый файл",
        "Тест передал один правильный снимок. Повторная сверка снимает блокировку.",
    ),
    "attached": (
        11,
        "Отдельное окно",
        "Тест вызвал обработчик F8 для своего окна Win32. Ши́ро читает один кадр без ввода в кассовую программу.",
    ),
    "live": (
        None,
        "Касса в Win32",
        "Снимок окна другого процесса, созданного стендом. Тест подтвердил совпадение кадров до и после сверки.",
    ),
    "window": (
        9,
        "Совпало",
        "По изображению окна прочитано 750,50 ₽. Кадр кассы и результат проверки не попадут во вложение.",
    ),
    "back": (
        None,
        "Можно продолжить",
        "Сумма и валюта подтверждены. Тест явно открывает редактор письма.",
    ),
    "letter": (
        None,
        "Сводка по книге",
        "Адресатов нет. В приложенной таблице только сводка. Снимков и исходных строк в письме нет.",
    ),
    "saved": (
        10,
        "Файл сохранён",
        "Проверены исходник, новая книга, поля письма и вложение. Черновик EML остался на машине.",
    ),
}
SOURCE = {
    "monitor": "monitor.jpg",
    "duplicate": "duplicate.png",
    "till": "till.png",
    "changed": "changed.png",
    "live": "window.png",
    "qr_a": "code-shift.png",
    "qr_b": "code-prices.png",
    "qr_c": "code-transfer.png",
    "qr_d": "code-matched.png",
}
FISCAL = {k for k in DETAIL if k.startswith(("qr_", "code_"))}
WARN = {"changed", "difference", "duplicate", "ambiguous", "refused", "guard", "paper"}
WARN.update(FISCAL - {"qr_mode"})


def load(path):
    return json.loads(path.read_bytes())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class Reel:
    def __init__(self, folder, voices, *, fiscal=False):
        self.folder = folder
        self.draw = lru_cache(maxsize=3)(self.draw)
        self.verified = data = load(folder / "verified.json")
        require(
            client.verify(folder, data["seed"]) == data, "Повторная сверка не прошла"
        )
        self.native = data["direct"]
        events = load(folder / "route.json")["events"]
        self.frames = {}
        self.inputs = {}
        for i, event in enumerate(events):
            detail = event["detail"]
            if event["kind"] == "provide":
                self.inputs[detail["fixture"]] = event["ms"]
            if event["kind"] == "attach":
                self.inputs["window.png"] = event["ms"]
            if event["kind"] != "frame":
                continue
            point = None
            for item in events[i + 1 :]:
                if item["kind"] in {"frame", "provide", "attach"}:
                    break
                if item["kind"] == "driver":
                    point = tuple(item["detail"][axis] for axis in ("x", "y"))
                    break
            self.frames[detail["stage"]] = detail["file"], event["ms"], point
        self.names = [
            name
            for name in DETAIL
            if name not in ({"file"} if self.native else {"attached", "live", "window"})
            and (name not in {"till", "paper"} or "paper" in self.frames)
            and (name not in FISCAL or "qr_mode" in self.frames)
        ]
        if fiscal:
            require("qr_mode" in self.frames, "Нет проверки QR")
            self.names = [
                key
                for key in self.names
                if key in FISCAL or key in {"selected", "book"}
            ]
        self.clips = []
        self.sizes = []
        meta = load(voices / "manifest.json")
        require(
            meta["model"] == ID and meta["purpose"] == "narration", "Нужна озвучка cl15"
        )
        for name in self.names:
            index = DETAIL[name][0]
            if index is None:
                self.clips.append(None)
                self.sizes.append(round(3.25 * FPS))
                continue
            row = meta["clips"][index]
            require(
                (row["mode"], row["text"]) == SPOKEN[index]
                and row["seed"] == SEED + index,
                "Заменена реплика",
            )
            path = voices / f"{index:02}.wav"
            require(digest(path) == row["sha256"], "Другой звук")
            with wave.open(str(path), "rb") as f:
                require(
                    f.getframerate() == RATE
                    and f.getnchannels() == 1
                    and f.getsampwidth() == 2,
                    "Другой формат",
                )
            voice = read_audio(path)
            self.clips.append(voice)
            self.sizes.append(math.ceil(FPS * max(3.14, len(voice) / RATE + 0.9)))

    def track(self, path):
        audio = np.zeros(sum(self.sizes) * RATE // FPS, "<i2")
        for k, voice in enumerate(self.clips):
            if voice is None:
                continue
            i = sum(self.sizes[:k]) * RATE // FPS + RATE // 4
            audio[i : i + len(voice)] = voice.astype("<i2")
        with wave.open(str(path), "wb") as f:
            f.setparams((1, 2, RATE, 0, "NONE", "not compressed"))
            f.writeframes(audio.tobytes())

    def draw(self, k, mark):
        name = self.names[k]
        color = PEACH if name in WARN else GREEN
        canvas = Image.new("RGB", (W, H), BG)
        d = ImageDraw.Draw(canvas)
        write(d, 37, 30, "Ши́ро    /    Сверка суммы по снимку", 31)
        os_label = "Windows Server 2025" if self.native else "Linux · отрисовка egui"
        write(d, 971, 36, os_label, 22, VIOLET)
        write(d, 1298, 36, "Учебный сеанс", 22, GREY, False)
        d.line((38, 81, 1562, 81), LINE, 2)
        d.line((38, 815, 1562, 815), LINE, 2)
        d.line((38, 815, 38 + round(1524 * (k + 1) / len(self.names)), 815), color, 4)
        write(
            d,
            38,
            845,
            "Монтаж по кадрам    /    Кольцо отмечает нажатие стенда    /    Озвучка cl15 добавлена после проверки",
            21,
            GREY,
            False,
            1408,
        )
        write(d, 1452, 843, f"{k + 1:02} / {len(self.names)}", 22, color)
        if name in SOURCE:
            file = SOURCE[name]
            label = "ОКНО КАССЫ" if name == "live" else "ВХОДНОЕ ИЗОБРАЖЕНИЕ"
            ms = self.inputs[file]
            point = None
            with Image.open(self.folder / file) as view:
                crop = (0, 0, view.width, view.height)
        else:
            file, ms, point = self.frames[name]
            label = "ОКНО КЛИЕНТА"
            crop = (0, 0, 892, 832)
            if name in FISCAL:
                # Увеличение исходного фрагмента применяется только в ролике.
                # Геометрия захвата окна и входы распознавателя не меняются.
                crop = (208, 84, 882, 588)
                label = "ФРАГМЕНТ ОКНА"
                if k + 1 == len(self.names):
                    point = None
        write(d, 43, 145, label, 20, color)
        _, heading, description = DETAIL[name]
        bottom = line_block(d, 43, 207, heading, 631, 42, WHITE, True)
        bottom = line_block(d, 43, bottom + 28, description, 598, 27)
        require(bottom <= 602, "Длинная подпись")
        d.line((43, 632, 579, 632), LINE, 2)
        write(d, 43, 665, "Время в исходном сеансе", 22, GREY, False)
        write(d, 43, 712, clock(ms), 37, color)
        areax = 627
        place(
            canvas,
            areax,
            93,
            self.folder / file,
            crop,
            point if mark else None,
            color,
            area=(938, 710),
        )
        return canvas

    def share(self, prefix):
        for name in (
            "photo",
            "ambiguous",
            "difference",
            "guard",
            "window" if self.native else "file",
            "saved",
        ):
            if name not in self.names:
                continue
            self.draw(self.names.index(name), True).save(
                prefix.with_name(prefix.name + "-" + name + ".png")
            )
        save_video(
            self,
            None,
            prefix,
            audio=lambda _, p: self.track(p),
            sizes=self.sizes,
            render=lambda r, i, t: r.draw(i, t > 0.70),
        )
        files = {"inputs.json", "route.json", "verified.json", *MAP}
        if "qr_mode" in self.frames:
            files.update(client.SCAN)
            for name in ("code_shift", "code_prices", "code_transfer", "code_matched"):
                self.draw(self.names.index(name), False).save(
                    prefix.with_name(prefix.name + "-" + name + ".png")
                )
        if "paper" in self.frames:
            files.add("till.png")
        if "paper" in self.names:
            self.draw(self.names.index("paper"), False).save(
                prefix.with_name(prefix.name + "-paper.png")
            )
        files.update(
            event["detail"]["file"]
            for event in load(self.folder / "route.json")["events"]
            if event["kind"] == "frame"
        )
        if self.native:
            files.add("window.png")
        for summary in ("replay.json", "paper.json", "fiscal.json"):
            if (self.folder / summary).is_file():
                files.add(summary)
        files.add(f"{GROUP}/{LEAF}")
        for i in (BOOK, DRAFT):
            files.add(f"{GROUP}/{RESULT}/{i}")
        with ZipFile(prefix.with_suffix(".zip"), "x", ZIP_DEFLATED) as package:
            package.writestr(
                "УЧЕБНЫЙ СЕАНС.txt",
                "Все примеры вымышлены. Входные файлы и кадры принадлежат изолированному стенду. "
                "Фото монитора создано программно. Целостность нового XLSX и сводного вложения EML проверена. "
                "Черновик без адреса не отправлялся.\n"
                f"Источник кадров — {self.verified['transport']}.\n",
            )
            for item in sorted(files):
                package.write(self.folder / item, item)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("voices", type=Path)
    p.add_argument("prefix", type=Path)
    p.add_argument("--preview", action="store_true")
    p.add_argument("--fiscal", action="store_true")
    args = p.parse_args()
    reel = Reel(args.folder, args.voices, fiscal=args.fiscal)
    for i, name in enumerate(reel.names):
        reel.draw(i, False)
        image = reel.draw(i, True)
        if args.preview:
            image.resize((640, 360), Image.Resampling.LANCZOS).save(
                args.prefix.with_name(f"{args.prefix.name}-{name}.png")
            )
    print("Число кадров", sum(reel.sizes), "длительность", sum(reel.sizes) / FPS)
    if not args.preview:
        reel.share(args.prefix)


if __name__ == "__main__":
    main()
