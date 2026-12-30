"""Воспроизведение четырёх диктовок и проверок на кадрах своего окна."""

import argparse
import json
import math
import wave
from functools import lru_cache
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
from PIL import Image, ImageDraw

from bench.office_catalog import SCENES, inspect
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

# Время диктовки следует журналу. Кадры между диктовками замедлены для чтения.
# Номера экранов и точек берутся из проверенного протокола, координат здесь нет.
CUTS = [
    (
        0,
        "listed",
        2.8,
        "Два файла «Смена»",
        "В учебной папке есть таблица и письмо с одним именем. Проверим, что Ши́ро выберет по голосу.",
    ),
    (0, "armed", 0, "", ""),
    (
        0,
        "unavailable",
        3.2,
        "Такой таблицы нет",
        "В списке нет «Зари». Ши́ро не подставляет соседний файл. Чтение таблицы не началось.",
    ),
    (
        1,
        "listed",
        1.6,
        "Вторая попытка",
        "Тест снова включает диктовку для этого списка.",
    ),
    (1, "armed", 0, "", ""),
    (
        1,
        "review",
        2.5,
        "Выбрана таблица",
        "В списке осталась «Смена.csv». Ши́ро показывает задание. Содержимое файла пока закрыто.",
    ),
    (
        1,
        "scan",
        2.6,
        "Сверка по окну",
        "Ши́ро читает подписи и состояния флажков на снимке. Проверяет, что отмечена только выручка.",
    ),
    (
        1,
        "opened",
        3,
        "Разница в пять",
        "Сумма по строкам меньше заявленного итога. Новая книга сохранит проверенные значения.",
    ),
    (
        1,
        "saved",
        1.6,
        "Отдельная книга",
        "Исходная таблица сохранена без изменений. Тест просит подготовить черновик.",
    ),
    (
        1,
        "letter",
        3.7,
        "В письме только итог",
        "Нет адресата. Вложение содержит сводку без исходных строк. Тест подтверждает сохранение локального файла.",
    ),
    (
        1,
        "draft",
        1.8,
        "Проверка отмены",
        "Черновик и книга готовы. Запросим отмену сохранения.",
    ),
    (
        1,
        "confirm",
        1.8,
        "Нужно подтверждение",
        "Тест подтверждает перенос папки результата. Файлы останутся доступны.",
    ),
    (
        1,
        "rollback",
        1.8,
        "Можно вернуть",
        "Оба файла перенесены в отдельную папку отменённых результатов.",
    ),
    (
        2,
        "listed",
        1.6,
        "Вторая папка",
        "В новом списке есть книга Excel. Тест включает диктовку.",
    ),
    (2, "armed", 0, "", ""),
    (
        2,
        "review",
        2,
        "Выбрана книга",
        "Ши́ро предложила проверить доход в книге «Склад.xlsx».",
    ),
    (
        2,
        "scan",
        1.8,
        "Проверка поля",
        "На экране есть несколько столбцов. Нужен только «Доход, ₽».",
    ),
    (
        2,
        "opened",
        3,
        "Полрубля разницы",
        "Сумма доходов на 50 копеек выше итога. Тест подтверждает сохранение.",
    ),
    (
        2,
        "saved",
        1.8,
        "Итог оставлен",
        "Эта копия остаётся на месте. Проверены оба листа сохранённой книги.",
    ),
    (
        3,
        "listed",
        1.6,
        "Снова два имени",
        "В папке за июль проверим второе значение слова «Смена».",
    ),
    (3, "armed", 0, "", ""),
    (
        3,
        "review",
        2.6,
        "Теперь письмо",
        "В списке осталась «Смена.eml». Открытие требует отдельного подтверждения.",
    ),
    (
        3,
        "scan",
        2.6,
        "Таблица из письма",
        "Ши́ро сверяет столбец возвратов во вложении. Текст письма не даёт команд приложению.",
    ),
    (
        3,
        "opened",
        3,
        "Отрицательные суммы",
        "Указано минус одиннадцать. Сумма строк равна минус десяти. Разница положительная.",
    ),
    (
        3,
        "saved",
        1.6,
        "Ещё одна отмена",
        "Исходное письмо не изменено. Тест запрашивает перенос новой книги.",
    ),
    (
        3,
        "confirm",
        1.6,
        "Подтверждение",
        "Проверяем, что перенос выполнится только после второго нажатия.",
    ),
    (
        3,
        "rollback",
        1.7,
        "Книга сохранена",
        "Результат доступен в папке отменённых проверок.",
    ),
    (3, "audit", 6, "", ""),
]
COLORS = (PEACH, GREEN, VIOLET, "#7dd1ff")
LABELS = ("Нет совпадения", "CSV", "XLSX", "EML")


class Story:
    def __init__(self, root):
        self.root = root
        proof = self.proof = inspect(root)
        if proof != json.loads((root / "verified.json").read_bytes()):
            raise ValueError("Сводка не совпала с проверкой")
        self.os = (
            "Windows Server 2025" if proof["transport"].startswith("Win32") else "Linux"
        )
        self.commands = proof["commands"]
        # В комплектной Noto Sans нет математического знака U+2212.
        # Оставляем числа и разрядность из протокола, меняем только глиф.
        self.display = [
            {k: v.replace("−", "-") if isinstance(v, str) else v for k, v in p.items()}
            for p in proof["products"]
        ]
        self.packets = [
            json.loads((root / f"dictation-{n}.json").read_bytes()) for n in range(4)
        ]
        self.sizes = [
            math.ceil(self.packets[n]["proposal_ms"] * FPS / 1000)
            if kind == "armed"
            else round(seconds * FPS)
            for n, kind, seconds, *_ in CUTS
        ]
        self.speech = [i for i, scene in enumerate(CUTS) if scene[1] == "armed"]
        self.clips = [
            read_audio(Path("bench/fixtures/office") / r["wav"]) for r in self.commands
        ]
        self.amplitudes = []
        for clip in self.clips:
            peak = np.array([abs(c).max() for c in np.array_split(clip, 88)])
            self.amplitudes.append((peak / peak.max()) ** 0.53)

        self.frames, self.controls = {}, {}
        route = json.loads((root / "route.json").read_bytes())["events"]
        turn, previous = -1, None
        for event in route:
            detail = event["detail"]
            if event["kind"] == "frame":
                tag = detail["stage"]
                if tag == "listed":
                    turn += 1
                previous = (turn, tag)
                self.frames.setdefault(previous, []).append(detail["file"])
            elif event["kind"] == "driver":
                self.controls[previous] = detail
        if (
            set(self.controls) - {c[:2] for c in CUTS}
            or len(self.controls) != proof["driver_clicks"]
        ):
            raise ValueError("Не все подтверждения попали в монтаж")
        self.cached_panel = lru_cache(maxsize=2)(self.panel)

    def audio(self, path):
        from scipy.signal import resample_poly

        track = np.zeros(sum(self.sizes) * RATE // FPS, dtype="<i2")
        for scene, clip in zip(self.speech, self.clips, strict=True):
            y = np.clip(np.rint(resample_poly(clip, 3, 2)), -32768, 32767).astype("<i2")
            start = sum(self.sizes[:scene]) * RATE // FPS + 256 * RATE // 1000
            if start + len(y) > sum(self.sizes[: scene + 1]) * RATE // FPS:
                raise ValueError("Диктовка не поместилась в сцену")
            track[start : start + len(y)] = y
        with wave.open(str(path), "wb") as f:
            f.setparams((1, 2, RATE, 0, "NONE", "not compressed"))
            f.writeframes(track.tobytes())

    def header(self, scene):
        n, kind, *_ = CUTS[scene]
        img = Image.new("RGB", (W, H), BG)
        d = ImageDraw.Draw(img)
        write(d, 47, 33, "Ши́ро    /    Выбор файла голосом", 31)
        write(d, 825, 40, "Учебная папка", 21, GREY, False)
        write(d, 1063, 40, self.os, 21, GREY, False)
        write(d, 1380, 39, "892 × 832", 22, VIOLET)
        d.line((46, 92, 1555, 92), LINE, 2)
        d.line((46, 810, 1555, 810), LINE, 2)
        if kind == "armed":
            footer = "Запись cl15 в исходном темпе     /     Подача звука программно     /     Микрофон не подключён"
        elif kind == "audit":
            footer = "Четыре отобранных записи из двадцати     /     Тест связности     /     Без оценки точности распознавания"
        else:
            footer = "Фрагменты окна с паузами для чтения     /     Кольцо отмечает нажатие теста     /     Внешних отправок нет"
        write(d, 47, 839, footer, 21, GREY, False, 1450)
        write(d, 1460, 839, f"{scene + 1} / {len(CUTS)}", 21, VIOLET)
        if kind != "audit":
            write(d, 49, 142, f"ДИКТОВКА   {n + 1} / 4", 22, COLORS[n])
        return img

    def speak(self, scene, pct):
        n = CUTS[scene][0]
        packet = self.packets[n]
        cmd = self.commands[n]
        img = self.header(scene)
        d = ImageDraw.Draw(img)
        ms = round(pct * self.sizes[scene] * 1000 / FPS)
        partials = [
            s["text"]
            for s in packet["events"]
            if s["event"] in {"partial", "heard"} and s["ms"] <= ms
        ]
        phrase = partials[-1] if partials else "Слушаю…"
        progress = max(0, min(1, (ms - 256) / cmd["pcm_duration_ms"]))
        write(d, 47, 227, "Распознавание T-One", 34)
        write(d, 50, 305, clock(ms) + "    /    " + clock(cmd["plan_ms"]), 24, GREY)
        for j, peak in enumerate(self.amplitudes[n]):
            x = 52 + j * 7.45
            pen = COLORS[n] if j < len(self.amplitudes[n]) * progress else "#31445d"
            d.line((x, 453 - 97 * peak, x, 453 + 97 * peak), pen, 4)
        end = line_block(d, 49, 600, phrase, 720, 35, WHITE, True)
        if end > 808:
            raise ValueError(phrase)
        self.place_frame(img, n, "armed", 0, False)
        return img

    def place_frame(self, img, n, kind, k, mark):
        detail = self.controls.get((n, kind))
        click = (detail["x"], detail["y"]) if detail and mark else None
        upper = 70
        if kind in ("draft", "confirm", "rollback"):
            lower = 485
        else:
            lower = 770
        file = self.frames[n, kind][k]
        place(
            img,
            754,
            107,
            self.root / file,
            (206, upper, 879, lower),
            click,
            COLORS[n],
            (790, 685),
        )

    def panel(self, scene, k, mark):
        n, kind, _, title, reason = CUTS[scene]
        img = self.header(scene)
        d = ImageDraw.Draw(img)
        cmd = self.commands[n]
        accent = COLORS[n]
        if kind == "audit":
            self.dashboard(d)
            return img
        self.place_frame(img, n, kind, k, mark)
        write(d, 49, 219, title, 37, WHITE, True, 732)
        end = line_block(d, 49, 299, reason, 706, 28)
        if end > 505:
            raise ValueError(reason)
        d.rounded_rectangle((48, 517, 707, 662), 17, "#152137", LINE)
        if kind in ("review", "unavailable"):
            hit = cmd["review"]
            primary = "Файл не выбран" if hit is None else "   /   ".join(hit)
            secondary = f"После окончания записи   {cmd['after_pcm_ms']} мс"
        elif kind == "opened":
            p = self.display[n - 1]
            primary = p["label"] + "     " + p["computed"]
            secondary = "Было   " + p["before"] + "       Разница   " + p["difference"]
        elif kind == "scan":
            num = len(self.frames[n, kind])
            primary = f"Чтение экрана   {k + 1} / {num}"
            secondary = "Проверка выбора" if k else "Поиск строк и флажков"
        elif kind == "listed":
            primary = "Смена.csv      Склад.xlsx      Смена.eml"
            secondary = "Три файла доступны для выбора"
        elif kind == "letter":
            primary = "Вложена только сводка"
            secondary = "Нет адресата и исходных строк"
        elif kind in ("draft", "confirm", "rollback"):
            primary = "Черновик и книга" if n == 1 else "Книга со сверкой"
            secondary = (
                "Перенесены" if kind == "rollback" else "Файлы остаются на диске"
            )
            if kind == "rollback":
                secondary = "Отменено Shiro 01"
        else:
            primary = "Сверка.xlsx"
            secondary = "Файл создан отдельно от источника"
        write(d, 70, 546, primary, 24, accent, True, 693)
        write(d, 70, 606, secondary, 22, GREY, False, 693)
        control = self.controls.get((n, kind))
        if control:
            write(d, 48, 731, "Нажатие теста", 22, GREY, False)
            write(d, 244, 729, control["label"], 23, accent, True, 733)
        else:
            write(
                d,
                49,
                731,
                "Файл выбран по голосу" if kind == "scan" else "Исходник не изменён",
                23,
                GREY,
            )
        return img

    def dashboard(self, d):
        proof = self.proof
        write(d, 48, 149, "Файлы открыты повторно и проверены", 39)
        write(d, 48, 228, "Суммы пересчитаны по строкам исходников", 25, GREY, False)
        fields = [55, 383, 696, 892, 1083, 1265]
        for x, head in zip(
            fields, ("Файл", "Показатель", "Было", "Сумма", "Разница", "Сохранение")
        ):
            write(d, x, 323, head, 22, GREY, False)
        for i, p in enumerate(self.display, 1):
            y = i * 81 + 293
            d.line((49, y - 17, 1542, y - 17), LINE)
            row = [
                p[key] for key in ("name", "label", "before", "computed", "difference")
            ]
            row.append("Перенесено" if p["archived"] else "Оставлено")
            for j, (x, cell) in enumerate(zip(fields, row)):
                write(d, x, y + 7, cell, 25, COLORS[i] if j in (0, 3, 4) else WHITE)
        d.line((49, 604, 1542, 604), LINE, 2)
        write(
            d,
            50,
            642,
            "Три исходника не изменены    /    Один локальный черновик    /    Получателей нет",
            27,
            GREEN,
        )
        detail = (
            f"Весь сеанс   {clock(proof['elapsed_ms'])}      /      "
            f"Снимков   {proof['frames']}      /      Чтений OCR   {sum(proof['ocr_reads'])}      /      "
            f"Нажатий теста   {proof['driver_clicks']}"
        )
        write(d, 50, 727, detail, 23, GREY, False)

    def draw(self, scene, pct):
        n, kind, *_ = CUTS[scene]
        if kind == "armed":
            img = self.speak(scene, pct)
        else:
            k = 0
            if kind == "scan":
                count = len(self.frames[n, kind])
                k = min(count - 1, int(pct * count))
            img = self.cached_panel(scene, k, pct > 0.61).copy()
        elapsed = sum(self.sizes[:scene]) + self.sizes[scene] * pct
        ImageDraw.Draw(img).rectangle(
            (0, 893, int(W * elapsed / sum(self.sizes)), 899), GREEN
        )
        return img

    def materials(self, path):
        with ZipFile(path, "x", compression=ZIP_DEFLATED) as archive:
            archive.writestr(
                "Прочти.txt",
                "Учебная проверка Широ. Все данные вымышлены.\r\n"
                "В каждой папке находится новая книга со сверкой и листом учебных данных.\r\n"
                "В папке за май также есть локальный черновик без адресата, с итогом во вложении.\r\n"
                "Папки за май и июль перенесены командой отмены. Файлы не удалены.\r\n"
                "Июньская сверка осталась на месте. Исходники в архив не включены.\r\n"
                "verified.json содержит сверенные суммы и SHA-256 файлов.\r\n",
            )
            archive.write(self.root / "verified.json", "verified.json")
            for product, (month, *_) in zip(
                self.proof["products"], SCENES, strict=True
            ):
                name = "Отменено Shiro 01" if product["archived"] else "Сверка Shiro 01"
                folder = self.root / month / name
                for file in sorted(folder.iterdir()):
                    archive.write(file, file.relative_to(self.root))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("prefix", type=Path)
    p.add_argument("--preview", action="store_true")
    args = p.parse_args()
    story = Story(args.root)
    pictures = [(5, "review"), (9, "answer"), (23, "mail"), (27, "audit")]
    if args.preview:
        sheet = Image.new("RGB", (1280, 900), BG)
        for i in range(len(CUTS)):
            for pct in (0.17, 0.9):
                story.draw(i, pct)
        for i, (scene, _) in enumerate(pictures):
            sheet.paste(
                story.draw(scene, 0.86).resize((640, 360)),
                ((i % 2) * 640, i // 2 * 360),
            )
        sheet.paste(story.draw(1, 0.83).resize((320, 180)), (0, 720))
        sheet.paste(story.draw(2, 0.84).resize((320, 180)), (320, 720))
        sheet.paste(story.draw(6, 0.8).resize((320, 180)), (640, 720))
        sheet.paste(story.draw(11, 0.84).resize((320, 180)), (960, 720))
        sheet.save(args.prefix.with_suffix(".png"))
        return
    for scene, name in pictures:
        story.draw(scene, 0.86).save(
            args.prefix.with_name(args.prefix.name + "-" + name + ".png")
        )
    story.materials(args.prefix.with_suffix(".zip"))
    save_video(
        story,
        story,
        args.prefix,
        audio=Story.audio,
        sizes=story.sizes,
        render=Story.draw,
    )


if __name__ == "__main__":
    main()
