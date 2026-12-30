"""Одна голосовая команда, данные из двух вложений и две реакции приложения."""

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
from bench.office_conditional import FOLDERS, inspect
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

CUTS = (
    (
        0,
        "listed",
        2.8,
        "Письмо или таблица?",
        "В папке два файла с именем «Восток». Ши́ро должна открыть нужный и проверить доход внутри вложения.",
    ),
    (0, "armed", 0, "", ""),
    (
        0,
        "review",
        3.4,
        "Условие услышано",
        "Выбрано письмо. Черновик появится только при расхождении дохода. Тест разрешает открыть файл.",
    ),
    (
        0,
        "scan",
        2.6,
        "Выбор по снимкам",
        "Ши́ро читает названия и флажки в окне, затем ещё раз сверяет кадр. Суммирует только доход.",
    ),
    (
        0,
        "decision",
        3.8,
        "Не хватает пяти рублей",
        "Итог дохода выше суммы строк. Расхождение по возвратам не относится к запросу.",
    ),
    (
        0,
        "saved",
        4,
        "Показан черновик",
        "Вложение содержит только расхождение по доходу. Получателя нет. Для записи письма нужен отдельный щелчок.",
    ),
    (
        0,
        "draft",
        2.6,
        "Локальные файлы",
        "Книга и черновик созданы отдельно. Проверка прочитала их содержимое и сверила с исходником.",
    ),
    (
        1,
        "listed",
        2.3,
        "Второе письмо",
        "В новом наборе изменён один итог во вложенной таблице. Команда звучит точно так же.",
    ),
    (1, "armed", 0, "", ""),
    (
        1,
        "review",
        2.5,
        "То же условие",
        "Ши́ро снова выбрала файл «Восток.eml». Содержимое доступно после подтверждения.",
    ),
    (
        1,
        "scan",
        2.3,
        "Повторный выбор",
        "В таблице три денежных показателя. Нужно поставить одну отметку у дохода.",
    ),
    (
        1,
        "decision",
        3.9,
        "Теперь доход совпал",
        "Ошибка в возвратах осталась. Она не даёт разрешения на черновик с итогами по другому столбцу.",
    ),
    (
        1,
        "saved",
        3,
        "Только книга",
        "После проверки Ши́ро остановилась. В папке нет черновика, а исходное письмо не изменилось.",
    ),
    (1, "pair", 6, "", ""),
)
COLORS = (PEACH, GREEN)


class Compare:
    def __init__(self, root):
        self.root = root
        self.data = inspect(root)
        if self.data != json.loads((root / "verified.json").read_bytes()):
            raise ValueError("Записи и результаты проверки отличаются")
        self.os = (
            "Windows Server 2025"
            if self.data["transport"].startswith("Win32")
            else "Тест в Linux"
        )
        self.commands = [v["audio"] for v in self.data["cases"]]
        self.packets = [
            json.loads((root / f"voice-{i}.json").read_bytes()) for i in range(2)
        ]
        self.sizes = [
            math.ceil(self.packets[n]["proposal_ms"] * FPS / 1000)
            if tag == "armed"
            else round(FPS * seconds)
            for n, tag, seconds, *_ in CUTS
        ]
        self.speech = [i for i, cut in enumerate(CUTS) if cut[1] == "armed"]
        self.clips = [
            read_audio(Path("bench/fixtures/office") / s["wav"]) for s in self.commands
        ]
        wave = np.array([abs(z).max() for z in np.array_split(self.clips[0], 94)])
        self.amplitude = (wave / np.max(wave)) ** 0.52
        if not np.array_equal(*self.clips):
            raise ValueError("Записи отличаются")
        self.frames = {}
        self.markers = {}
        turn = -1
        previous = None
        for event in json.loads((root / "route.json").read_bytes())["events"]:
            d = event["detail"]
            if event["kind"] == "drop":
                turn += 1
            elif event["kind"] == "frame":
                previous = (turn, d["stage"])
                self.frames.setdefault(previous, []).append(root / d["file"])
            elif event["kind"] == "driver":
                self.markers[previous] = d
        if len(self.markers) != self.data["clicks"] or set(self.markers) - {
            s[:2] for s in CUTS
        }:
            raise ValueError("Не найдено нажатие")
        self.static = lru_cache(maxsize=2)(self.slide)

    def frame(self, scene):
        img = Image.new("RGB", (W, H), BG)
        d = ImageDraw.Draw(img)
        write(d, 45, 32, "Ши́ро    /    Одна просьба, два решения", 32)
        write(d, 1065, 40, self.os, 21, GREY, False)
        write(d, 1375, 40, "892 × 832", 21, VIOLET)
        d.line((45, 93, 1555, 93), LINE, 2)
        d.line((45, 811, 1555, 811), LINE, 2)
        n, tag, *_ = CUTS[scene]
        if tag == "armed":
            footer = "Синтез cl15 в исходном темпе    /    Распознавание T-One по журналу    /    Микрофон не подключён"
        elif tag == "pair":
            footer = "Один отобранный пример    /    Учебные файлы    /    За пределы компьютера ничего не отправлено"
        else:
            footer = "Снимки окна с паузами для чтения    /    Кольцо отмечает нажатие теста    /    Учебные данные"
        write(d, 45, 840, footer, 21, GREY, False, 1430)
        write(d, 1462, 839, f"{scene + 1} / {len(CUTS)}", 21, VIOLET)
        if tag != "pair":
            write(d, 49, 153, ("ВЛОЖЕНИЕ   01", "ВЛОЖЕНИЕ   02")[n], 23, COLORS[n])
        return img

    def spoken(self, scene, pct):
        n = CUTS[scene][0]
        case = self.commands[n]
        ms = round(pct * self.sizes[scene] * 1000 / FPS)
        progress = max(0, min(1, (ms - 256) / case["pcm_duration_ms"]))
        events = [
            e["text"]
            for e in self.packets[n]["events"]
            if e["event"] in {"partial", "heard"} and e["ms"] <= ms
        ]
        img = self.frame(scene)
        d = ImageDraw.Draw(img)
        write(d, 48, 227, ("Первая диктовка", "Повтор той же записи")[n], 38)
        write(d, 1220, 227, clock(ms) + "    /    " + clock(case["plan_ms"]), 23, GREY)
        for i, a in enumerate(self.amplitude):
            x = 54 + i * 16
            d.line(
                (x, 443 - 109 * a, x, 443 + 109 * a),
                COLORS[n] if i < len(self.amplitude) * progress else LINE,
                7,
            )
        bottom = line_block(
            d, 49, 630, events[-1] if events else "Слушаю…", 1526, 42, WHITE, True
        )
        if bottom > 805:
            raise ValueError("Фраза не поместилась")
        return img

    def pair(self, img):
        d = ImageDraw.Draw(img)
        write(d, 47, 129, "Одинаковая просьба    /    Изменён один итог", 32)
        for i, entry in enumerate(self.data["cases"]):
            x = 48 + i * 767
            proof = entry["proof"]
            d.rounded_rectangle((x, 207, x + 727, 690), 20, "#151f34", LINE)
            write(
                d,
                x + 19,
                233,
                f"Доход    {proof['former']} ₽    /    {proof['computed']} ₽",
                27,
                COLORS[i],
            )
            place(
                img,
                x + 20,
                286,
                self.frames[i, "decision"][0],
                (216, 335, 867, 528),
                area=(687, 196),
            )
            write(
                d, x + 20, 518, ("Разница   -5,00 ₽", "Итог совпал")[i], 27, COLORS[i]
            )
            write(
                d,
                x + 20,
                592,
                "     /     ".join(proof["saved_files"]),
                23,
                WHITE,
                False,
                x + 703,
            )
        write(
            d,
            50,
            741,
            f"Сеанс   {clock(self.data['duration_ms'])}      /      Кадров   {self.data['frames']}      /      Чтений OCR   {self.data['captures']}      /      Подтверждений и нажатий   {self.data['clicks']}",
            23,
            GREY,
            False,
        )
        return img

    def slide(self, scene, index, mark):
        n, tag, _, title, reason = CUTS[scene]
        img = self.frame(scene)
        if tag == "pair":
            return self.pair(img)
        d = ImageDraw.Draw(img)
        accent = COLORS[n]
        proof = self.data["cases"][n]["proof"]
        audio = self.commands[n]
        write(d, 49, 231, title, 36, WHITE, True, 742)
        end = line_block(d, 49, 309, reason, 709, 28)
        if end > 523:
            raise ValueError(reason)
        d.rounded_rectangle((47, 533, 712, 669), 16, "#152137", LINE)
        if tag == "review":
            note = "Восток.eml     /     Доход"
            value = f"После окончания звука    {audio['after_pcm_ms']} мс"
        elif tag == "scan":
            note = f"Чтение окна    {index + 1} / {len(self.frames[n, tag])}"
            value = "Проверка снимка" if index else "Поиск подписи «Доход, ₽»"
        elif tag == "decision":
            note = f"По строкам   {proof['computed']} ₽"
            value = f"Было   {proof['former']} ₽        Разница   {proof['delta'].replace('−', '-')} ₽"
        elif tag == "listed":
            note = "Восток.eml       Восток.xlsx"
            value = "Выбор по названию и типу файла"
        else:
            note = (
                (
                    "Черновик ещё не сохранён"
                    if tag == "saved"
                    else "Книга и письмо сохранены"
                )
                if not n
                else "Сверка.xlsx"
            )
            value = "Получателей нет" if not n else "Создан один файл"
        write(d, 68, 561, note, 25, accent, True, 695)
        write(d, 68, 620, value, 23, GREY, False, 690)
        event = self.markers.get((n, tag))
        point = None
        if event:
            write(d, 48, 738, "Тест нажмёт", 21, GREY, False)
            write(d, 215, 736, event["label"], 24, accent, True, 725)
            if mark:
                point = (event["x"], event["y"])
        elif tag == "scan":
            write(d, 48, 738, "Ши́ро выбирает поле по снимку", 22, GREY)
        else:
            write(d, 48, 738, "Исходное письмо не изменено", 22, GREY)
        lower = 495 if (tag == "draft" or (tag == "saved" and n)) else 764
        place(
            img,
            764,
            108,
            self.frames[n, tag][index],
            (202, 65, 884, lower),
            point,
            accent,
            (785, 689),
        )
        return img

    def draw(self, scene, pct):
        n, tag, *_ = CUTS[scene]
        if tag == "armed":
            img = self.spoken(scene, pct)
        else:
            idx = int(pct * len(self.frames[n, tag])) if tag == "scan" else 0
            img = self.static(scene, idx, pct > 0.63).copy()
        at = sum(self.sizes[:scene]) + self.sizes[scene] * pct
        ImageDraw.Draw(img).rectangle(
            (0, 893, int(W * at / sum(self.sizes)), 899), COLORS[n]
        )
        return img

    def materials(self, path):
        with ZipFile(path, "x", compression=ZIP_DEFLATED) as out:
            out.writestr(
                "Прочти.txt",
                "Все данные вымышлены. Никакой отправки.\r\nВ обоих случаях пересчитан доход. В первом случае есть расхождение и показан локальный черновик. Во втором итог совпал и письма нет.\r\nФайлы повторно открыты и проверены. Исходники не включены.\r\n",
            )
            for name in FOLDERS:
                folder = self.root / name / "Сверка Shiro 01"
                for item in sorted(folder.iterdir()):
                    out.write(item, item.relative_to(self.root))
            out.write(self.root / "verified.json", "verified.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("prefix", type=Path)
    parser.add_argument("--preview", action="store_true")
    args = parser.parse_args()
    story = Compare(args.root)
    picks = (
        (2, "request"),
        (4, "difference"),
        (5, "draft"),
        (11, "equal"),
        (12, "book"),
        (13, "pair"),
    )
    if args.preview:
        panel = Image.new("RGB", (1290, 484), BG)
        for j in range(len(CUTS)):
            for f in (0.16, 0.85):
                story.draw(j, f)
        for k, (j, _) in enumerate(picks):
            panel.paste(
                story.draw(j, 0.8).resize((430, 242)), ((k % 3) * 430, (k // 3) * 242)
            )
        panel.save(args.prefix.with_suffix(".png"))
    else:
        for j, postfix in picks:
            story.draw(j, 0.87).save(
                args.prefix.with_name(args.prefix.name + "-" + postfix + ".png")
            )
        story.materials(args.prefix.with_suffix(".zip"))
        save_video(
            story,
            story,
            args.prefix,
            audio=Story.audio,
            sizes=story.sizes,
            render=Compare.draw,
        )
