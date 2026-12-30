"""Независимые снимки Calc и Writer в Windows, комментарий после прогона."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
from PIL import Image, ImageDraw

from integrations.office.pair_pixels import locate

from .office_outbox_movie import (
    BASE,
    FPS,
    LILAC,
    MINT,
    PALE,
    PANEL,
    SAND,
    SOFT,
    H,
    W,
    commentary,
    place,
    save_video,
    wav,
    write,
)
from .office_pair_apps import checked, digest

LINES = (
    ("neutral", "Открываю две копии отчёта и сверяю цифры в обоих окнах."),
    ("calm", "По углю пока нет итога. Разницу считать рано."),
    ("focused", "Хранение сырья обошлось на одну копейку дешевле."),
    ("focused", "А заправка картриджей, наоборот, на копейку дороже."),
    ("calm", "На новых примерах мне удалось сверить все суммы."),
)


def narration(out, base):
    commentary(out, base, 203748, lines=LINES)


class Pair:
    def __init__(self, root):
        manifest = json.loads((root / "apps/source.json").read_bytes())
        results = json.loads((root / "results.json").read_bytes())
        checked(
            manifest["seed"] == results["seed"] == 539992543
            and results["complete"] == 18
        )
        self.case = manifest["cases"][15]
        self.page = {}
        self.tables = {}
        self.frame = {}
        expected = [
            n if n is not None else "blank"
            for row in self.case["truth"]
            for n in row[1:]
        ]
        for p in self.case["windows"]:
            kind = p["kind"]
            path = root / "apps" / p["file"]
            checked(digest(path.read_bytes()) == p["frame"])
            self.page[kind] = path
            self.tables[kind] = locate(cv2.imread(str(path)), kind)
            v = next(r for r in results["results"] if r["i"] == 15 and r["app"] == kind)
            checked(not v["issues"] and v["read"] == expected)
            self.frame[kind] = v
        checked(
            self.case["truth"][:3]
            == [
                ["Поставка угля, ₽", None, -1304326, None],
                ["Хранение сырья, ₽", 600, 599, -1],
                ["Заправка картриджей, ₽", 1502711, 1502712, 1],
            ]
        )
        self.stills = [self.card(i) for i in range(5)]

    def card(self, i):
        pic = Image.new("RGB", (W, H), BASE)
        draw = ImageDraw.Draw(pic)
        write(draw, 46, 29, "ШИ́РО    /    РАБОТА С ДОКУМЕНТАМИ", 20, MINT)
        write(
            draw, 1016, 29, "WINDOWS SERVER 2025     ·     LIBREOFFICE 26.8", 19, SOFT
        )
        title = [
            "Одна сводка, два отдельных окна",
            "Уголь. Пустая ячейка и прочерк",
            "Хранение. На копейку дешевле",
            "Заправка. На копейку дороже",
            "Что получилось на новых документах",
        ][i]
        write(draw, 44, 71, title, 43, PALE)
        if i == 0:
            for j, k in enumerate(("Calc", "Writer")):
                x = 44 + 767 * j
                write(
                    draw,
                    x,
                    149,
                    "Calc   /   сводка XLSX" if not j else "Writer   /   отчёт DOCX",
                    26,
                    SAND,
                )
                place(pic, self.page[k], (0, 0, 1024, 697), x, 194, 744, 510)
            draw.rounded_rectangle((44, 726, 1555, 808), 14, fill=PANEL)
            write(
                draw,
                71,
                751,
                "Открытие и закрытие — 5,55 с. Чтение цифр — 16 и 18 мс.",
                26,
                PALE,
            )
        elif i < 4:
            for y, k in ((154, "Calc"), (464, "Writer")):
                tab = self.tables[k]
                write(draw, 48, y, k + "    ·    15 из 15 ячеек", 21, LILAC)
                l, t, r, _ = tab.header
                win = (l - 5, t - 2, r + 3, tab.rows[-1][0][-1] + 4)
                mark = place(pic, self.page[k], win, 46, y + 33, 1026, 264)
                start = tab.rows[i - 1][0]
                stop = tab.rows[i - 1][-1]
                x0, y0 = mark(start[0], start[1])
                x1, y1 = mark(stop[2], stop[3])
                draw.rounded_rectangle(
                    (x0 - 3, y0 - 2, x1 + 3, y1 + 2),
                    radius=5,
                    outline="#CA6B15",
                    width=3,
                )
            low, high = 1102, 1554
            draw.rounded_rectangle((low, 157, high, 764), 18, fill=PANEL)
            x = low + 26
            write(draw, x, 190, "РЕЗУЛЬТАТ СВЕРКИ", 19, SOFT)
            marker = ["", "Без итога", "–0,01 ₽", "+0,01 ₽"][i]
            write(draw, x, 240, marker, 49, SAND if i == 1 else MINT)
            one, two, three = [
                (
                    ("В Calc нет значения.", "В Writer стоит прочерк."),
                    ("Сумма по строкам", "–13 043,26 ₽"),
                    ("Нет прежней суммы", "для сравнения."),
                ),
                (
                    ("Было 6,00 ₽.", "По строкам 5,99 ₽."),
                    ("В Calc минус показан", "красными скобками."),
                    ("В Writer перед числом", "стоит знак минус."),
                ),
                (
                    ("Было 15 027,11 ₽.", "По строкам 15 027,12 ₽."),
                    ("В Calc точка отделяет", "рубли от копеек."),
                    ("В Writer её заменяет", "запятая."),
                ),
            ][i - 1]
            for j, lines in enumerate((one, two, three)):
                draw.line(
                    (x, 331 + 134 * j, high - 26, 331 + 134 * j),
                    fill="#40546C",
                    width=2,
                )
                for index, line in enumerate(lines):
                    write(
                        draw,
                        x,
                        364 + j * 134 + 36 * index,
                        line,
                        25,
                        PALE,
                        False,
                        high - 15,
                    )
            write(
                draw,
                47,
                778,
                "Вырезки из снимков двух окон. Рамки добавлены при монтаже.",
                20,
                SOFT,
                False,
            )
        else:
            for x, text, subtitle, color in [
                (45, "18 из 18", "пар документов", MINT),
                (551, "342 из 342", "проверенных ячеек", MINT),
                (1055, "12,4 мс", "медиана чтения окна", SAND),
            ]:
                draw.rounded_rectangle((x, 161, x + 484, 350), 18, fill=PANEL)
                write(draw, x + 29, 196, text, 53, color)
                write(draw, x + 29, 279, subtitle, 26, PALE, False)
            write(draw, 48, 398, "Контроль на тех же 36 снимках", 32, PALE)
            for y, line, m, w, u in [
                (480, "Одно чтение строки", 284, 4, 54),
                (575, "Со сверкой цифр и знака", 342, 0, 0),
            ]:
                write(draw, 48, y, line, 25, PALE)
                write(draw, 548, y, f"{m} верно", 25, MINT)
                write(draw, 818, y, f"Ошибок {w}", 25, SAND)
                write(draw, 1112, y, f"Отказов {u}", 25, LILAC)
                left = 48
                for v, color in ((m, MINT), (w, SAND), (u, LILAC)):
                    if v:
                        right = left + round(1488 * v / 342)
                        draw.rectangle((left, y + 42, right, y + 59), fill=color)
                        left = right
            write(
                draw,
                48,
                704,
                "Запуск и закрытие двух окон заняли медианно 5,41 с на пару.",
                25,
                PALE,
            )
            write(
                draw,
                48,
                758,
                "Новые суммы, прежний формат документов. Скорость на старом ПК ещё не измерена.",
                22,
                SOFT,
                False,
            )
        draw.line((42, 829, W - 42, 829), fill="#364454", width=1)
        write(
            draw,
            46,
            849,
            "Учебные данные   ·   Кадры Windows   ·   Озвучено после проверки голосом cl15",
            19,
            SOFT,
            False,
        )
        write(draw, 1301, 849, "№ 52796652238", 19, LILAC)
        return pic

    def draw(self, i, fraction):
        result = self.stills[i].copy()
        d = ImageDraw.Draw(result)
        right = round(1600 * (sum(SIZES[:i]) + SIZES[i] * fraction) / sum(SIZES))
        d.rectangle((0, H - 5, right, H - 1), fill=MINT)
        return result


SIZES = [round(FPS * v) for v in (4.8, 5.65, 4.75, 4.65, 6.15)]


def sound(folder, target):
    wav(folder, target, lines=LINES, scenes=[(i,) for i in range(5)], sizes=SIZES)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("voice", type=Path)
    p.add_argument("prefix", type=Path)
    p.add_argument("--prepare", type=Path, help="Каталог моделей со штатным cl15")
    opt = p.parse_args()
    if opt.prepare:
        narration(opt.voice, opt.prepare)
    episode = Pair(opt.root)
    for i, name in enumerate(["windows", "absent", "less", "more", "result"]):
        episode.stills[i].save(str(opt.prefix) + "-" + name + ".png")
    save_video(
        episode, opt.voice, opt.prefix, audio=sound, sizes=SIZES, render=Pair.draw
    )


if __name__ == "__main__":
    main()
