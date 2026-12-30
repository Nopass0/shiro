"""Полный маршрут одной проверки приложения в Windows Server 2025.

Исходные WAV поданы стендом вместо микрофона. Закадровая речь, маркеры
щелчков и увеличение сумм добавляются после проверки.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from PIL import ImageDraw

from .office_columns_movie import Columns, seconds
from .office_outbox_movie import (
    FULL,
    LOW,
    MINT,
    PALE,
    PANEL,
    SAND,
    SOFT,
    TOP,
    archive,
    commentary,
    delta,
    place,
    require,
    save_video,
    write,
)

LINES = (
    ("calm", "Начнём с трёх запросов по одной таблице."),
    ("focused", "Теперь сверяю прокат и печать бирок."),
    ("calm", "Все шесть чисел совпали. Отчёт можно приложить к письму."),
    ("neutral", "Добавляю две сводки. Строки филиалов остаются в папке."),
    ("focused", "Сравню цифры в таблице и в отчёте."),
    ("focused", "За прокат вышло меньше. За печать немного больше."),
    ("calm", "В обоих окнах всё сходится."),
    ("neutral", "А теперь я верну папку и снова открою черновик."),
    ("focused", "Можно остановить проверку и закрыть временные копии."),
    ("neutral", "Здесь есть ошибка. Разница всего в одну копейку."),
)


def narrate(folder, base):
    commentary(
        folder,
        base,
        406791,
        lines=LINES,
        retakes={
            0: 113491,
            1: 113492,
            2: 408764,
            3: 408765,
            5: 408766,
            7: 113489,
            9: 113494,
        },
    )


class Client(Columns):
    clicks, frames, pair_index = 27, 41, 8
    lines = LINES
    narration = (0, None, None, None, 1, 2, 3, 4, 5, 6, 7, 8, 9)

    def check_apps(self, external, n, want):
        native = self.checked["native"]
        require(
            self.seed == 229040571 and self.rows == n == 12 and native["removed"],
            "Для показа необходим один и тот же прогон",
        )
        checked = json.loads((external / "captured.json").read_bytes())
        for app in ("calc", "writer"):
            visible = checked["result"][app]
            require(
                [[v["cents"] for v in row] for row in visible]
                == [nums for _, *nums in want],
                "Распознанные числа отличаются от расчёта из входной таблицы",
            )
        require(
            self.rows == 12
            and want[0][0] == "Прокат, ₽"
            and want[1][0] == "Печать бирок, ₽"
            and want[0][-1] == -32
            and want[1][-1] == 51,
            "Кадры не соответствуют подписи",
        )

    def prepare(self, results, times):
        apps = results["native"]
        self.durations[7:] = [5.6, 8.3, 5.6, 7.6, 6.0, 6.0]
        self.cues[7:] = [
            [(0, 53, LOW), (0.65, 55, TOP)],
            [],
            [(0, 56, (198, 96, 891, 688))],
            [
                (0, 59, TOP),
                (0.2, 61, TOP),
                (0.4, 63, TOP),
                (0.62, 65, TOP),
                (0.79, 66, FULL),
                (0.9, 68, TOP),
            ],
            [(0, 68, TOP), (0.24, 70, TOP), (0.68, 72, TOP)],
            [(0, 75, TOP)],
        ]
        self.scenes[7:] = [
            (
                "Ещё два окна",
                "Временные копии обеих сводок открываются только по кнопке. Ши́ро ждёт, когда отрисуются строки, и читает цифры с экрана.",
                f"Проверка за {seconds(apps['elapsed_ms'])}",
                "На этой машине установлен LibreOffice. В обычной работе снимки его окон на диске не остаются.",
            ),
            (),
            (
                "Результат сверки",
                "В каждой сводке два старых итога, два пересчитанных и две разницы. Цифры на обоих снимках совпали с расчётом по 12 строкам.",
                "12 из 12 совпали",
                "Временные копии закрыты и удалены. В основной папке остались документы и письмо.",
            ),
            (
                "Возврат папки",
                "Тест подтверждает перенос в архив и возврат на прежнее место. Затем закрывает задачу и открывает только черновик.",
                f"Повтор за {times[68] - times[67]} мс",
                "Хеши файлов после возврата совпали. Повторно сверены оба документа внутри письма.",
            ),
            (
                "Стоп по кнопке",
                "Запускаем вторую сверку. Когда открывается первое окно, тест нажимает «Остановить».",
                f"Остановка за {apps['stop_ms']} мс",
                "Проверено удаление временной папки. Исходные файлы не изменились. Снимки показаны с сокращением ожидания.",
            ),
            (
                "Одна копейка",
                "В копии письма тест изменил сумму в отчёте Word, оставив прежнюю таблицу. Ши́ро отказалась подтвердить эту пару.",
                "Отправки не было",
                f"Весь сеанс занял {seconds(results['ms'])}. Оригинал таблицы и черновик проверены отдельно.",
            ),
        ]

    def documents(self, view):
        d = ImageDraw.Draw(view)
        write(d, 40, 108, "Два способа записать одну разницу", 39, PALE)
        write(
            d,
            40,
            176,
            "Одна проверка на Windows. Красная сумма в скобках в Calc и сумма со знаком минус в Writer.",
            24,
            SOFT,
            False,
        )
        for x, name, title, region, zoom in [
            (
                44,
                "Calc",
                "Книга XLSX   /   Calc",
                (16, 132, 664, 248),
                (233, 148, 585, 249),
            ),
            (
                820,
                "Writer",
                "Отчёт DOCX   /   Writer",
                (99, 354, 857, 505),
                (492, 392, 856, 499),
            ),
        ]:
            path = self.external / (name + ".png")
            write(d, x, 235, title, 27, MINT)
            d.rounded_rectangle((x, 282, x + 732, 458), 16, fill="#ffffff")
            place(view, path, region, x + 6, 288, 720, 164)
            d.rounded_rectangle((x + 58, 471, x + 674, 621), 12, fill=PANEL)
            place(view, path, zoom, x + 66, 477, 600, 138)
        for x, (name, before, after, diff) in zip((55, 832), self.totals, strict=True):
            negative = diff.startswith("−")
            delta(
                d,
                x,
                641,
                SAND if negative else MINT,
                f"{diff.replace('−', '–') if negative else '+' + diff} ₽ · {name.removesuffix(', ₽').lower()}",
                f"Было {before} ₽    /    Стало {after} ₽",
            )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("--voice", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--base", type=Path)
    cli.add_argument("--check", action="store_true")
    args = cli.parse_args()
    play = Client(args.folder, args.folder / "apps")
    if args.base:
        narrate(args.voice, args.base)
    dest = args.out
    dest.parent.mkdir(parents=True, exist_ok=True)
    for scene, cues in enumerate(play.cues):
        for j, (start, _, _) in enumerate(cues):
            end = cues[j + 1][0] if j + 1 < len(cues) else 1.0
            play.render(scene, start + 0.8 * (end - start))
    for i, label, frac in [
        (3, "command", 0.94),
        (5, "edge", 0.96),
        (7, "open", 0.42),
        (8, "windows", 0.7),
        (9, "result", 0.48),
        (11, "interrupt", 0.53),
        (12, "blocked", 0.6),
    ]:
        with dest.with_name(f"{dest.name}-{label}.png").open("xb") as f:
            play.render(i, frac).save(f, "PNG")
    if args.check:
        return
    archive(play, args.voice, dest)
    save_video(
        play, args.voice, dest, audio=play.sound, sizes=play.sizes, render=Client.render
    )


if __name__ == "__main__":
    main()
