"""По кадрам клиента и выходной книге восстановить согласование разных смен."""

import argparse
from pathlib import Path

from shira.deskwork.office import read_book

from .office_pair_reuse import FILES, verify
from .office_preference_movie import FPS, Session, commentary, rub

LINES = (
    ("neutral", "Первая смена. Сравню выручку с тем, что сдали в банк."),
    ("focused", "Названия поменялись. Покажите, что нужно сравнить."),
    ("calm", "Теперь я помню оба варианта."),
    ("focused", "Здесь две разные суммы. А в этой таблице вообще другая валюта."),
    ("neutral", "У вас одна и та же задача? Подтвердите мой выбор."),
    ("calm", "В двух строках есть разница. Я сохранила новую книгу."),
)


def say(folder, base):
    commentary(folder, base, 442985, LINES)


class Shifts(Session):
    verifier = staticmethod(verify)
    lines = LINES
    sources = FILES
    snapshots = ("learn1", "learn2", "retained", "conflict", "proposed", "compared")
    scene_names = ("learn", "other", "retained", "conflict", "confirm", "result")
    notice = (
        "Учебные данные. Все коды и суммы вымышлены.\r\n"
        "Первая смена — Кассы.csv и Банк.xlsx. Вторая — Терминалы.csv и Ведомость.xlsx.\r\n"
        "Сводный.csv и Два счёта.xlsx нужны для проверки неоднозначности, Валюта.xlsx — для отказа по евро.\r\n"
        "Книга сверки относится к паре Смена.csv и Проверено.xlsx (третья смена).\r\n"
        "Учебные коды касс и терминалов совпадают. Проверяйте назначение полей в своих выгрузках.\r\n"
        "Адресатов нет. Письмо не создавалось и не отправлялось.\r\n"
    )

    def plan(self, folder, result):
        first, second, third = (result[n] for n in ("first", "second", "third"))
        output = folder / "Сверка Shiro" / "Сопоставление 01.xlsx"
        rows = read_book(output.read_bytes())["Сверка"][1:]
        gaps = "\n".join(
            f"{r[0]}    " + f"{int(r[-1]):+d} ₽".replace("-", "−")
            for r in rows
            if r[1] == "Разные значения"
        )
        self.notes = [
            (
                "Первая смена",
                "Сверяем выручку касс. В ведомости банка ищем столбец «Сдано в банк».",
                f"Разница   +{rub(first['delta'])}",
                "Сначала смотрим результат. Затем показываем Ши́ро, какие поля стоит помнить.",
            ),
            (
                "Вторая смена",
                "После обновления в отчёте о смене и в выписке банка поменялись заголовки.",
                f"Разница   +{rub(second['delta'])}",
                "Ши́ро просит уточнить поля. После проверки сохраняем второй вариант в памяти открытой формы.",
            ),
            (
                "Возврат к первой",
                "Снова открываем первые файлы. Ши́ро узнаёт оба показателя и два ключа.",
                "Два примера",
                "Для подсказки хранятся признаки заголовков и единиц. Суммы в обучение не попадают.",
            ),
            (
                "Две проверки",
                "Сначала в каждом файле встречаются обе схемы разом. Затем вместо рублей в выписке стоят евро.",
                "Нужна проверка",
                "В обоих случаях автоматической подсказки нет. Книга ещё не записана.",
            ),
            (
                "Третья смена",
                "Старый отчёт кассы и новая выписка банка. Для теста коды касс и терминалов совпадают.",
                f"Предложение   {result['reload_ms']} мс",
                "Время с загрузкой копий. Нужны отдельное согласие на общий смысл полей и проверка чисел.",
            ),
            (
                "Новая книга",
                f"В итоговой сверке\n{gaps}\nЕщё 11 строк совпали.",
                f"Разница   +{rub(third['delta'])}",
                f"Проверены 13 строк. Суммы — {rub(third['sum_a'])} и {rub(third['sum_b'])}. Все девять исходных файлов остались прежними.",
            ),
        ]
        table = (204, 132, 885, 684)
        fields = (204, 220, 885, 694)
        details = (204, 354, 885, 820)
        top = (204, 35, 885, 526)
        self.cues = [
            [
                (0, "overview", (204, 30, 889, 801)),
                (0.105, "pair", table),
                (0.17, "day1", table),
                (0.27, "menu-bank", table),
                (0.38, "bank", table),
                (0.47, "menu-turnover", table),
                (0.58, "turnover", table),
                (0.69, "first", details),
                (0.84, "learn1", details),
            ],
            [
                (0, "learned1", top),
                (0.12, "day2", table),
                (0.27, "menu-received", table),
                (0.38, "received", table),
                (0.48, "menu-summary", table),
                (0.59, "summary", table),
                (0.69, "second", details),
                (0.83, "learn2", details),
            ],
            [(0, "learned2", top), (0.42, "retained", fields)],
            [(0, "conflict", table), (0.52, "currency", table)],
            [(0, "proposed", fields), (0.73, "applied", fields)],
            [
                (0, "compared", details),
                (0.55, "saved", top),
                (0.76, "forgotten", top),
                (0.91, "again", table),
            ],
        ]
        self.sizes = [round(FPS * n) for n in (9.0, 9.0, 5.0, 8.0, 8.0, 8.0)]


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
    Shifts(args.folder, not args.linux_preview).publish(args.voice, args.out)
