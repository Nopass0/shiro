"""Учебные команды, реальный ввод T-One и подтверждения в окне на Windows."""

from __future__ import annotations

import argparse
from functools import partial
from pathlib import Path

from .office_outbox_movie import commentary
from .office_pair_intent import FORMS, SPEC, verify
from .office_request_movie import FPS, sec
from .office_subset_movie import PairConditions


class IntentMovie(PairConditions):
    lines = (
        ("neutral", "Здесь сразу две пары похожих столбцов. Какие сравнить?"),
        ("calm", "Разница не больше ста рублей. Письмо не нужно."),
        ("focused", "Два заказа. В каждом разница больше ста рублей на одну копейку."),
        ("neutral", "В письме два расхождения. Черновик остался на компьютере."),
    )
    title = "ШИРО     /     ВЫБОР ПО ГОЛОСУ"
    specs = SPEC
    tags = ("pause", "price", "zero", "revenue", "rows", "mail")
    reader = staticmethod(verify)
    first = "ambiguous"

    def __init__(self, folder, *, windows=True):
        super().__init__(folder, windows=windows)
        self.scenes = [
            (
                "Какую пару сверить?",
                "В обоих файлах два столбца в рублях. Для каждой пары совпало 10 строк из 16.",
                "Без команды нет выбора",
                "Широ ждёт уточнения. Для обеих пар выберем строки, где разница больше 100 ₽.",
            ),
            (
                "Цена и тариф",
                "Широ предложила столбцы с ценой и тарифом. Тест подтверждает выбор и запускает расчёт.",
            ),
            (
                "Ноль строк",
                "Цена и тариф различаются в шести заказах, максимум на 100 ₽. Это ровно порог.",
                "Ничего не записано",
                "Условие очищено. Для второй проверки остаются те же файлы и тот же порог.",
            ),
            (
                "Другие столбцы",
                "Новая фраза переключает сравнение на выручку и поступления. Нужен отдельный щелчок.",
            ),
            (
                "Два расхождения",
                "Общий итог одинаковый. Две строки превысили порог на одну копейку. Изменения компенсировали друг друга.",
                "+100,01 ₽   и   -100,01 ₽",
                "В книге останутся все 16 строк. На отдельном листе «Отбор» видны два заказа.",
            ),
            (
                "Черновик без адреса",
                "В письме указаны условие и количество. Вложение сообщает лишь о двух расхождениях.",
                f"Сеанс за {sec(self.values['total_ms'])}",
                "Книгу и черновик сохранили отдельными нажатиями. Исходные файлы остались без изменений.",
            ),
        ]
        self.sizes[0] = round(5.3 * FPS)
        self.sizes[2] = round(4.6 * FPS)
        self.sizes[4] = round(5.8 * FPS)
        self.sizes[5] = round(5.2 * FPS)
        for i, stage in [(1, "approved_price"), (3, "approved_amount")]:
            # Показываем подтверждённые поля и само нажатие «Сравнить строки».
            cues = self.cues[i]
            end = self.sizes[i] / FPS
            total = end + 1.3
            self.cues[i] = [(x * end / total, r, clip) for x, r, clip in cues] + [
                (end / total, self.frames[stage], (201, 178, 887, 733))
            ]
            self.sizes[i] = round(total * FPS)
        self.cues[0][-1] = (0.62, self.frames[self.first], (205, 68, 890, 622))
        self.cues[4][-1] = (0.24, self.frames["review"], (201, 390, 887, 815))


class FormsMovie(IntentMovie):
    lines = (
        ("neutral", "В каждом файле два столбца с суммами. Какие сравнить?"),
        ("neutral", "Сто рублей ровно. Это ещё в пределах нормы."),
        ("focused", "Итоги совпали. Зато в двух заказах разница больше ста рублей."),
        ("calm", "Черновик готов. Проверьте сводку во вложении."),
    )
    title = "ШИРО     /     СЛОВА И СТОЛБЦЫ"
    specs = FORMS
    tags = ("choice", "prices", "threshold", "costs", "matched", "draft")
    reader = staticmethod(partial(verify, forms=True))

    def __init__(self, folder, *, windows=True):
        super().__init__(folder, windows=windows)
        self.scenes[0] = (
            "Подходят две пары",
            "У каждой пары совпали суммы в десяти заказах из шестнадцати. Одних чисел для выбора мало.",
            "Ши́ро ждёт уточнения",
            "Порог для двух команд один и тот же. Проверим, меняет ли голос выбор полей.",
        )
        self.scenes[1] = (
            "Цена и тариф",
            "Сказано «цены с тарифами». Заголовки в единственном числе. Ши́ро предлагает пару и ждёт подтверждения.",
        )
        self.scenes[2] = (
            "Ровно 100 ₽",
            "Это самая большая разница. Нужны суммы строго больше ста рублей.",
            "Файлов пока нет",
            "Тест очистил условие. Обе таблицы остаются открыты.",
        )
        self.scenes[3] = (
            "Расход и выплата",
            "Изменились названия в просьбе. Ши́ро нашла другие столбцы. Слово «расходы» дополнительно проверил словарь.",
        )
        self.scenes[4] = (
            "Два заказа",
            "Порог превышен на одну копейку в каждом из двух заказов. Разницы взаимно погасились.",
            "−100,01 ₽    и    +100,01 ₽",
            "Без модели словоформ программа отказалась выбирать показатели по обеим расшифровкам.",
        )
        self.scenes[5] = (
            "Письмо без адресата",
            "Вложена сводка с количеством расхождений. Все исходные строки остались в локальной книге.",
            f"Сеанс за {sec(self.values['total_ms'])}",
            "Каждое сохранение подтвердил тест. Отправки нет. Оригиналы проверены и остались без изменений.",
        )
        self.sizes[0] = round(5.8 * FPS)
        self.sizes[4] = round(6.7 * FPS)
        self.sizes[5] = round(5.6 * FPS)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("voice", type=Path)
    cli.add_argument("out", type=Path)
    cli.add_argument("--base", type=Path)
    cli.add_argument("--preview", action="store_true")
    cli.add_argument("--forms", action="store_true")
    args = cli.parse_args()
    cls = FormsMovie if args.forms else IntentMovie
    if args.base:
        commentary(
            args.voice, args.base, 745541 if args.forms else 734531, lines=cls.lines
        )
    cls(args.folder).publish(args.out, args.voice, images=args.preview)
