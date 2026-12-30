"""Predetermined speech and screen partitions for a spoken caption search.

Each positive points to one public, authored caption. The identical waveform
is reused against a near alternative, ambiguous, or missing display. Gold
captions never enter inference. The last two groups are withheld.
"""

from __future__ import annotations

import argparse
import functools
import hashlib
import json
import operator
import random
import re
from pathlib import Path

import numpy as np

from bench.help_voice_data import Stream
from bench.race_speech import speaker, synth

SETS = {
    "train": """
Параметры|Настройки|Дополнительно|Общие|Параметр|Панель|Панели|Вид|Меню|Справка
Документы|Шаблоны|Проекты|Страницы|Сведения|Документ|Образец|Правка|Ссылки|Заголовок
Браузер|Загрузки|Закладки|Закладка|Вкладки|Вкладка|Недавние|Расширения|Печать|История
Почта|Входящие|Исходящие|Рассылки|Черновики|Письмо|Вложения|Спам|Отправленные|Архив
Профиль|Контакты|Список|Группа|Люди|Участники|Заметки|Задачи|Календарь|Расписание
Счета|Счёт|Сумма|Предоплата|Количество|Заказы|Склад|Склады|Товары|Название
Статус|Команда|Должность|Город|Область|Район|Название проекта|Описание|Примечание|Объект
Марка|Масса|Цена|Срок|Выручка|Оплата|Дата|Доставка|Адрес|Отгрузка
Файлы|Папки|Свойства|Облако|Описание файла|Доступ|Видимость|Папка|Копия|Копии
План|Проект|Отчёты|Отчёт|Строки|Итог|Прогноз|Данные|Столбцы|Диаграммы
Музыка|Подборки|Видео|Фильмы|Обложка|Название песни|Подписки|Канал|Каналы|Избранное
Транспорт|Груз|Стоимость|Время отправления|Время прибытия|В пути|Место|Станция|Остановка|Платформа
Профили|Приложения|Система|Хранилище|Масштаб|Яркость|Размер текста|Микрофон|Громкость|Питание
Формат|Главная|Представление|Главное меню|Цвет текста|Размер|Шрифт|Абзац|Поля|Печать документа
Окна|Изображения|Камера|Строка поиска|Вид окна|Режим чтения|Экран|Дисплей|Сеть|Сетевые папки
Сводка|Замечания|Результаты|Обзор|Запись|Документы проекта|Материалы|Новости|Поддержка|Описание заказа
""",
    "dev": """
Версия|Редактор|Площадка|Буклет|Плакат|К эскизу|Уточнить|Показать смету|Смета показа|Оставить пометки
Карта выезда|Осмотр|Разведка|Ответственный|Очередь|Граница участка|Прикрепить карту|Показать этапы|Сверить|К заявке
Получатель|Накладная|Самовывоз|Филиал|Оформитель|Поставка|Включить скидку|Показать сборы|Согласовать|К реестру
Уведомления|Встречи|Альбом|Доклад|Планы|Обновления|Важные|Вид страницы|Текущая версия|Контакт
""",
    "test": """
Маршрутный лист|Диспетчер|Водитель|Пункт прибытия|Включить стоянки|Уточнить время|Туда|Обратно|Пересчитать|К рейсам
Ведомость выдачи|Хранитель|Сотрудник|Отделение|Показать остатки|Нужна подпись|Выдача|Возврат|Подобрать|К журналу
Отчёт за квартал|Проверяющий|Руководитель|Подразделение|Свернуть строки|Учесть премии|Итоги|Детали|Построить|К расчёту
Лист согласования|Исполнитель|Куратор|Очерёдность|Требуется печать|Внести поправки|Черновик|Оригинал|Обновить|К списку
Рукопись|Поля печати|Сетка|Разрывы|Сноска|Книга|Изменения|Содержание|Состояние|Книга продаж
Вариант|Эскиз|Новые|Проверка|Приоритет|Комментарий|Проверка связи|Статистика|Расходы|Справочник
""",
    "new": """
Пакет|Пакеты|Ресурсы|Обработка|Тариф|Выписка|Претензии|Затраты|Выписки|Договоры
Личные данные|Объекты|Общий доступ|Регион|Каталог|Поправки|Заголовки|Шаблон|Заказчик|Заказчики
Корзина|Черновые|Коробка|Рабочая область|Копия письма|Тема письма|Входящие письма|Избранные|Настройки почты|Оповещения
Содержание отчёта|Полный отчёт|Страницы отчёта|Таблицы|Сумма заказа|Сумма со скидкой|Сумма налога|Суммы|Заявка|Заявки
Картинки|Первый слайд|Второй слайд|Пробный показ|Фон|Заливка|Цвет заливки|Контуры|Линии|Палитра
Сведения о файле|Предпросмотр|Оглавление|Расширение|Имя файла|Путь к файлу|Линейка|Цвет страницы|Разделы|Раздел
Содержание заказа|Общее время|За прошлый месяц|За прошлый год|Ответственные|Оценка|Условия|Отзыв|Отзывы|Условия оплаты
Время работы|История версий|Сеанс|Задание|Тема|Картотека|Подпись|Текущий месяц|Отдел|Заявитель
""",
}
# Names from the native forms above are caption split dev/test. Never add
# training examples from a held-out utterance or the final controls.
VOICES = {
    "train": ("denis", "natasha"),
    "dev": ("denis", "natasha"),
    "test": ("dmitri",),
    "new": ("dmitri",),
}
MARKERS = ("покажи", "где", "найди")
NEGATIVES = (
    "Отмена",
    "Не показывай",
    "Нет спасибо",
    "Передумала",
    "Остановись",
    "Открой окно",
    "Напиши письмо",
    "Нажми архив",
    "Позови Антона",
    "Новая запись",
    "Нет не надо",
    "Выйди",
    "Можешь объяснить",
    "Достаточно",
    "Скажи время",
    "Отмени команду",
    "Не ищи",
    "Пауза",
    "Привет",
    "Что ты умеешь",
)
HOME = Path("runs/relay/pointer")


def normal(s):
    return " ".join(s.lower().replace("ё", "е").split())


def captions(part):
    return [
        list(map(normal, line.split("|"))) for line in SETS[part].strip().splitlines()
    ]


def items(part):
    rows = []
    rnd = random.Random(9415 + list(SETS).index(part))
    groups = captions(part)
    for v in VOICES[part]:
        for g, words in enumerate(groups):
            for j, label in enumerate(words):
                for k, mark in enumerate(MARKERS):
                    words_for_ear = mark + " " + label
                    rows.append(
                        (
                            v,
                            g,
                            j,
                            mark,
                            words_for_ear.capitalize() + ("?" if k == 1 else "."),
                            label,
                            round(rnd.uniform(0.94, 1.073), 3),
                        )
                    )
                if j % 2 == 0:
                    suffix = words[(j + 1) % len(words)]
                    controls = [
                        "Не показывай " + label,
                        "Нажми " + label,
                        "Покажи " + label + " или " + suffix,
                        "Найди " + label + " и нажми",
                        "Где " + label + " а не " + suffix,
                    ]
                    rows.append(
                        (
                            v,
                            g,
                            j,
                            "veto",
                            controls[(g + j // 2) % len(controls)] + ".",
                            "",
                            1.01,
                        )
                    )
        for i, text in enumerate(NEGATIVES):
            if i % 4 == list(SETS).index(part):
                rows.append((v, i % len(groups), 0, "other", text + ".", "", 1.0))
    rnd.shuffle(rows)
    return rows


def audit():
    previous = set()
    for part in SETS:
        words = functools.reduce(operator.iadd, captions(part), [])
        assert all(re.fullmatch("[а-я]+(?: [а-я]+){0,3}", w) for w in words)
        assert not previous.intersection(words), previous.intersection(words)
        assert len(words) == len(set(words)) and all(
            len(x) == 10 for x in captions(part)
        )
        previous.update(words)
        pairs = items(part)
        print(
            part,
            len(words),
            len(pairs),
            hashlib.sha256(repr(pairs).encode()).hexdigest(),
        )


def capture(a):
    graph = hashlib.sha256(a.graph.read_bytes()).hexdigest()
    stream = Stream(a.graph)
    voices = {}
    for part in a.parts:
        dest = a.out / part
        dest.mkdir(exist_ok=True, parents=True)
        rows = items(part)
        for i, spec in enumerate(rows):
            if i % a.total != a.fold:
                continue
            v, _, _, _, prompt, _, rate = spec
            path = dest / f"{i:05d}.npz"
            if path.exists():
                with np.load(path, allow_pickle=False) as f:
                    assert (
                        str(f["spec"]) == json.dumps(spec) and str(f["graph"]) == graph
                    )
                continue
            if v not in voices:
                voices[v] = speaker(a.voices, v, a.online)
            pcm = synth(voices[v], prompt, rate)
            raw, x = stream.process(pcm)
            tmp = path.with_suffix(".part")
            with tmp.open("wb") as f:
                np.savez(
                    f,
                    graph=graph,
                    spec=json.dumps(spec),
                    scores=x.astype("<f2"),
                    raw=raw,
                    samples=len(pcm),
                )
            tmp.replace(path)
            if (i - a.fold) % (a.total * 75) == 0:
                print(part, i, len(rows), flush=True)
        print(part, "done", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("parts", nargs="*", choices=list(SETS))
    p.add_argument("--out", type=Path, default=HOME)
    p.add_argument("--graph", type=Path, default=Path(".local/models/tone.onnx"))
    p.add_argument("--voices", type=Path, default=Path("data/raw/piper"))
    p.add_argument("--online", action="store_true")
    p.add_argument("--fold", type=int, default=0)
    p.add_argument("--total", type=int, default=1)
    a = p.parse_args()
    audit()
    if a.parts:
        capture(a)
