"""Флажки Win32 по пикселям с перестановкой и потерей первой отметки.

python -B -m bench.office_choices_native --out runs/forms-first --seed 182831
"""

import argparse
import base64
import hashlib
import json
import os
import platform
import random
import shutil
import subprocess
import sys
import threading
import time
import zlib
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path

import cv2
import numpy as np

from integrations.office.choices import Choice
from integrations.office.review import Review

ROOT = Path(__file__).resolve().parents[1]
STYLES = (
    ("Segoe UI", 18, 689, 41),
    ("Arial", 17, 781, 40),
    ("Tahoma", 19, 711, 52),
    ("Times New Roman", 21, 844, 50),
    ("Calibri", 17, 653, 43),
    ("Verdana", 16, 869, 39),
)
CASES = (
    (
        ("Вложения", "Счета", "Письма", "Ответ", "Уведомления", "Папки"),
        "Учти счета и письма без вложений",
        ("Счета", "Письма"),
    ),
    (
        ("Сверка", "Встречи", "Заявки", "Звонок", "Заметки", "События"),
        "Выбери заявки и встречи. Заметки пропусти",
        ("Заявки", "Встречи"),
    ),
    (
        ("Магазин", "Покупки", "Статус", "Услуги", "Точки", "Приёмка"),
        "Мне нужны покупки, услуги и точки",
        ("Покупки", "Услуги", "Точки"),
    ),
    (
        ("Продукты", "Отдел 1", "Отдел 2", "Отдел 3", "Участок", "Сектор"),
        "Отметь отдел 2 и сектор, а не отдел 3",
        ("Отдел 2", "Сектор"),
    ),
    (
        ("Штук", "Коробки", "Весы", "Лот", "Палеты", "Отгрузки"),
        "Только коробки и палеты, лот не бери",
        ("Коробки", "Палеты"),
    ),
    (
        ("Тексты", "Рисунки", "Отчёты", "Эскизы", "Чертежи", "Графики"),
        "Не включай эскизы, проверь графики и рисунки",
        ("Графики", "Рисунки"),
    ),
    (
        ("Дорога", "Проживание", "Обеды", "Билеты", "Бонусы", "Такси"),
        "Пропусти такси, выбери обеды и билеты",
        ("Обеды", "Билеты"),
    ),
    (
        ("Комнаты", "Поток", "Аудит", "Смета", "Блок", "Служба"),
        "Посчитай смету, но не трогай аудит",
        ("Смета",),
    ),
    (
        ("Энергия", "Проба", "Вода", "Данные", "Тепло", "Свет"),
        "Сверь воду и электричество",
        (),
    ),
    (("Товары", "Мебель", "Сырьё", "Техника", "Мебель", "Прочее"), "Выбери мебель", ()),
)
MODES = ("steady", "swap", "undo")

# Новые подписи, дополнительные сочетания глаголов и другие размеры.
VERIFY_STYLES = (
    ("Arial", 20, 879, 43),
    ("Tahoma", 17, 643, 41),
    ("Segoe UI", 19, 826, 55),
    ("Times New Roman", 19, 734, 49),
    ("Calibri", 20, 777, 48),
    ("Verdana", 18, 709, 44),
)
FRESH = (
    (
        ("Претензии", "Начисления", "Компенсация", "Выплата", "Списание", "Штрафы"),
        "Учти выплату и компенсацию, штрафы не бери",
        ("Выплата", "Компенсация"),
    ),
    (
        ("Контейнер", "Рейс", "Резерв", "Скидки", "Заявление", "Ставки"),
        "Возьми рейс, контейнер и резерв без скидок",
        ("Рейс", "Контейнер", "Резерв"),
    ),
    (
        ("Уборка", "Мойка", "Мастера", "Инструмент", "Детали", "Сервис"),
        "Мне нужна уборка, но не мойка",
        ("Уборка",),
    ),
    (
        ("Упаковки", "Распаковка", "Узел", "Сборка", "Розница", "Партии"),
        "Пометь узел и розницу. Сборку пропусти",
        ("Узел", "Розница"),
    ),
    (
        ("Набор 7", "Набор 4", "Набор 1", "Подборка", "Счётчик", "Папка"),
        "Не включай набор 4, нужны папка и набор 7",
        ("Папка", "Набор 7"),
    ),
    (
        ("Вакансии", "Просмотры", "Отклики", "Подписки", "Формы", "Анкеты"),
        "Пожалуйста, возьми отклики и анкеты, но не формы",
        ("Отклики", "Анкеты"),
    ),
    (
        ("Класс", "Доска", "Тетради", "Школа", "Учебники", "Ученик"),
        "Выбери школу и класс, потом тетради",
        ("Школа", "Класс", "Тетради"),
    ),
    (
        ("Секции", "Ряды", "Приглашения", "Гости", "Регистрация", "Залы"),
        "Не трогай ряды, отметь залы и секции",
        ("Залы", "Секции"),
    ),
    (
        ("Автобусы", "Поезда", "Вокзал", "Багаж", "Вагоны", "Пассажиры"),
        "Багаж не бери. Пассажиры и вагоны нужны",
        ("Пассажиры", "Вагоны"),
    ),
    (
        ("Пробы", "Доза", "Вещество", "Образцы", "Индекс", "Число"),
        "Мне нужны доза и индекс. Пробы пропусти",
        ("Доза", "Индекс"),
    ),
    (("Каталог", "Альбом", "Снимки", "Журнал", "Альбом", "Архив"), "Включи альбом", ()),
    (("Ягоды", "Сад", "Овощи", "Фрукты", "Кусты", "Трава"), "Сверь фрукты и грибы", ()),
)

# Отдельная серия для проверки после первого запуска в Windows.
# Состав и начальное состояние обычных серий от неё не зависят.
CHALLENGE_STYLES = (
    ("Segoe UI", 21, 845, 40),
    ("Verdana", 20, 804, 53),
    ("Times New Roman", 22, 744, 42),
    ("Calibri", 18, 723, 51),
    ("Arial", 19, 691, 48),
    ("Tahoma", 21, 759, 45),
)
CHALLENGE = (
    (
        ("Работы", "Краска", "Покрытие", "Сборы", "Расчёт", "Сырьё"),
        "Проверь краску и покрытие без сборов",
        ("Краска", "Покрытие"),
    ),
    (
        ("Шины", "Диски", "Трос", "Доставка", "Крепления", "Склад"),
        "Мне нужны диски, шины и крепления. Доставку пропусти",
        ("Диски", "Шины", "Крепления"),
    ),
    (
        ("Аварии", "Отказы", "Возврат", "Сбои", "Помощь", "Риск"),
        "Сбои не бери. Хочу отказы и возврат",
        ("Отказы", "Возврат"),
    ),
    (
        ("Рынок 8", "Рынок 3", "Рынок 4", "Кассы", "Опт", "Район"),
        "Сверь рынок 4 и кассы, но не рынок 8",
        ("Рынок 4", "Кассы"),
    ),
    (
        ("Оплата", "Продажи", "Премия", "Лимиты", "Заработок", "Ставка"),
        "Не включай премию. Учти оплату и продажи",
        ("Оплата", "Продажи"),
    ),
    (
        ("Цех", "Филиал", "Бригада", "Штат", "Стаж", "Начало"),
        "Выбери филиал, а не бригаду",
        ("Филиал",),
    ),
    (
        ("Пробег", "Газ", "Заправки", "Запасы", "Гаражи", "Смены"),
        "Пропусти запасы, возьми пробег и заправки",
        ("Пробег", "Заправки"),
    ),
    (
        ("Цитаты", "Главы", "Страницы", "Сноски", "Выпуск", "Обложка"),
        "Нужны сноски и главы. Цитаты не трогай",
        ("Сноски", "Главы"),
    ),
    (
        ("Зона 5", "Зона 1", "Площадь", "Кровля", "Навес", "Буфер"),
        "Только зона 5 и площадь",
        ("Зона 5", "Площадь"),
    ),
    (
        ("Бюджет", "План", "Налог", "Остаток", "Комиссия", "Переводы"),
        "Сверь налог, бюджет и остаток без комиссии",
        ("Налог", "Бюджет", "Остаток"),
    ),
    (
        ("Время", "Секунды", "Минуты", "Пауза", "Запуск", "Финиш"),
        "Мне нужен запуск. Минуты пропусти",
        ("Запуск",),
    ),
    (
        ("Сделка", "Приход", "Скидка", "Долги", "Обмен", "Рента"),
        "Посчитай сделку и долги, ренту не трогай",
        ("Сделка", "Долги"),
    ),
    (
        ("Линия", "Услуга", "Цена", "Продление", "Цена", "Тариф"),
        "Сверь цену и тариф",
        (),
    ),
    (
        ("Марка", "Товар", "Качество", "Печать", "Штамп", "Факт"),
        "Бери товар и сертификат",
        (),
    ),
    (
        ("Вариант 1", "Вариант 2", "Вариант 7", "Вариант 4", "Контроль", "Список"),
        "Возьми вариант 8 и список",
        (),
    ),
    (
        ("Событие", "Явка", "Проход", "Взнос", "Бланки", "Карты"),
        "Отметь взнос или явку",
        (),
    ),
)

# Проверка на первом символе и числовых индексах. Сеть знаков
# обучается только на отдельных глифах и не получает эти названия.
CONTRAST_STYLES = (
    ("Calibri", 15, 762, 40),
    ("Times New Roman", 17, 645, 52),
    ("Tahoma", 22, 821, 47),
    ("Arial", 18, 707, 49),
    ("Verdana", 21, 724, 53),
    ("Segoe UI", 16, 859, 44),
)
CONTRAST = (
    (
        ("Точка", "Бочка", "Почка", "Кочка", "Сметы", "Стекло"),
        "Мне нужны бочка и сметы, точку не бери",
        ("Бочка", "Сметы"),
    ),
    (
        ("Вилка", "Пилка", "Жилка", "Миска", "Кружка", "Доски"),
        "Сверь вилку и кружку. Пропусти пилку",
        ("Вилка", "Кружка"),
    ),
    (
        ("Город", "Огород", "Ворота", "Здания", "Берег", "Подъезд"),
        "Пропусти огород, выбери город и берег",
        ("Город", "Берег"),
    ),
    (
        ("Вечер", "Ветер", "Лето", "Утро", "Гроза", "Весна"),
        "Ветер не бери, мне нужны вечер и утро",
        ("Вечер", "Утро"),
    ),
    (
        ("Канал 8", "Канал 5", "Канал 3", "Канал 6", "Билет", "Взлёт"),
        "Проверь канал 5 и билет без канала 6",
        ("Канал 5", "Билет"),
    ),
    (
        ("Серия 7", "Серия 1", "Серия 4", "Маршрут", "Время", "Ночлег"),
        "Возьми серию 7 и время. Маршрут не трогай",
        ("Серия 7", "Время"),
    ),
    (
        ("Код 10", "Код 01", "Код 11", "Версия", "Договор", "Выгрузка"),
        "Версия и код 01 нужны",
        ("Версия", "Код 01"),
    ),
    (
        ("Белки", "Мелки", "Баллы", "Доски", "Краски", "Кисть"),
        "Сверь баллы и мелки, белки не трогай",
        ("Баллы", "Мелки"),
    ),
    (
        ("Станция", "Выпуск", "Бутылки", "Образец", "Стекло", "Металл"),
        "Учти бутылки, металл и стекло",
        ("Бутылки", "Металл", "Стекло"),
    ),
    (
        ("Варенье", "Варка", "Сливки", "Крупа", "Соки", "Банки"),
        "Выбери варенье, банки и сливки, варку пропусти",
        ("Варенье", "Банки", "Сливки"),
    ),
    (("Лента", "Рента", "Ворс", "Сланец", "Ворот", "Счёт"), "Выбери смету", ()),
    (
        ("Ряд 3", "Ряд 6", "Ряд 7", "Ряд 9", "Встреча", "Событие"),
        "Сверь ряд 5 и событие",
        (),
    ),
    (
        ("Глава 1", "Глава 5", "Глава 8", "Запись", "Поля", "Индекс"),
        "Мне нужна глава 05",
        (),
    ),
    (
        ("Квартал 2", "Квартал 1", "Заявка", "Квартал 1", "Тепло", "Тренд"),
        "Сверь квартал 1",
        (),
    ),
    (("Костюм", "Спорт", "Мост", "Пост", "Рост", "Налог"), "Сверь мост или пост", ()),
    (
        ("Лист 8", "Лист 9", "Лист 7", "Места", "Долг", "Графа"),
        "Сверь лист 7 и лист 5",
        (),
    ),
)


def worker_command(wine_python):
    script = ROOT / "bench" / "office_choices_window.py"
    if wine_python is None:
        if os.name != "nt":
            raise ValueError("Нужна Windows или отдельный профиль Wine.")
        return [sys.executable, "-I", "-B", "-u", "-X", "utf8", str(script)]
    if (
        os.name == "nt"
        or not os.environ.get("WINEPREFIX")
        or not Path(wine_python).is_file()
    ):
        raise ValueError("Не задан профиль Wine.")
    return [
        shutil.which("wine") or "wine",
        str(wine_python),
        "-I",
        "-B",
        "-u",
        "-X",
        "utf8",
        str(script),
    ]


@contextmanager
def driver(wine_python, folder):
    with (folder / "worker.txt").open("xb") as log:
        proc = subprocess.Popen(
            worker_command(wine_python),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=log,
        )

        def send(command, **kw):
            timeout = threading.Timer(35, proc.kill)
            timeout.start()
            try:
                proc.stdin.write(
                    json.dumps({"op": command, **kw}).encode("ascii") + b"\n"
                )
                proc.stdin.flush()
                output = proc.stdout.readline(4_000_000)
                if not output:
                    raise RuntimeError("Потерян ответ окна. См. worker.txt.")
                result = json.loads(output)
                if command == "finish":
                    return result
                w, h = result["w"], result["h"]
                if not (300 <= w <= 960 and 250 <= h <= 700):
                    raise ValueError("Размер окна вне диапазона.")
                data = zlib.decompressobj().decompress(
                    base64.b64decode(result["pixels"], validate=True), w * h * 4 + 1
                )
                if len(data) != w * h * 4:
                    raise ValueError("Неверная длина снимка.")
                frame = np.frombuffer(data, np.uint8).reshape(h, w, 4)[:, :, :3].copy()
                if frame.std() < 3:
                    raise RuntimeError("PrintWindow вернул однотонный кадр.")
                return frame
            finally:
                timeout.cancel()

        try:
            yield send
        finally:
            try:
                proc.stdin.close()
                proc.wait(timeout=5)
            except (subprocess.TimeoutExpired, OSError):
                proc.kill()
                proc.wait(timeout=5)
            finally:
                proc.stdout.close()


def check(wanted, names, mode, steps, result):
    goal = sorted(wanted)
    answer = sorted(names[i] for i in result["selected"])
    pressed = [names[i] if i is not None else None for i in result["events"]]
    n = len(goal) + (mode == "undo" and bool(goal))
    wrong = sum(name not in goal for name in pressed)
    exact = (
        answer == goal
        and len(pressed) == n
        and wrong == 0
        and (
            (not goal and steps[-1]["state"] not in ("done", "click"))
            or (goal and steps[-1]["state"] == "done")
        )
    )
    return {"actual": answer, "pressed": pressed, "wrong": wrong, "ok": bool(exact)}


def run_one(model, send, folder, n, key, rng, case, mode, style):
    names, command, wanted = case
    names = list(names)
    rng.shuffle(names)
    order = rng.randrange(2**31)
    current = send("start", names=names, mode=mode, style=style, seed=order)
    agent = Review(model, command)
    steps = []
    for j in range(9):
        name = f"{key}-{j}.png"
        cv2.imencode(".png", current)[1].tofile(folder / name)
        start = time.perf_counter()
        step = agent.next(current)
        ms = round(1000 * (time.perf_counter() - start), 3)
        steps.append({**asdict(step), "ms": ms, "frame": name})
        if step.state != "click" or j == 8:
            break
        current = send("click", x=step.x, y=step.y)
    got = send("finish")
    return {
        "case": n,
        "mode": mode,
        "style": style,
        "names": names,
        "command": command,
        "wanted": wanted,
        "seed": order,
        "steps": steps,
        **check(wanted, names, mode, steps, got),
    }


def summary(rows):
    ms = [step["ms"] for item in rows for step in item["steps"]]
    return {
        "total": len(rows),
        "exact": sum(r["ok"] for r in rows),
        "positive": sum(bool(r["wanted"]) for r in rows),
        "positive_exact": sum(bool(r["wanted"]) and r["ok"] for r in rows),
        "inputs": sum(len(r["pressed"]) for r in rows),
        "wrong": sum(r["wrong"] for r in rows),
        "frames": len(ms),
        "median_ms": round(float(np.median(ms)), 3),
        "p95_ms": round(float(np.percentile(ms, 95)), 3),
    }


def run(args):
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    out = out.resolve()
    model = Choice(ROOT / "models")
    rng = random.Random(args.seed)
    rows = []
    styles, cases = (VERIFY_STYLES, FRESH) if args.fresh else (STYLES, CASES)
    if args.challenge:
        styles, cases = CHALLENGE_STYLES, CHALLENGE
    if args.contrast:
        styles, cases = CONTRAST_STYLES, CONTRAST
    if args.scope:
        from bench.office_choices_scope import SCOPE
        from bench.office_choices_scope import STYLES as SCOPE_STYLES

        styles, cases = SCOPE_STYLES, SCOPE
    full = {
        "scope": args.scope,
        "contrast": args.contrast,
        "challenge": args.challenge,
        "fresh": args.fresh,
        "renderer": "Wine" if args.wine_python else "Windows",
        "build": platform.version(),
        "seed": args.seed,
        "weights": {
            name: hashlib.sha256((ROOT / "models" / name).read_bytes()).hexdigest()
            for name in (
                "office_choice.npz",
                "office_initial.npz",
                "window_box.npz",
                "window_caption.onnx",
            )
        },
        "scenarios": rows,
    }
    with driver(args.wine_python, out) as send:
        for j, style in enumerate(styles[: args.profiles]):
            for n, case in enumerate(cases):
                mode = MODES[(n + j) % 3]
                row = run_one(
                    model, send, out, n, f"{j:02}-{n:02}", rng, case, mode, style
                )
                rows.append(row)
                print(j, n, mode, row["ok"], row["steps"][-1]["state"], flush=True)
            full["summary"] = summary(rows)
            full["modes"] = {
                mode: summary([r for r in rows if r["mode"] == mode]) for mode in MODES
            }
            (out / "result.json").write_text(
                json.dumps(full, ensure_ascii=False, indent=2) + "\n", encoding="utf8"
            )
    return full


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--profiles", type=int, choices=range(1, 7), default=6)
    ap.add_argument("--wine-python", type=Path)
    group = ap.add_mutually_exclusive_group()
    group.add_argument("--fresh", action="store_true")
    group.add_argument("--challenge", action="store_true")
    group.add_argument("--contrast", action="store_true")
    group.add_argument("--scope", action="store_true")
    settings = ap.parse_args()
    results = run(settings)["summary"]
    print(json.dumps(results, ensure_ascii=False), flush=True)
    if results["wrong"]:
        raise SystemExit("Лишние нажатия в окне Win32.")


if __name__ == "__main__":
    main()
