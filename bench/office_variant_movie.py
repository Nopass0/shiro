"""Пояснения к повторам учебных сеансов. Координаты и кадры не изменяются."""

from __future__ import annotations

import argparse
import json
import shutil
import tempfile
from pathlib import Path

from bench.sight_movie import frame, render


def captions(commands, choices, result):
    if len(commands) != len(choices):
        raise ValueError("Число кадров не совпадает с числом решений.")
    faults = result["faults"]
    clicks = inputs = 0
    pending = ""
    changed = False
    for cmd, (stage, next_stage, kind, _) in zip(commands, choices, strict=True):
        if cmd["action"] != kind:
            raise ValueError("Разные действия в двух журналах.")
        title, pending = pending, ""
        if kind == "click":
            clicks += 1
            if clicks == 3 and "drop_click" in faults:
                title = "Стенд пропускает щелчок по полю поиска"
            elif stage == next_stage == 3:
                title = "Фокус не появился. Ши́ро повторяет щелчок"
            elif stage == 10 and next_stage == 21:
                title = "Оба файла целы. Можно сразу открыть таблицы"
            elif stage == 10:
                title = "Обнаружено расхождение. Нужна копия того же выпуска"
            elif stage == 16 and next_stage == 17:
                title = "Файл занят. Первая повторная попытка"
            elif stage == next_stage == 17:
                title = "Файл всё ещё занят. Последняя попытка"
            elif stage in (16, 17) and next_stage == 20:
                title = "Копия восстановлена. Ши́ро запускает сверку"
            elif stage == 20:
                title = "Оба вложения проверены. Открыть таблицы"
            elif stage == 27:
                title = "Ши́ро сверяет сумму по строкам и сохраняет книгу"
            elif stage == 44:
                title = "Загрузка локального черновика. Отправки нет"
            elif stage == 45:
                title = "Итоговая проверка смены"
        if kind == "type":
            inputs += 1
            value = cmd["text"]
            if inputs == 1 and "drop_text" in faults:
                title = f"Стенд пропускает ввод «{value}»"
            elif stage == next_stage == 4:
                title = f"Поле осталось пустым. Повторный ввод «{value}»"
            elif value.isdecimal() and "typo" in faults and not changed:
                altered = value[:-1] + str((int(value[-1]) + 1) % 10)
                title = f"Ши́ро вводит {value} ₽. Стенд подменяет последнюю цифру"
                pending = (
                    f"В поле {altered} ₽, в таблице {value} ₽. Выделить ошибочное число"
                )
                changed = True
            elif stage == next_stage == 35:
                title = f"Выделение видно. Ши́ро заменяет сумму на {value} ₽"
                pending = (
                    f"После исправления в поле и таблице одинаковая сумма — {value} ₽"
                )
        if kind == "stop" and result["complete"]:
            title = "Смена завершена. Скачанный черновик совпадает с сохранённым файлом"
        yield {**cmd, **({"text": title} if title else {})}


def replay(folder, dest, rate, save):
    choices = json.loads((folder / "choices.json").read_text("utf8"))
    result = json.loads((folder / "result.json").read_text("utf8"))
    if result["policy"] != "adaptive" or not result["complete"]:
        raise ValueError("Нужна завершённая смена с проверкой обратной связи.")
    source = folder / "shots"
    commands = [
        json.loads(line)
        for line in (source / "actions.jsonl").read_text("utf8").splitlines()
    ]
    with tempfile.TemporaryDirectory(prefix="office-episode-") as tmp:
        out = Path(tmp)
        with (out / "actions.jsonl").open("w", encoding="utf8") as f:
            for event in captions(commands, choices, result):
                name = frame(source, event["image"])
                shutil.copyfile(name, out / name.name)
                print(json.dumps(event, ensure_ascii=False), file=f)
        render(out, dest, rate, save)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("movie", type=Path)
    parser.add_argument("--rate", type=float, default=2)
    parser.add_argument("--save", type=int, nargs="+", default=[])
    args = parser.parse_args()
    replay(args.folder, args.movie, args.rate, args.save)
