"""Только послесловие к записи теста. Звуковая дорожка не входит в управление."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from bench.office_request_voice import commentary
from bench.office_spoken_eval import ID

SEED = 735047
SPOKEN = [
    ("focused", "Я пересчитала доходы и возвраты."),
    ("calm", "Теперь проверю сумму на снимке."),
    ("focused", "Монитор под углом. Видны все четыре угла."),
    ("neutral", "Сумма совпала. Семьсот пятьдесят рублей, пятьдесят копеек."),
    ("focused", "Здесь две строки с одной подписью. Какую из них проверить?"),
    ("neutral", "Посмотри на последнюю цифру."),
    ("focused", "Подожди. На снимке на копейку больше."),
    ("calm", "Пока не будем готовить письмо."),
    ("focused", "Проверю ещё раз, уже по новому снимку."),
    ("calm", "Вот теперь всё сходится."),
    ("neutral", "Черновик сохранён. Я ничего не отправляла."),
    ("focused", "А теперь прочитаю сумму прямо в окне."),
    ("neutral", "По таблице и по снимку получается одна и та же сумма."),
    ("calm", "У этого монитора видны все четыре угла."),
    ("focused", "Похоже, здесь разница в одну копейку."),
    ("calm", "Здесь два итога. Какой из них выбрать?"),
    ("calm", "Давай сверим два числа. Сначала посмотрим на бумагу."),
    ("focused", "Нашла расхождение. Разница в одну копейку."),
    ("neutral", "Обе цены совпали. А где итог?"),
    ("calm", "Вижу оплату. Сам итог лучше проверить вручную."),
    ("focused", "Этот чек лежит на боку. Поверну его."),
    ("neutral", "Теперь числа совпадают. Осталось проверить валюту."),
]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--base", type=Path, required=True)
    a = p.parse_args()
    commentary(a.folder, a.base, SEED, SPOKEN)
    if json.loads((a.folder / "manifest.json").read_bytes())["model"] != ID:
        raise ValueError("Не тот голос")


if __name__ == "__main__":
    main()
